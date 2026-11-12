"""Render paper Figure 6 beside our reconstruction on the same Imagenette image."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conformal_explainer import ConformalImageExplainer
from conformal_explainer.fastshap_original import TruncatedResNet50Explainer
from conformal_explainer.segmentation import slic_segmentations


PAPER_FIDELITY = {0.85: 0.910, 0.90: 0.934, 0.95: 0.965, 0.99: 0.989}
PANEL_BOXES = [
    (240, 1335, 373, 1469),
    (389, 1335, 522, 1469),
    (538, 1335, 671, 1469),
    (687, 1335, 821, 1469),
    (836, 1335, 971, 1469),
    (987, 1335, 1121, 1469),
]


def main() -> None:
    output_dir = ROOT / "outputs" / "figure6_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    variants = {
        "nearest": {
            "result_dir": ROOT / "outputs" / "imagenette_results_protocol_ablation",
            "explainer_name": "fastshap_original",
        },
        "bilinear": {
            "result_dir": ROOT / "outputs" / "imagenette_results_bilinear",
            "explainer_name": "fastshap_original_bilinear",
        },
    }
    paper_page = ROOT / "tmp" / "pdfs" / "main-08.png"
    classifier_config = json.loads(
        (ROOT / "outputs" / "imagenette_resnet50" / "config.json").read_text(encoding="utf-8")
    )
    cache_index = 2139
    for variant in variants.values():
        result_dir = variant["result_dir"]
        explainer_name = variant["explainer_name"]
        variant["rows"] = json.loads((result_dir / "results.json").read_text(encoding="utf-8"))
        variant["scores"] = np.load(
            result_dir
            / "calibration_scores"
            / f"{explainer_name}__scaled__segmentations_normalized.npy"
        )

    mean = np.asarray(classifier_config["normalization_mean"], dtype=np.float32)[:, None, None]
    std = np.asarray(classifier_config["normalization_std"], dtype=np.float32)[:, None, None]

    # The paper panel preserves the full 4:3 frame and stretches it to a square;
    # reproduce that display/input geometry rather than our cached center crop.
    source = Image.open(output_dir / "figure6_source.JPEG").convert("RGB")
    source = source.resize((224, 224), Image.Resampling.BILINEAR)
    display_image = np.asarray(source, dtype=np.float32) / 255.0
    image = (display_image.transpose(2, 0, 1) - mean) / std
    baseline = np.broadcast_to(mean, image.shape).transpose(1, 2, 0)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to render the paper-native input")
    device = torch.device("cuda")
    classifier_state = torch.load(
        ROOT / "outputs" / "imagenette_resnet50" / "best.pt",
        map_location="cpu",
        weights_only=False,
    )
    classifier = models.resnet50(weights=None)
    classifier.fc = nn.Linear(classifier.fc.in_features, len(classifier_state["class_names"]))
    classifier.load_state_dict(classifier_state["model"])
    classifier.to(device).eval()
    fastshap_state = torch.load(
        ROOT / "outputs" / "imagenette_fastshap_original" / "best.pt",
        map_location="cpu",
        weights_only=False,
    )
    fastshap = TruncatedResNet50Explainer(
        len(fastshap_state["class_names"]), imagenet_init=False
    )
    fastshap.load_state_dict(fastshap_state["explainer"])
    fastshap.to(device).eval()
    x = torch.from_numpy(image[None]).to(device)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        target = classifier(x).argmax(dim=1)
        raw = fastshap(x)
        chosen = raw[torch.arange(len(x), device=device), target]
        nearest = F.interpolate(chosen[:, None], size=(224, 224), mode="nearest")[0, 0]
        bilinear = F.interpolate(
            chosen[:, None], size=(224, 224), mode="bilinear", align_corners=False
        )[0, 0]
        player_size = int(fastshap_state["config"]["player_size"])
        attributions = {
            "nearest": (nearest / player_size).float().cpu().numpy(),
            "bilinear": (bilinear / player_size).float().cpu().numpy(),
        }
    predicted_class = classifier_state["class_names"][int(target.item())]
    segments = slic_segmentations(image[None])[0]

    confidences = [0.85, 0.90, 0.95, 0.99]
    for name, variant in variants.items():
        variant["masks"] = {}
        variant["metrics"] = {}
        explainer = ConformalImageExplainer(
            "scaled", alpha=0.15, rho=100, baseline=0.0, quantile_mode="paper"
        )
        explainer.set_calibration_scores(variant["scores"])
        for confidence in confidences:
            explainer.recalibrate(1.0 - confidence)
            variant["masks"][confidence] = explainer.masks(
                attributions[name][None], segmentations=segments[None]
            )[0]
            variant["metrics"][confidence] = next(
                row
                for row in variant["rows"]
                if row["explainer"] == variant["explainer_name"]
                and row["method"] == "scaled"
                and row["confidence"] == confidence
                and row.get("segmentation_name") == "segmentations_normalized.npy"
                and row.get("quantile_mode") == "paper"
            )

    paper = Image.open(paper_page).convert("RGB")
    paper_panels = [paper.crop(box) for box in PANEL_BOXES]

    fig, axes = plt.subplots(3, 6, figsize=(15.2, 7.8), facecolor="white")
    top_titles = [
        "Paper: input",
        "Paper: FastSHAP",
        "85% confidence\n91.0% fidelity",
        "90% confidence\n93.4% fidelity",
        "95% confidence\n96.5% fidelity",
        "99% confidence\n98.9% fidelity",
    ]
    for ax, panel, title in zip(axes[0], paper_panels, top_titles):
        ax.imshow(panel)
        ax.set_title(title, fontsize=10.5)
        ax.axis("off")

    for plot_row, name in enumerate(["nearest", "bilinear"], start=1):
        variant = variants[name]
        axes[plot_row, 0].imshow(display_image)
        axes[plot_row, 0].set_title(f"Ours ({name}): input", fontsize=10.5)
        axes[plot_row, 0].axis("off")

        attribution = attributions[name]
        limit = float(np.quantile(np.abs(attribution), 0.995))
        axes[plot_row, 1].imshow(attribution, cmap="coolwarm", vmin=-limit, vmax=limit)
        axes[plot_row, 1].set_title(f"Ours ({name}): FastSHAP", fontsize=10.5)
        axes[plot_row, 1].axis("off")

        for ax, confidence in zip(axes[plot_row, 2:], confidences):
            mask = variant["masks"][confidence]
            masked = np.where(mask[..., None], display_image, baseline)
            row = variant["metrics"][confidence]
            ax.imshow(masked)
            ax.set_title(
                f"{confidence:.0%} confidence\n"
                f"{row['fidelity']:.1%} fidelity · {mask.mean():.1%} here",
                fontsize=10.5,
            )
            ax.axis("off")

    fig.suptitle(
        "Figure 6 reconstruction — paper vs. nearest and bilinear FastSHAP upsampling",
        fontsize=14,
        fontweight="normal",
        y=0.995,
    )
    fig.text(
        0.5,
        0.015,
        "Our fidelity is measured on the 1,001-image test split; ‘here’ is retained area for this image.",
        ha="center",
        fontsize=9.5,
        color="#444444",
    )
    plt.subplots_adjust(left=0.015, right=0.985, top=0.90, bottom=0.065, wspace=0.08, hspace=0.25)
    output_path = output_dir / "figure6_paper_vs_ours.png"
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    metadata = {
        "source_file": "data/imagenette2-320/val/n03028079/n03028079_76461.JPEG",
        "cache_split": "calibration",
        "cache_index": cache_index,
        "paper_native_resize": "full frame resized directly to 224x224",
        "our_prediction": predicted_class,
        "method": "FastSHAP + scaled",
        "variants": {
            name: {
                str(c): {
                    "paper_fidelity": PAPER_FIDELITY[c],
                    "our_test_fidelity": variant["metrics"][c]["fidelity"],
                    "our_test_mean_region_size": variant["metrics"][c]["mean_region_size"],
                    "our_image_region_size": float(variant["masks"][c].mean()),
                    "threshold": variant["metrics"][c]["threshold"],
                }
                for c in confidences
            }
            for name, variant in variants.items()
        },
    }
    (output_dir / "figure6_comparison.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(output_path)


if __name__ == "__main__":
    main()
