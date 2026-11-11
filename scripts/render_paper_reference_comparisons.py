"""Render quantitative and qualitative comparisons against paper figures 2 and 4."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision import models

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conformal_explainer import ConformalImageExplainer


FIGURE2_BOXES = [
    (282, 181, 434, 333),
    (449, 181, 601, 333),
    (604, 181, 756, 333),
    (769, 181, 922, 333),
    (925, 181, 1078, 333),
]

CONFIDENCES = [0.85, 0.90, 0.95, 0.99]
PAPER_CURVES = {
    "pixelwise": {
        "fidelity": [0.777, 0.807, 0.848, 0.964],
        "size": [0.108, 0.161, 0.374, 0.802],
    },
    "superpixel": {
        "fidelity": [0.901, 0.929, 0.960, 0.988],
        "size": [0.226, 0.271, 0.367, 0.588],
    },
    "scaled": {
        "fidelity": [0.910, 0.934, 0.965, 0.989],
        "size": [0.202, 0.248, 0.337, 0.452],
    },
    "summed": {
        "fidelity": [0.876, 0.909, 0.958, 0.993],
        "size": [0.529, 0.613, 0.782, 0.972],
    },
}


def class_label(value: object) -> str:
    if isinstance(value, (list, tuple)):
        return str(value[0])
    return str(value)


def render_figure2(output_dir: Path) -> dict:
    cache = ROOT / "outputs" / "imagenette_cache" / "test"
    results = ROOT / "outputs" / "imagenette_results_protocol_ablation"
    config = json.loads(
        (ROOT / "outputs" / "imagenette_resnet50" / "config.json").read_text(encoding="utf-8")
    )
    mean = np.asarray(config["normalization_mean"], dtype=np.float32)[:, None, None]
    std = np.asarray(config["normalization_std"], dtype=np.float32)[:, None, None]
    index = 194
    image = np.asarray(np.load(cache / "images.npy", mmap_mode="r")[index], dtype=np.float32)
    display = np.clip(image * std + mean, 0.0, 1.0).transpose(1, 2, 0)
    baseline = np.broadcast_to(mean, image.shape).transpose(1, 2, 0)
    segments = np.asarray(
        np.load(cache / "segmentations_normalized.npy", mmap_mode="r")[index]
    )

    variants = {
        "FastSHAP": "fastshap_original",
        "GradientSHAP": "gradient_shap_captum_default",
    }
    attrs: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    for label, explainer_name in variants.items():
        attrs[label] = np.asarray(
            np.load(cache / f"{explainer_name}.npy", mmap_mode="r")[index],
            dtype=np.float32,
        )
        scores = np.load(
            results
            / "calibration_scores"
            / f"{explainer_name}__scaled__segmentations_normalized.npy"
        )
        conformal = ConformalImageExplainer(
            "scaled", alpha=0.05, rho=100, baseline=0.0, quantile_mode="paper"
        )
        conformal.set_calibration_scores(scores)
        masks[label] = conformal.masks(
            attrs[label][None], segmentations=segments[None]
        )[0]

    state = torch.load(
        ROOT / "outputs" / "imagenette_resnet50" / "best.pt",
        map_location="cpu",
        weights_only=False,
    )
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(state["class_names"]))
    model.load_state_dict(state["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    masked_batch = np.stack(
        [np.where(masks[label][None], image, 0.0) for label in variants]
    )
    with torch.inference_mode():
        predictions = model(torch.from_numpy(masked_batch).to(device)).argmax(dim=1).cpu().tolist()
    predicted_labels = {
        label: class_label(state["class_names"][pred])
        for label, pred in zip(variants, predictions)
    }

    paper_page = Image.open(ROOT / "tmp" / "pdfs" / "main-07.png").convert("RGB")
    paper_panels = [paper_page.crop(box) for box in FIGURE2_BOXES]
    fig, axes = plt.subplots(2, 5, figsize=(13.5, 5.5), facecolor="white")
    paper_titles = [
        "Paper: input",
        "Paper: FastSHAP",
        "Paper: SE 13.6%",
        "Paper: GradientSHAP",
        "Paper: SE 31.4%",
    ]
    for ax, panel, title in zip(axes[0], paper_panels, paper_titles):
        ax.imshow(panel)
        ax.set_title(title, fontsize=10.5)
        ax.axis("off")

    axes[1, 0].imshow(display)
    axes[1, 0].set_title("Ours: matched test image", fontsize=10.5)
    axes[1, 0].axis("off")
    for attr_col, mask_col, label in [(1, 2, "FastSHAP"), (3, 4, "GradientSHAP")]:
        attr = attrs[label]
        limit = float(np.quantile(np.abs(attr), 0.995))
        axes[1, attr_col].imshow(attr, cmap="coolwarm", vmin=-limit, vmax=limit)
        axes[1, attr_col].set_title(f"Ours: {label}", fontsize=10.5)
        axes[1, attr_col].axis("off")
        mask = masks[label]
        axes[1, mask_col].imshow(np.where(mask[..., None], display, baseline))
        axes[1, mask_col].set_title(
            f"Ours: SE {mask.mean():.1%}\nPred: {predicted_labels[label]}", fontsize=10.5
        )
        axes[1, mask_col].axis("off")

    fig.suptitle("Figure 2 reconstruction - Scaled Values at 95% confidence", fontsize=14)
    plt.subplots_adjust(left=0.015, right=0.985, top=0.88, bottom=0.03, wspace=0.08, hspace=0.18)
    path = output_dir / "figure2_paper_vs_ours.png"
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {
        "test_index": index,
        "paper_fastshap_size": 0.136,
        "our_fastshap_size": float(masks["FastSHAP"].mean()),
        "paper_gradientshap_size": 0.314,
        "our_gradientshap_size": float(masks["GradientSHAP"].mean()),
        "masked_predictions": predicted_labels,
    }


def render_figure4(output_dir: Path) -> dict:
    result_path = ROOT / "outputs" / "imagenette_results_protocol_ablation" / "results.json"
    rows = json.loads(result_path.read_text(encoding="utf-8"))
    ours: dict[str, dict[str, list[float]]] = {}
    for method in PAPER_CURVES:
        ours[method] = {"fidelity": [], "size": []}
        for confidence in CONFIDENCES:
            row = next(
                item
                for item in rows
                if item["explainer"] == "fastshap_original"
                and item["method"] == method
                and item["confidence"] == confidence
                and item.get("segmentation_name") == "segmentations_normalized.npy"
                and item.get("quantile_mode") == "paper"
                and item.get("summed_order", "descending") == "descending"
            )
            ours[method]["fidelity"].append(float(row["fidelity"]))
            ours[method]["size"].append(float(row["mean_region_size"]))

    titles = {
        "pixelwise": "Pixelwise",
        "superpixel": "Super-Pixels",
        "scaled": "Scaled Values",
        "summed": "Summed Values",
    }
    colors = {
        "pixelwise": "#2a9d8f",
        "superpixel": "#168aad",
        "scaled": "#f4a261",
        "summed": "#7b2cbf",
    }
    fig, axes = plt.subplots(2, 4, figsize=(14.5, 6.0), sharex=True, sharey="row", facecolor="white")
    x = np.asarray(CONFIDENCES) * 100
    for col, method in enumerate(PAPER_CURVES):
        for row_index, metric in enumerate(["fidelity", "size"]):
            ax = axes[row_index, col]
            ax.plot(x, PAPER_CURVES[method][metric], "o--", color="#555555", label="Paper")
            ax.plot(x, ours[method][metric], "o-", color=colors[method], label="Ours")
            ax.set_ylim(0, 1.03)
            ax.set_xticks(x)
            ax.grid(True, color="#d7d7d7", linewidth=0.7)
            if row_index == 0:
                ax.set_title(titles[method], fontsize=11)
            else:
                ax.set_xlabel("Confidence (%)")
            if col == 0:
                ax.set_ylabel("Fidelity" if metric == "fidelity" else "Mean SE size")
    axes[0, 0].legend(loc="lower right", frameon=False)
    fig.suptitle("Imagenette FastSHAP confidence curves - exact Table 3/4 points", fontsize=14)
    plt.subplots_adjust(left=0.06, right=0.99, top=0.89, bottom=0.10, wspace=0.10, hspace=0.18)
    path = output_dir / "figure4_confidence_curves.png"
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    errors = {}
    for method in PAPER_CURVES:
        errors[method] = {
            "fidelity_mae": float(
                np.mean(np.abs(np.asarray(PAPER_CURVES[method]["fidelity"]) - ours[method]["fidelity"]))
            ),
            "size_mae": float(
                np.mean(np.abs(np.asarray(PAPER_CURVES[method]["size"]) - ours[method]["size"]))
            ),
        }
    return {"paper": PAPER_CURVES, "ours": ours, "errors": errors}


def main() -> None:
    output_dir = ROOT / "outputs" / "paper_reference_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "figure2": render_figure2(output_dir),
        "figure4": render_figure4(output_dir),
    }
    (output_dir / "comparison.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
