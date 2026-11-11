"""Render Figure 6 against the full-frame stretch reproduction branch."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conformal_explainer import ConformalImageExplainer


PANEL_BOXES = [
    (240, 1335, 373, 1469),
    (389, 1335, 522, 1469),
    (538, 1335, 671, 1469),
    (687, 1335, 821, 1469),
    (836, 1335, 971, 1469),
    (987, 1335, 1121, 1469),
]
PAPER_FIDELITY = {0.85: 0.910, 0.90: 0.934, 0.95: 0.965, 0.99: 0.989}


def main() -> None:
    cache = ROOT / "outputs" / "imagenette_cache_stretch" / "calibration"
    results_dir = ROOT / "outputs" / "imagenette_results_stretch"
    output_dir = ROOT / "outputs" / "figure6_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    index = 2139
    variants = {
        "nearest": "fastshap_original_stretch",
        "bilinear": "fastshap_original_stretch_bilinear",
    }
    confidences = [0.85, 0.90, 0.95, 0.99]

    config = json.loads(
        (ROOT / "outputs" / "imagenette_resnet50_stretch" / "config.json").read_text(
            encoding="utf-8"
        )
    )
    mean = np.asarray(config["normalization_mean"], dtype=np.float32)[:, None, None]
    std = np.asarray(config["normalization_std"], dtype=np.float32)[:, None, None]
    image = np.asarray(np.load(cache / "images.npy", mmap_mode="r")[index], dtype=np.float32)
    display = np.clip(image * std + mean, 0.0, 1.0).transpose(1, 2, 0)
    display_baseline = np.broadcast_to(mean, image.shape).transpose(1, 2, 0)
    segments = np.asarray(
        np.load(cache / "segmentations_normalized.npy", mmap_mode="r")[index]
    )
    rows = json.loads((results_dir / "results.json").read_text(encoding="utf-8"))
    rendered = {}
    for label, name in variants.items():
        attribution = np.asarray(np.load(cache / f"{name}.npy", mmap_mode="r")[index])
        scores = np.load(
            results_dir
            / "calibration_scores"
            / f"{name}__scaled__segmentations_normalized.npy"
        )
        conformal = ConformalImageExplainer(
            "scaled", alpha=0.15, rho=100, baseline=0.0, quantile_mode="paper"
        )
        conformal.set_calibration_scores(scores)
        masks = {}
        metrics = {}
        for confidence in confidences:
            conformal.recalibrate(1.0 - confidence)
            masks[confidence] = conformal.masks(
                attribution[None], segmentations=segments[None]
            )[0]
            metrics[confidence] = next(
                row
                for row in rows
                if row["explainer"] == name
                and row["method"] == "scaled"
                and row["confidence"] == confidence
            )
        rendered[label] = {"attribution": attribution, "masks": masks, "metrics": metrics}

    paper = Image.open(ROOT / "tmp" / "pdfs" / "main-08.png").convert("RGB")
    paper_panels = [paper.crop(box) for box in PANEL_BOXES]
    fig, axes = plt.subplots(3, 6, figsize=(15.2, 7.7), facecolor="white")
    titles = [
        "Paper: input",
        "Paper: FastSHAP",
        "85% confidence\n91.0% fidelity",
        "90% confidence\n93.4% fidelity",
        "95% confidence\n96.5% fidelity",
        "99% confidence\n98.9% fidelity",
    ]
    for ax, panel, title in zip(axes[0], paper_panels, titles):
        ax.imshow(panel)
        ax.set_title(title, fontsize=10.5)
        ax.axis("off")

    for plot_row, (label, variant) in enumerate(rendered.items(), start=1):
        attribution = variant["attribution"]
        axes[plot_row, 0].imshow(display)
        axes[plot_row, 0].set_title(f"Stretch ({label}): input", fontsize=10.5)
        limit = float(np.quantile(np.abs(attribution), 0.995))
        axes[plot_row, 1].imshow(attribution, cmap="coolwarm", vmin=-limit, vmax=limit)
        axes[plot_row, 1].set_title(f"Stretch ({label}): FastSHAP", fontsize=10.5)
        for ax, confidence in zip(axes[plot_row, 2:], confidences):
            mask = variant["masks"][confidence]
            metric = variant["metrics"][confidence]
            ax.imshow(np.where(mask[..., None], display, display_baseline))
            ax.set_title(
                f"{confidence:.0%} confidence\n"
                f"{metric['fidelity']:.1%} fidelity · {mask.mean():.1%} here",
                fontsize=10.5,
            )
        for ax in axes[plot_row]:
            ax.axis("off")

    fig.suptitle("Figure 6 · paper vs full-frame stretch FastSHAP", fontsize=14)
    plt.subplots_adjust(left=0.015, right=0.985, top=0.90, bottom=0.03, wspace=0.08, hspace=0.22)
    output_path = output_dir / "figure6_paper_vs_stretch.png"
    fig.savefig(output_path, dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    metadata = {
        "path": str(output_path),
        "cache_index": index,
        "resize_mode": "stretch",
        "variants": {
            label: {
                str(confidence): {
                    "paper_fidelity": PAPER_FIDELITY[confidence],
                    "test_fidelity": variant["metrics"][confidence]["fidelity"],
                    "test_mean_size": variant["metrics"][confidence]["mean_region_size"],
                    "figure6_size": float(variant["masks"][confidence].mean()),
                }
                for confidence in confidences
            }
            for label, variant in rendered.items()
        },
    }
    (output_dir / "figure6_stretch_comparison.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
