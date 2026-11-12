"""Render final paper-vs-reproduction figures for the Google Docs report.

All qualitative comparisons use the matched paper input and the accepted
full-frame stretch reproduction branch. Attribution panels follow the paper's
red-white-blue convention: zero is white, positive/negative values share a
symmetric scale, and display interpolation is bilinear. The interpolation is
visual only and does not change the attribution arrays used by conformal masks.
"""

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


OUTPUT = ROOT / "outputs" / "report_comparisons"
CACHE = ROOT / "outputs" / "imagenette_cache_stretch"
RESULTS = ROOT / "outputs" / "imagenette_results_stretch"
CHECKPOINT = ROOT / "outputs" / "imagenette_resnet50_stretch" / "best.pt"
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
PAPER_SIZE = {
    "superpixel": [0.955, 0.367, 0.641, 0.589, 0.561],
    "scaled": [0.950, 0.337, 0.384, 0.479, 0.499],
    "pixelwise": [0.958, 0.374, 0.795, 0.674, 0.810],
    "summed": [0.975, 0.782, 0.865, 0.877, 0.907],
}
PAPER_FIDELITY = {
    "superpixel": [0.957, 0.960, 0.970, 0.961, 0.960],
    "scaled": [0.955, 0.965, 0.940, 0.946, 0.938],
    "pixelwise": [0.960, 0.848, 0.902, 0.872, 0.904],
    "summed": [0.989, 0.958, 0.908, 0.916, 0.930],
}
EXPLAINERS = [
    ("KernelSHAP", "kernel_shap_elements_n25_stretch"),
    ("FastSHAP", "fastshap_original_stretch"),
    ("GradientSHAP", "gradient_shap_captum_default_stretch"),
    ("Saliency", "saliency"),
    ("InputXGradient", "input_x_gradient"),
]
METHODS = ["superpixel", "scaled", "pixelwise", "summed"]


def load_display(split: str, index: int):
    config = json.loads(
        (ROOT / "outputs" / "imagenette_resnet50_stretch" / "config.json").read_text(
            encoding="utf-8"
        )
    )
    mean = np.asarray(config["normalization_mean"], dtype=np.float32)[:, None, None]
    std = np.asarray(config["normalization_std"], dtype=np.float32)[:, None, None]
    image = np.asarray(
        np.load(CACHE / split / "images.npy", mmap_mode="r")[index], dtype=np.float32
    )
    display = np.clip(image * std + mean, 0.0, 1.0).transpose(1, 2, 0)
    baseline = np.broadcast_to(mean, image.shape).transpose(1, 2, 0)
    segments = np.asarray(
        np.load(CACHE / split / "segmentations_normalized.npy", mmap_mode="r")[index]
    )
    return image, display, baseline, segments


def show_attribution(ax, attribution: np.ndarray, *, coarse_grid: int | None = None) -> None:
    shown = attribution
    if coarse_grid is not None:
        height, width = attribution.shape
        if height % coarse_grid == 0 and width % coarse_grid == 0:
            shown = attribution.reshape(
                coarse_grid,
                height // coarse_grid,
                coarse_grid,
                width // coarse_grid,
            ).mean(axis=(1, 3))
    limit = float(np.quantile(np.abs(shown), 0.995))
    if not np.isfinite(limit) or limit <= 0:
        limit = float(np.max(np.abs(shown))) or 1.0
    ax.imshow(
        shown,
        cmap="seismic",
        vmin=-limit,
        vmax=limit,
        interpolation="bilinear",
    )
    ax.axis("off")


def class_label(value: object) -> str:
    return str(value[0] if isinstance(value, (list, tuple)) else value)


def load_model():
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(state["class_names"]))
    model.load_state_dict(state["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    return model, state, device


def mask_for(name: str, method: str, attribution: np.ndarray, segments: np.ndarray, confidence: float):
    segmentation_tag = "segmentations_normalized" if method in {"superpixel", "scaled"} else "no_segments"
    scores = np.load(
        RESULTS / "calibration_scores" / f"{name}__{method}__{segmentation_tag}.npy"
    )
    conformal = ConformalImageExplainer(
        method,
        alpha=1.0 - confidence,
        rho=100,
        baseline=0.0,
        quantile_mode="paper",
        summed_order="descending",
        summed_accumulation="signed",
    )
    conformal.set_calibration_scores(scores)
    return conformal.masks(
        attribution[None],
        segmentations=segments[None] if method in {"superpixel", "scaled"} else None,
    )[0]


def render_metric_gaps(rows: list[dict]) -> dict:
    ours_size = np.zeros((4, 5), dtype=float)
    ours_fidelity = np.zeros((4, 5), dtype=float)
    for i, method in enumerate(METHODS):
        for j, (_, name) in enumerate(EXPLAINERS):
            row = next(
                item
                for item in rows
                if item["explainer"] == name
                and item["method"] == method
                and item["confidence"] == 0.95
            )
            ours_size[i, j] = row["mean_region_size"]
            ours_fidelity[i, j] = row["fidelity"]
    paper_size = np.asarray([PAPER_SIZE[m] for m in METHODS])
    paper_fidelity = np.asarray([PAPER_FIDELITY[m] for m in METHODS])
    deltas = [ours_size - paper_size, ours_fidelity - paper_fidelity]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), facecolor="white")
    labels = [label for label, _ in EXPLAINERS]
    method_labels = ["Super-Pixels", "Scaled Values", "Pixelwise", "Summed Values"]
    for ax, delta, title in zip(
        axes,
        deltas,
        ["SE size difference", "Fidelity difference"],
    ):
        limit = float(np.max(np.abs(delta)))
        image = ax.imshow(delta, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
        ax.set_xticks(range(5), labels=labels, rotation=28, ha="right")
        ax.set_yticks(range(4), labels=method_labels)
        ax.set_title(f"{title}\nreproduction - paper (target: 0)")
        for i in range(4):
            for j in range(5):
                color = "white" if abs(delta[i, j]) > 0.55 * limit else "black"
                ax.text(j, i, f"{delta[i, j]:+.3f}", ha="center", va="center", color=color, fontsize=9)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.035)
    fig.tight_layout()
    path = OUTPUT / "metric_gap_matrices.png"
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {
        "path": str(path),
        "size_mae": float(np.mean(np.abs(deltas[0]))),
        "fidelity_mae": float(np.mean(np.abs(deltas[1]))),
    }


def render_figure2(model, state, device) -> dict:
    index = 194
    image, display, baseline, segments = load_display("test", index)
    variants = {
        "FastSHAP": "fastshap_original_stretch",
        "GradientSHAP": "gradient_shap_captum_default_stretch",
    }
    attrs = {
        label: np.asarray(np.load(CACHE / "test" / f"{name}.npy", mmap_mode="r")[index])
        for label, name in variants.items()
    }
    masks = {
        label: mask_for(name, "scaled", attrs[label], segments, 0.95)
        for label, name in variants.items()
    }
    masked = np.stack([np.where(masks[label][None], image, 0.0) for label in variants])
    with torch.inference_mode():
        pred = model(torch.from_numpy(masked).to(device)).argmax(dim=1).cpu().tolist()
    pred_labels = {
        label: class_label(state["class_names"][p]) for label, p in zip(variants, pred)
    }

    boxes = [
        (282, 181, 434, 333),
        (449, 181, 601, 333),
        (604, 181, 756, 333),
        (769, 181, 922, 333),
        (925, 181, 1078, 333),
    ]
    paper_page = Image.open(ROOT / "tmp" / "pdfs" / "main-07.png").convert("RGB")
    paper_panels = [paper_page.crop(box) for box in boxes]
    fig, axes = plt.subplots(2, 5, figsize=(12.8, 5.25), facecolor="white")
    paper_titles = [
        "Paper: input",
        "Paper: FastSHAP",
        "Paper: SE 13.6%",
        "Paper: GradientSHAP",
        "Paper: SE 31.4%",
    ]
    for ax, panel, title in zip(axes[0], paper_panels, paper_titles):
        ax.imshow(panel)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    axes[1, 0].imshow(display)
    axes[1, 0].set_title("Reproduction: same input", fontsize=10)
    axes[1, 0].axis("off")
    for attr_col, mask_col, label in [(1, 2, "FastSHAP"), (3, 4, "GradientSHAP")]:
        show_attribution(
            axes[1, attr_col],
            attrs[label],
            coarse_grid=14 if label == "FastSHAP" else None,
        )
        axes[1, attr_col].set_title(f"Reproduction: {label}", fontsize=10)
        axes[1, mask_col].imshow(np.where(masks[label][..., None], display, baseline))
        axes[1, mask_col].set_title(
            f"Reproduction: SE {masks[label].mean():.1%}\nPred: {pred_labels[label]}", fontsize=10
        )
        axes[1, mask_col].axis("off")
    fig.suptitle("Figure 2 matched-input comparison - Scaled Values, 95% confidence", fontsize=13)
    plt.subplots_adjust(left=0.015, right=0.985, top=0.88, bottom=0.025, wspace=0.06, hspace=0.20)
    path = OUTPUT / "figure2_matched_style.png"
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {
        "path": str(path),
        "index": index,
        "fastshap_size": float(masks["FastSHAP"].mean()),
        "gradientshap_size": float(masks["GradientSHAP"].mean()),
        "predictions": pred_labels,
    }


def render_figure4(rows: list[dict]) -> dict:
    ours: dict[str, dict[str, list[float]]] = {}
    for method in PAPER_CURVES:
        ours[method] = {"fidelity": [], "size": []}
        for confidence in CONFIDENCES:
            row = next(
                item
                for item in rows
                if item["explainer"] == "fastshap_original_stretch"
                and item["method"] == method
                and item["confidence"] == confidence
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
    fig, axes = plt.subplots(2, 4, figsize=(13.8, 5.7), sharex=True, sharey="row", facecolor="white")
    x = np.asarray(CONFIDENCES) * 100
    for col, method in enumerate(PAPER_CURVES):
        for row_index, metric in enumerate(["fidelity", "size"]):
            ax = axes[row_index, col]
            ax.plot(x, PAPER_CURVES[method][metric], "o--", color="#555555", label="Paper")
            ax.plot(x, ours[method][metric], "o-", color=colors[method], label="Reproduction")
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
    fig.suptitle("Figure 4 comparison - Imagenette FastSHAP confidence curves", fontsize=13)
    plt.subplots_adjust(left=0.06, right=0.99, top=0.88, bottom=0.10, wspace=0.10, hspace=0.18)
    path = OUTPUT / "figure4_confidence_curves_latest.png"
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {
        "path": str(path),
        "size_mae": {m: float(np.mean(np.abs(np.asarray(PAPER_CURVES[m]["size"]) - ours[m]["size"]))) for m in PAPER_CURVES},
        "fidelity_mae": {m: float(np.mean(np.abs(np.asarray(PAPER_CURVES[m]["fidelity"]) - ours[m]["fidelity"]))) for m in PAPER_CURVES},
    }


def render_figure6(rows: list[dict]) -> dict:
    index = 2139
    _, display, baseline, segments = load_display("calibration", index)
    name = "fastshap_original_stretch"
    attribution = np.asarray(np.load(CACHE / "calibration" / f"{name}.npy", mmap_mode="r")[index])
    masks = {c: mask_for(name, "scaled", attribution, segments, c) for c in CONFIDENCES}
    metrics = {
        c: next(
            row for row in rows
            if row["explainer"] == name and row["method"] == "scaled" and row["confidence"] == c
        )
        for c in CONFIDENCES
    }

    boxes = [
        (240, 1335, 373, 1469),
        (389, 1335, 522, 1469),
        (538, 1335, 671, 1469),
        (687, 1335, 821, 1469),
        (836, 1335, 971, 1469),
        (987, 1335, 1121, 1469),
    ]
    paper_page = Image.open(ROOT / "tmp" / "pdfs" / "main-08.png").convert("RGB")
    paper_panels = [paper_page.crop(box) for box in boxes]
    fig, axes = plt.subplots(2, 6, figsize=(14.6, 5.25), facecolor="white")
    paper_titles = [
        "Paper: input",
        "Paper: FastSHAP",
        "85% - fidelity 91.0%",
        "90% - fidelity 93.4%",
        "95% - fidelity 96.5%",
        "99% - fidelity 98.9%",
    ]
    for ax, panel, title in zip(axes[0], paper_panels, paper_titles):
        ax.imshow(panel)
        ax.set_title(title, fontsize=9.5)
        ax.axis("off")
    axes[1, 0].imshow(display)
    axes[1, 0].set_title("Reproduction: same input", fontsize=9.5)
    axes[1, 0].axis("off")
    show_attribution(axes[1, 1], attribution, coarse_grid=14)
    axes[1, 1].set_title("Reproduction: FastSHAP", fontsize=9.5)
    for ax, confidence in zip(axes[1, 2:], CONFIDENCES):
        mask = masks[confidence]
        ax.imshow(np.where(mask[..., None], display, baseline))
        ax.set_title(
            f"{confidence:.0%} - fidelity {metrics[confidence]['fidelity']:.1%}\n"
            f"example SE {mask.mean():.1%}",
            fontsize=9.5,
        )
        ax.axis("off")
    fig.suptitle("Figure 6 matched-input comparison - FastSHAP, Scaled Values", fontsize=13)
    plt.subplots_adjust(left=0.012, right=0.988, top=0.88, bottom=0.025, wspace=0.055, hspace=0.20)
    path = OUTPUT / "figure6_matched_style.png"
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {
        "path": str(path),
        "index": index,
        "example_sizes": {str(c): float(masks[c].mean()) for c in CONFIDENCES},
        "test_fidelity": {str(c): float(metrics[c]["fidelity"]) for c in CONFIDENCES},
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = json.loads((RESULTS / "results.json").read_text(encoding="utf-8"))
    model, state, device = load_model()
    metadata = {
        "metric_gaps": render_metric_gaps(rows),
        "figure2": render_figure2(model, state, device),
        "figure4": render_figure4(rows),
        "figure6": render_figure6(rows),
        "heatmap_style": {
            "cmap": "seismic",
            "zero": "white",
            "normalization": "symmetric at per-image 99.5th percentile absolute attribution",
            "display_interpolation": "bilinear",
            "mask_baseline": "normalized zero (displayed as train-set channel mean)",
        },
    }
    (OUTPUT / "report_comparisons.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
