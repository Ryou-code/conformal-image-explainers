"""Compare the two GradientSHAP reconstructions with the paper's Figure 2."""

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


PAPER_BOXES = [(282, 181, 434, 333), (769, 181, 922, 333), (925, 181, 1078, 333)]
VARIANTS = {
    "Captum default": "gradient_shap_captum_default",
    "Black/white · n=32 · stdev=0.1": "gradient_shap_bw_n32_s01",
}


def main() -> None:
    cache = ROOT / "outputs" / "imagenette_cache" / "test"
    results = ROOT / "outputs" / "imagenette_results_protocol_ablation"
    output = ROOT / "outputs" / "paper_reference_comparison"
    output.mkdir(parents=True, exist_ok=True)
    index = 194

    config = json.loads(
        (ROOT / "outputs" / "imagenette_resnet50" / "config.json").read_text(encoding="utf-8")
    )
    mean = np.asarray(config["normalization_mean"], dtype=np.float32)[:, None, None]
    std = np.asarray(config["normalization_std"], dtype=np.float32)[:, None, None]
    image = np.asarray(np.load(cache / "images.npy", mmap_mode="r")[index], dtype=np.float32)
    display = np.clip(image * std + mean, 0.0, 1.0).transpose(1, 2, 0)
    display_baseline = np.broadcast_to(mean, image.shape).transpose(1, 2, 0)
    segments = np.asarray(
        np.load(cache / "segmentations_normalized.npy", mmap_mode="r")[index]
    )

    attrs: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    for label, name in VARIANTS.items():
        attrs[label] = np.asarray(
            np.load(cache / f"{name}.npy", mmap_mode="r")[index], dtype=np.float32
        )
        scores = np.load(
            results / "calibration_scores" / f"{name}__scaled__segmentations_normalized.npy"
        )
        conformal = ConformalImageExplainer(
            "scaled", alpha=0.05, rho=100, baseline=0.0, quantile_mode="paper"
        )
        conformal.set_calibration_scores(scores)
        masks[label] = conformal.masks(
            attrs[label][None], segmentations=segments[None]
        )[0]

    checkpoint = torch.load(
        ROOT / "outputs" / "imagenette_resnet50" / "best.pt",
        map_location="cpu",
        weights_only=False,
    )
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(checkpoint["class_names"]))
    model.load_state_dict(checkpoint["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    masked = np.stack([np.where(masks[label][None], image, 0.0) for label in VARIANTS])
    with torch.inference_mode():
        predicted = model(torch.from_numpy(masked).to(device)).argmax(dim=1).cpu().tolist()

    paper_page = Image.open(ROOT / "tmp" / "pdfs" / "main-07.png").convert("RGB")
    paper_panels = [paper_page.crop(box) for box in PAPER_BOXES]
    fig, axes = plt.subplots(3, 3, figsize=(8.8, 8.5), facecolor="white")
    for ax, panel, title in zip(
        axes[0], paper_panels, ["Paper: input", "Paper: GradientSHAP", "Paper: SE 31.4%"]
    ):
        ax.imshow(panel)
        ax.set_title(title, fontsize=10.5)
        ax.axis("off")

    for row, label in enumerate(VARIANTS, start=1):
        axes[row, 0].imshow(display)
        axes[row, 0].set_title("Matched Imagenette input", fontsize=10.5)
        limit = float(np.quantile(np.abs(attrs[label]), 0.995))
        axes[row, 1].imshow(attrs[label], cmap="coolwarm", vmin=-limit, vmax=limit)
        axes[row, 1].set_title(label, fontsize=10.5)
        axes[row, 2].imshow(np.where(masks[label][..., None], display, display_baseline))
        class_name = checkpoint["class_names"][predicted[row - 1]]
        if isinstance(class_name, (list, tuple)):
            class_name = class_name[0]
        axes[row, 2].set_title(
            f"Ours: SE {masks[label].mean():.1%}\nPred: {class_name}", fontsize=10.5
        )
        for ax in axes[row]:
            ax.axis("off")

    fig.suptitle("Figure 2 GradientSHAP reconstruction · Scaled Values · 95%", fontsize=14)
    plt.subplots_adjust(left=0.02, right=0.98, top=0.91, bottom=0.02, wspace=0.08, hspace=0.16)
    path = output / "figure2_gradientshap_default_vs_candidate.png"
    fig.savefig(path, dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(
        json.dumps(
            {
                "path": str(path),
                "paper_size": 0.314,
                "sizes": {label: float(masks[label].mean()) for label in VARIANTS},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
