"""Fast single-image GradientSHAP sweep against the paper's Figure 2 heatmap."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image
import torch
from captum.attr import GradientShap
from torch import nn
from torchvision import models

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "gradient_shap_figure2_sweep"


def load_model(device: torch.device):
    state = torch.load(
        ROOT / "outputs" / "imagenette_resnet50" / "best.pt",
        map_location="cpu",
        weights_only=False,
    )
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(state["class_names"]))
    model.load_state_dict(state["model"])
    return model.to(device).eval(), state


def normalized_correlation(left: np.ndarray, right: np.ndarray) -> float:
    a = (left - left.mean()) / (left.std() + 1e-8)
    b = (right - right.mean()) / (right.std() + 1e-8)
    return float(np.mean(a * b))


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    model, state = load_model(device)
    explainer = GradientShap(model)

    config = json.loads(
        (ROOT / "outputs" / "imagenette_resnet50" / "config.json").read_text(encoding="utf-8")
    )
    mean = np.asarray(config["normalization_mean"], dtype=np.float32)[:, None, None]
    std = np.asarray(config["normalization_std"], dtype=np.float32)[:, None, None]

    source = Image.open(
        ROOT / "outputs" / "paper_reference_comparison" / "figure2_source.JPEG"
    ).convert("RGB")
    source = source.resize((224, 224), Image.Resampling.BILINEAR)
    display = np.asarray(source, dtype=np.float32) / 255.0
    image = (display.transpose(2, 0, 1) - mean) / std
    x = torch.from_numpy(image[None]).to(device)
    with torch.inference_mode():
        target = model(x).argmax(dim=1)

    paper_page = Image.open(ROOT / "tmp" / "pdfs" / "main-07.png").convert("RGB")
    paper_heatmap = paper_page.crop((772, 184, 919, 330)).resize(
        (224, 224), Image.Resampling.BILINEAR
    )
    paper_rgb = np.asarray(paper_heatmap, dtype=np.float32) / 255.0
    paper_proxy = paper_rgb[..., 0] - paper_rgb[..., 2]

    calibration = np.load(
        ROOT / "outputs" / "imagenette_cache" / "calibration" / "images.npy",
        mmap_mode="r",
    )
    rng = np.random.default_rng(2025)
    background_indices = rng.choice(len(calibration), size=8, replace=False)
    random_background = torch.from_numpy(
        np.asarray(calibration[background_indices], dtype=np.float32)
    ).to(device)
    zero = torch.zeros((1, 3, 224, 224), device=device)
    black_np = np.broadcast_to((np.zeros_like(mean) - mean) / std, image.shape).copy()
    white_np = np.broadcast_to((np.ones_like(mean) - mean) / std, image.shape).copy()
    black = torch.from_numpy(black_np[None]).to(device)
    white = torch.from_numpy(white_np[None]).to(device)
    baselines = {
        "zero": zero,
        "black_white": torch.cat([black, white], dim=0),
        "random8": random_background,
    }

    rows: list[dict] = []
    maps: dict[str, np.ndarray] = {}
    for baseline_name, baseline in baselines.items():
        for n_samples in (1, 5, 16, 32):
            for stdev in (0.0, 0.05, 0.1, 0.2):
                seed = 2025 + len(rows)
                torch.manual_seed(seed)
                attr = explainer.attribute(
                    x,
                    baselines=baseline,
                    n_samples=n_samples,
                    stdevs=stdev,
                    target=target,
                ).sum(dim=1)[0]
                values = attr.detach().float().cpu().numpy()
                key = f"{baseline_name}_n{n_samples}_s{stdev:g}"
                maps[key] = values
                rows.append(
                    {
                        "key": key,
                        "baseline": baseline_name,
                        "n_samples": n_samples,
                        "stdev": stdev,
                        "paper_signed_color_correlation": normalized_correlation(
                            values, paper_proxy
                        ),
                    }
                )

    rows.sort(key=lambda item: item["paper_signed_color_correlation"], reverse=True)
    top = rows[:12]
    fig, axes = plt.subplots(3, 4, figsize=(11.5, 8.8), facecolor="white")
    for ax, row in zip(axes.flat, top):
        values = maps[row["key"]]
        limit = float(np.quantile(np.abs(values), 0.995))
        ax.imshow(values, cmap="coolwarm", vmin=-limit, vmax=limit)
        ax.set_title(
            f"{row['baseline']} · n={row['n_samples']} · s={row['stdev']:g}\n"
            f"corr={row['paper_signed_color_correlation']:.3f}",
            fontsize=9.5,
        )
        ax.axis("off")
    fig.suptitle(
        "GradientSHAP Figure 2 sweep on paper-native input - top visual matches",
        fontsize=14,
    )
    plt.subplots_adjust(left=0.02, right=0.98, top=0.91, bottom=0.02, wspace=0.08, hspace=0.18)
    fig.savefig(OUTPUT / "top_candidates.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    np.save(OUTPUT / "best_map.npy", maps[top[0]["key"]])
    (OUTPUT / "results.json").write_text(
        json.dumps(
            {
                "input": "paper-native direct resize to 224x224",
                "prediction": state["class_names"][int(target.item())],
                "background_indices": background_indices.tolist(),
                "ranking": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(top[:5], indent=2))


if __name__ == "__main__":
    main()
