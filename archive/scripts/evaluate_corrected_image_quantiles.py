"""Re-evaluate cached FastSHAP paths with corrected exact conformal quantiles."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conformal_explainer import ConformalImageExplainer


def load_model(path: Path, device: torch.device) -> nn.Module:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(checkpoint["class_names"]))
    model.load_state_dict(checkpoint["model"])
    return model.to(device, memory_format=torch.channels_last).eval()


def predictor(model: nn.Module, device: torch.device):
    def predict(batch: np.ndarray) -> np.ndarray:
        inputs = torch.as_tensor(batch, dtype=torch.float32, device=device)
        inputs = inputs.contiguous(memory_format=torch.channels_last)
        with torch.inference_mode(), torch.autocast(
            device_type="cuda", dtype=torch.bfloat16
        ):
            return model(inputs).float().cpu().numpy()

    return predict


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    device = torch.device("cuda")
    cache = ROOT / "outputs" / "imagenette_cache_stretch" / "test"
    result_root = ROOT / "outputs" / "imagenette_results_stretch"
    name = "fastshap_original_stretch"
    images = np.load(cache / "images.npy", mmap_mode="r")
    attrs = np.load(cache / f"{name}.npy", mmap_mode="r")
    segments = np.load(cache / "segmentations_normalized.npy", mmap_mode="r")
    original = np.load(cache / "predictions.npy", mmap_mode="r")
    model = load_model(
        ROOT / "outputs" / "imagenette_resnet50_stretch" / "best.pt", device
    )
    predict = predictor(model, device)
    rows = []
    for method in ("pixelwise", "superpixel", "scaled", "summed"):
        tag = "segmentations_normalized" if method in {"superpixel", "scaled"} else "no_segments"
        scores = np.load(
            result_root / "calibration_scores" / f"{name}__{method}__{tag}.npy"
        )
        conformal = ConformalImageExplainer(
            method,
            alpha=0.05,
            rho=100,
            baseline=0.0,
            batch_size=256,
            quantile_mode="exact",
            summed_order="descending",
            summed_accumulation="signed",
        )
        conformal.set_calibration_scores(scores)
        for confidence in (0.85, 0.90, 0.95, 0.99):
            fitted = conformal.recalibrate(1.0 - confidence)
            evaluation = conformal.evaluate(
                images,
                attrs,
                predict,
                segmentations=segments if method in {"superpixel", "scaled"} else None,
                original_predictions=original,
            )
            rows.append(
                {
                    "method": method,
                    "confidence": confidence,
                    "threshold": fitted.threshold,
                    "fidelity": evaluation.fidelity,
                    "mean_region_size": evaluation.mean_region_size,
                }
            )
    output = ROOT / "outputs" / "conformal_subset_validation"
    output.mkdir(parents=True, exist_ok=True)
    path = output / "imagenette_corrected_exact.json"
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
