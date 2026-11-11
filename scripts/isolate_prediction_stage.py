"""Evaluate identical conformal masks under alternative image predictors."""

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


CACHE = ROOT / "outputs" / "imagenette_cache_stretch"
RESULTS = ROOT / "outputs" / "imagenette_results_stretch"
OUTPUT = ROOT / "outputs" / "stage_isolation"
CHECKPOINTS = {
    "reference_smoothed_v2": ROOT / "outputs" / "imagenette_resnet50_stretch" / "best.pt",
    "no_label_smoothing_v2": ROOT / "outputs" / "imagenette_resnet50_stretch_nosmooth" / "best.pt",
    "smoothed_v1": ROOT / "outputs" / "imagenette_resnet50_stretch_v1" / "best.pt",
    "random_initialization": ROOT / "outputs" / "imagenette_resnet50_stretch_random" / "best.pt",
}
EXPLAINERS = {
    "FastSHAP": "fastshap_original_stretch",
    "GradientSHAP": "gradient_shap_captum_default_stretch",
    "Saliency": "saliency",
    "InputXGradient": "input_x_gradient",
}


def load_model(path: Path, device: torch.device) -> nn.Module:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(checkpoint["class_names"]))
    model.load_state_dict(checkpoint["model"])
    return model.to(device, memory_format=torch.channels_last).eval()


@torch.inference_mode()
def predict(
    model: nn.Module,
    images: np.ndarray,
    device: torch.device,
    *,
    masks: np.ndarray | None = None,
    batch_size: int = 128,
) -> np.ndarray:
    outputs = []
    for start in range(0, len(images), batch_size):
        stop = min(start + batch_size, len(images))
        batch = np.asarray(images[start:stop], dtype=np.float32)
        if masks is not None:
            batch = np.where(masks[start:stop, None], batch, 0.0)
        inputs = torch.from_numpy(batch).to(device, memory_format=torch.channels_last)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            outputs.append(model(inputs).argmax(dim=1).cpu().numpy())
    return np.concatenate(outputs)


def fixed_masks() -> dict[str, np.ndarray]:
    test_root = CACHE / "test"
    segments = np.load(test_root / "segmentations_normalized.npy", mmap_mode="r")
    masks = {}
    for label, name in EXPLAINERS.items():
        attributions = np.load(test_root / f"{name}.npy", mmap_mode="r")
        scores = np.load(
            RESULTS
            / "calibration_scores"
            / f"{name}__scaled__segmentations_normalized.npy"
        )
        conformal = ConformalImageExplainer(
            "scaled",
            alpha=0.05,
            rho=100,
            baseline=0.0,
            quantile_mode="paper",
        )
        conformal.set_calibration_scores(scores, alpha=0.05)
        masks[label] = conformal.masks(attributions, segmentations=segments)
    return masks


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    images = np.load(CACHE / "test" / "images.npy", mmap_mode="r")
    labels = np.load(CACHE / "test" / "labels.npy", mmap_mode="r")
    masks = fixed_masks()
    rows = []
    reference_predictions = None
    for model_name, checkpoint in CHECKPOINTS.items():
        model = load_model(checkpoint, device)
        full = predict(model, images, device)
        if reference_predictions is None:
            reference_predictions = full.copy()
        row = {
            "predictor": model_name,
            "checkpoint": str(checkpoint.relative_to(ROOT)),
            "full_accuracy": float(np.mean(full == labels)),
            "full_prediction_agreement_with_reference": float(
                np.mean(full == reference_predictions)
            ),
            "fixed_mask_fidelity": {},
        }
        for label, mask in masks.items():
            masked = predict(model, images, device, masks=mask)
            row["fixed_mask_fidelity"][label] = float(np.mean(masked == full))
        rows.append(row)
        del model
        torch.cuda.empty_cache()

    reference = rows[0]["fixed_mask_fidelity"]
    for row in rows:
        row["fidelity_delta_from_reference"] = {
            label: float(row["fixed_mask_fidelity"][label] - reference[label])
            for label in EXPLAINERS
        }
    report = {
        "design": (
            "Masks are generated once from the reference model's cached "
            "attributions and calibration scores, then evaluated unchanged "
            "under four predictors trained on the same stretched inputs."
        ),
        "confidence": 0.95,
        "method": "scaled",
        "mask_mean_region_size": {
            label: float(mask.mean()) for label, mask in masks.items()
        },
        "models": rows,
    }
    path = OUTPUT / "prediction_stage.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
