"""Screen gradient target/channel-reduction variants on cached subsets."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conformal_explainer import ConformalImageExplainer


PAPER = {
    ("saliency", "pixelwise"): (0.872, 0.674, 0.080),
    ("saliency", "scaled"): (0.946, 0.479, 0.145),
    ("ixg", "pixelwise"): (0.904, 0.810, 0.090),
    ("ixg", "scaled"): (0.938, 0.499, 0.156),
}


def load_model(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(checkpoint["class_names"]))
    model.load_state_dict(checkpoint["model"])
    return model.to(device, memory_format=torch.channels_last).eval()


def predictor_for(model, device):
    def predict(batch: np.ndarray):
        x = torch.as_tensor(batch, dtype=torch.float32, device=device)
        x = x.contiguous(memory_format=torch.channels_last)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return model(x).float().cpu().numpy()

    return predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache-dir", type=Path, default=ROOT / "outputs/imagenette_cache_stretch"
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=ROOT / "outputs/imagenette_resnet50_stretch/best.pt"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "outputs/gradient_reduction_screen.json"
    )
    parser.add_argument("--calibration-size", type=int, default=512)
    parser.add_argument("--test-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--percentile-step", type=int, default=5)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    device = torch.device("cuda")
    model = load_model(args.checkpoint, device)
    predict = predictor_for(model, device)
    cal_root, test_root = args.cache_dir / "calibration", args.cache_dir / "test"
    cal_images = np.load(cal_root / "images.npy", mmap_mode="r")[: args.calibration_size]
    test_images = np.load(test_root / "images.npy", mmap_mode="r")[: args.test_size]
    cal_predictions = np.load(cal_root / "predictions.npy", mmap_mode="r")[: args.calibration_size]
    test_predictions = np.load(test_root / "predictions.npy", mmap_mode="r")[: args.test_size]
    cal_segments = np.load(cal_root / "segmentations_normalized.npy", mmap_mode="r")[: args.calibration_size]
    test_segments = np.load(test_root / "segmentations_normalized.npy", mmap_mode="r")[: args.test_size]

    candidates = [
        "saliency",
        "saliency_logit_maxabs",
        "saliency_logit_l2",
        "saliency_prob_abssum",
        "saliency_prob_maxabs",
        "saliency_prob_l2",
        "input_x_gradient",
        "ixg_logit_abssum",
        "ixg_logit_maxabs",
        "ixg_logit_l2",
        "ixg_prob_signedsum",
        "ixg_prob_abssum",
        "ixg_prob_maxabs",
        "ixg_prob_l2",
    ]
    rows = []
    for candidate in candidates:
        family = "saliency" if candidate.startswith("saliency") else "ixg"
        cal_attr = np.load(cal_root / f"{candidate}.npy", mmap_mode="r")[: args.calibration_size]
        test_attr = np.load(test_root / f"{candidate}.npy", mmap_mode="r")[: args.test_size]
        for method in ("pixelwise", "scaled"):
            started = time.time()
            conformal = ConformalImageExplainer(
                method,
                alpha=0.05,
                percentiles=tuple(range(100 - args.percentile_step, 0, -args.percentile_step)),
                rho=100,
                baseline=0.0,
                batch_size=args.batch_size,
                quantile_mode="paper",
                summed_order="descending",
                summed_accumulation="signed",
            )
            fitted = conformal.fit(
                cal_images,
                cal_attr,
                predict,
                segmentations=cal_segments if method == "scaled" else None,
                original_predictions=cal_predictions,
            )
            evaluation = conformal.evaluate(
                test_images,
                test_attr,
                predict,
                segmentations=test_segments if method == "scaled" else None,
                original_predictions=test_predictions,
            )
            target_fidelity, target_size, target_std = PAPER[(family, method)]
            row = {
                "candidate": candidate,
                "family": family,
                "method": method,
                "threshold": fitted.threshold,
                "fidelity": evaluation.fidelity,
                "mean_region_size": evaluation.mean_region_size,
                "region_size_std": evaluation.region_size_std,
                "fidelity_abs_error": abs(evaluation.fidelity - target_fidelity),
                "size_abs_error": abs(evaluation.mean_region_size - target_size),
                "std_abs_error": abs(evaluation.region_size_std - target_std),
                "seconds": time.time() - started,
            }
            rows.append(row)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
            print(json.dumps(row), flush=True)

    ranking = []
    for candidate in candidates:
        selected = [row for row in rows if row["candidate"] == candidate]
        ranking.append(
            {
                "candidate": candidate,
                "family": selected[0]["family"],
                "joint_mae": float(
                    np.mean(
                        [
                            value
                            for row in selected
                            for value in (
                                row["fidelity_abs_error"],
                                row["size_abs_error"],
                                row["std_abs_error"],
                            )
                        ]
                    )
                ),
                "fidelity_mae": float(np.mean([row["fidelity_abs_error"] for row in selected])),
                "size_mae": float(np.mean([row["size_abs_error"] for row in selected])),
                "std_mae": float(np.mean([row["std_abs_error"] for row in selected])),
            }
        )
    ranking.sort(key=lambda row: (row["family"], row["joint_mae"]))
    ranking_path = args.output.with_name(args.output.stem + "_ranking.json")
    ranking_path.write_text(json.dumps(ranking, indent=2), encoding="utf-8")
    print(json.dumps({"ranking": ranking}), flush=True)


if __name__ == "__main__":
    main()
