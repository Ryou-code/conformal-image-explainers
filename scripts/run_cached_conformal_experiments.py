"""Run all conformity functions/confidence levels on cached attributions."""

from __future__ import annotations

import argparse
import csv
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


def load_model(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(checkpoint["class_names"]))
    model.load_state_dict(checkpoint["model"])
    return model.to(device, memory_format=torch.channels_last).eval()


def predictor_for(model, device):
    def predict(batch: np.ndarray) -> np.ndarray:
        inputs = torch.as_tensor(batch, dtype=torch.float32, device=device)
        inputs = inputs.contiguous(memory_format=torch.channels_last)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return model(inputs).float().cpu().numpy()

    return predict


def load_split(cache_dir: Path, split: str, explainer: str, segmentation_name: str):
    root = cache_dir / split
    return {
        "images": np.load(root / "images.npy", mmap_mode="r"),
        "attributions": np.load(root / f"{explainer}.npy", mmap_mode="r"),
        "segmentations": np.load(root / segmentation_name, mmap_mode="r"),
        "predictions": np.load(root / "predictions.npy", mmap_mode="r"),
    }


def write_results(rows: list[dict], json_path: Path, csv_path: Path) -> None:
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if rows:
        fieldnames = list(rows[0])
        known = set(fieldnames)
        for row in rows[1:]:
            for field in row:
                if field not in known:
                    fieldnames.append(field)
                    known.add(field)
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "outputs" / "imagenette_cache")
    parser.add_argument(
        "--checkpoint", type=Path, default=ROOT / "outputs" / "imagenette_resnet50" / "best.pt"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "imagenette_results_protocol_ablation",
    )
    parser.add_argument(
        "--explainers",
        nargs="+",
        default=[
            "saliency",
            "input_x_gradient",
            "gradient_shap_captum_default",
            "kernel_shap_elements_n25",
        ],
    )
    parser.add_argument(
        "--methods", nargs="+", default=["pixelwise", "superpixel", "scaled", "summed"]
    )
    parser.add_argument("--confidences", nargs="+", type=float, default=[0.99, 0.95, 0.90, 0.85])
    parser.add_argument("--rho", type=int, default=100)
    parser.add_argument("--segmentation-name", default="segmentations_normalized.npy")
    parser.add_argument("--quantile-mode", choices=["exact", "paper"], default="paper")
    parser.add_argument(
        "--summed-order",
        choices=["descending", "ascending_absolute"],
        default="descending",
        help="Use ascending_absolute only for the empirical paper-compatibility ablation.",
    )
    parser.add_argument(
        "--summed-accumulation",
        choices=["signed", "absolute"],
        default="signed",
        help="Paper Equation (5) uses signed cumulative attribution; absolute is the legacy mode.",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    model = load_model(args.checkpoint, device)
    predict = predictor_for(model, device)
    results_path = args.output_dir / "results.json"
    csv_path = args.output_dir / "results.csv"
    scores_dir = args.output_dir / "calibration_scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    rows = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else []
    def protocol_key(row):
        is_summed = row["method"] == "summed"
        return (
            row["explainer"],
            row["method"],
            row["confidence"],
            row.get("segmentation_name", "segmentations.npy"),
            row.get("quantile_mode", "exact"),
            row.get("summed_order", "descending") if is_summed else "n/a",
            row.get("summed_accumulation", "absolute") if is_summed else "n/a",
        )

    completed = {protocol_key(r) for r in rows}

    for explainer_name in args.explainers:
        calibration = load_split(
            args.cache_dir, "calibration", explainer_name, args.segmentation_name
        )
        test = load_split(args.cache_dir, "test", explainer_name, args.segmentation_name)
        for method in args.methods:
            required = [
                confidence
                for confidence in args.confidences
                if (
                    explainer_name,
                    method,
                    confidence,
                    args.segmentation_name,
                    args.quantile_mode,
                    args.summed_order if method == "summed" else "n/a",
                    args.summed_accumulation if method == "summed" else "n/a",
                ) not in completed
            ]
            if not required:
                continue
            started = time.time()
            conformal = ConformalImageExplainer(
                method,
                alpha=1.0 - required[0],
                rho=args.rho,
                baseline=0.0,
                batch_size=args.batch_size,
                quantile_mode=args.quantile_mode,
                summed_order=args.summed_order,
                summed_accumulation=args.summed_accumulation,
            )
            segmentations = (
                calibration["segmentations"] if method in {"superpixel", "scaled"} else None
            )
            segmentation_tag = (
                Path(args.segmentation_name).stem
                if method in {"superpixel", "scaled"}
                else "no_segments"
            )
            scores_path = scores_dir / f"{explainer_name}__{method}__{segmentation_tag}.npy"
            legacy_scores_path = scores_dir / f"{explainer_name}__{method}.npy"
            legacy_is_compatible = (
                method not in {"superpixel", "scaled"}
                or args.segmentation_name == "segmentations.npy"
            )
            if scores_path.exists():
                fitted = conformal.set_calibration_scores(np.load(scores_path))
            elif legacy_is_compatible and legacy_scores_path.exists():
                fitted = conformal.set_calibration_scores(np.load(legacy_scores_path))
                np.save(scores_path, fitted.per_image_scores)
            else:
                fitted = conformal.fit(
                    calibration["images"],
                    calibration["attributions"],
                    predict,
                    segmentations=segmentations,
                    original_predictions=calibration["predictions"],
                )
                np.save(scores_path, fitted.per_image_scores)
            calibration_seconds = time.time() - started
            finite = np.isfinite(fitted.per_image_scores)
            for confidence in required:
                fitted = conformal.recalibrate(1.0 - confidence)
                test_segments = test["segmentations"] if method in {"superpixel", "scaled"} else None
                evaluation_started = time.time()
                evaluation = conformal.evaluate(
                    test["images"],
                    test["attributions"],
                    predict,
                    segmentations=test_segments,
                    original_predictions=test["predictions"],
                )
                row = {
                    "dataset": "imagenette",
                    "explainer": explainer_name,
                    "method": method,
                    "confidence": confidence,
                    "alpha": 1.0 - confidence,
                    "threshold": fitted.threshold,
                    "fidelity": evaluation.fidelity,
                    "mean_region_size": evaluation.mean_region_size,
                    "region_size_std": evaluation.region_size_std,
                    "calibration_size": fitted.calibration_size,
                    "finite_calibration_fraction": float(finite.mean()),
                    "calibration_seconds": calibration_seconds,
                    "evaluation_seconds": time.time() - evaluation_started,
                    "rho": args.rho,
                    "segmentation_name": args.segmentation_name,
                    "quantile_mode": args.quantile_mode,
                    "summed_order": args.summed_order,
                    "summed_accumulation": args.summed_accumulation,
                }
                rows.append(row)
                completed.add(
                    (
                        explainer_name,
                        method,
                        confidence,
                        args.segmentation_name,
                        args.quantile_mode,
                        args.summed_order if method == "summed" else "n/a",
                        args.summed_accumulation if method == "summed" else "n/a",
                    )
                )
                write_results(rows, results_path, csv_path)
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
