"""Search plausible Imagenette calibration/test splits without recaching attributions.

The paper reports the split sizes but not the indices or random seed.  The two
existing cache partitions together cover the complete official validation set,
so this script restores every item to its official index, computes missing
per-image calibration scores once, and evaluates alternative splits cheaply.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conformal_explainer import ConformalImageExplainer
from conformal_explainer.experiment.imagenette import ImagenetteProtocol


PAPER_95 = {
    ("saliency", "superpixel"): (0.961, 0.589, 0.264),
    ("saliency", "scaled"): (0.946, 0.479, 0.145),
    ("input_x_gradient", "superpixel"): (0.960, 0.561, 0.257),
    ("input_x_gradient", "scaled"): (0.938, 0.499, 0.156),
}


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


def cache_path(results_dir: Path, explainer: str, method: str) -> Path:
    segment_tag = "segmentations_normalized" if method in {"superpixel", "scaled"} else "no_segments"
    return results_dir / "calibration_scores" / f"{explainer}__{method}__{segment_tag}.npy"


def take_combined(calibration, test, indices, cal_lookup, test_lookup):
    """Gather official validation indices from the two existing cache arrays."""

    indices = np.asarray(indices, dtype=np.int64)
    output = np.empty((len(indices), *calibration.shape[1:]), dtype=calibration.dtype)
    cal_positions = cal_lookup[indices]
    from_cal = cal_positions >= 0
    if from_cal.any():
        output[from_cal] = calibration[cal_positions[from_cal]]
    if (~from_cal).any():
        output[~from_cal] = test[test_lookup[indices[~from_cal]]]
    return output


def custom_stratified(targets: np.ndarray, test_size: int, seed: int):
    classes, counts = np.unique(targets, return_counts=True)
    exact = counts * (test_size / len(targets))
    allocations = np.floor(exact).astype(int)
    remainder = test_size - int(allocations.sum())
    order = np.argsort(-(exact - allocations), kind="stable")
    allocations[order[:remainder]] += 1
    rng = np.random.default_rng(seed)
    calibration, test = [], []
    for class_id, allocation in zip(classes, allocations):
        indices = np.flatnonzero(targets == class_id)
        rng.shuffle(indices)
        test.extend(indices[:allocation].tolist())
        calibration.extend(indices[allocation:].tolist())
    rng.shuffle(calibration)
    rng.shuffle(test)
    return np.asarray(calibration), np.asarray(test)


def candidate_split(algorithm: str, seed: int, targets: np.ndarray, test_size: int):
    indices = np.arange(len(targets))
    if algorithm == "sklearn_stratified":
        cal, test = train_test_split(
            indices, test_size=test_size, random_state=seed, stratify=targets
        )
    elif algorithm == "sklearn_unstratified":
        cal, test = train_test_split(indices, test_size=test_size, random_state=seed)
    elif algorithm == "default_rng_first":
        permutation = np.random.default_rng(seed).permutation(indices)
        test, cal = permutation[:test_size], permutation[test_size:]
    elif algorithm == "randomstate_first":
        permutation = np.random.RandomState(seed).permutation(indices)
        test, cal = permutation[:test_size], permutation[test_size:]
    elif algorithm == "torch_first":
        permutation = torch.randperm(len(indices), generator=torch.Generator().manual_seed(seed)).numpy()
        test, cal = permutation[:test_size], permutation[test_size:]
    elif algorithm == "custom_stratified":
        cal, test = custom_stratified(targets, test_size, seed)
    else:
        raise ValueError(algorithm)
    return np.asarray(cal, dtype=np.int64), np.asarray(test, dtype=np.int64)


def write_rows(rows: list[dict], output_dir: Path):
    (output_dir / "rows.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if not rows:
        return
    with (output_dir / "rows.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict], output_dir: Path):
    groups: dict[tuple[str, int], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["algorithm"], row["seed"]), []).append(row)
    ranking = []
    for (algorithm, seed), items in groups.items():
        ranking.append(
            {
                "algorithm": algorithm,
                "seed": seed,
                "n_metrics": len(items),
                "fidelity_mae": float(np.mean([r["fidelity_abs_error"] for r in items])),
                "size_mae": float(np.mean([r["size_abs_error"] for r in items])),
                "std_mae": float(np.mean([r["std_abs_error"] for r in items])),
                "joint_mae": float(
                    np.mean(
                        [
                            value
                            for r in items
                            for value in (
                                r["fidelity_abs_error"],
                                r["size_abs_error"],
                                r["std_abs_error"],
                            )
                        ]
                    )
                ),
            }
        )
    ranking.sort(key=lambda row: row["joint_mae"])
    (output_dir / "ranking.json").write_text(json.dumps(ranking, indent=2), encoding="utf-8")
    with (output_dir / "ranking.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ranking[0]))
        writer.writeheader()
        writer.writerows(ranking)
    return ranking


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "outputs/imagenette_cache_stretch")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "outputs/imagenette_resnet50_stretch/best.pt")
    parser.add_argument("--split-file", type=Path, default=ROOT / "outputs/imagenette_split.json")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "outputs/imagenette_results_stretch")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/imagenette_split_sweep_stretch")
    parser.add_argument("--explainers", nargs="+", default=["saliency", "input_x_gradient"])
    parser.add_argument("--methods", nargs="+", default=["superpixel", "scaled"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 7, 42, 123, 1337, 2023, 2024, 2025])
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=[
            "sklearn_stratified",
            "sklearn_unstratified",
            "default_rng_first",
            "randomstate_first",
            "torch_first",
            "custom_stratified",
        ],
    )
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    test_score_dir = args.output_dir / "test_scores"
    test_score_dir.mkdir(exist_ok=True)

    protocol = ImagenetteProtocol.load(args.split_file)
    cal_indices = np.asarray(protocol.calibration_indices, dtype=np.int64)
    test_indices = np.asarray(protocol.test_indices, dtype=np.int64)
    total = len(cal_indices) + len(test_indices)
    if set(cal_indices).intersection(test_indices) or set(np.r_[cal_indices, test_indices]) != set(range(total)):
        raise RuntimeError("cached partitions do not exactly cover the official validation set")
    cal_lookup = np.full(total, -1, dtype=np.int64)
    test_lookup = np.full(total, -1, dtype=np.int64)
    cal_lookup[cal_indices] = np.arange(len(cal_indices))
    test_lookup[test_indices] = np.arange(len(test_indices))

    cal_root, test_root = args.cache_dir / "calibration", args.cache_dir / "test"
    cal_labels = np.load(cal_root / "labels.npy", mmap_mode="r")
    test_labels = np.load(test_root / "labels.npy", mmap_mode="r")
    targets = np.empty(total, dtype=np.int64)
    targets[cal_indices], targets[test_indices] = cal_labels, test_labels

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    model = load_model(args.checkpoint, device)
    predict = predictor_for(model, device)

    cal_images = np.load(cal_root / "images.npy", mmap_mode="r")
    test_images = np.load(test_root / "images.npy", mmap_mode="r")
    cal_segments = np.load(cal_root / "segmentations_normalized.npy", mmap_mode="r")
    test_segments = np.load(test_root / "segmentations_normalized.npy", mmap_mode="r")
    cal_predictions = np.load(cal_root / "predictions.npy", mmap_mode="r")
    test_predictions = np.load(test_root / "predictions.npy", mmap_mode="r")

    full_scores = {}
    for explainer in args.explainers:
        test_attr = np.load(test_root / f"{explainer}.npy", mmap_mode="r")
        for method in args.methods:
            existing = cache_path(args.results_dir, explainer, method)
            if not existing.exists():
                raise FileNotFoundError(existing)
            cal_scores = np.load(existing)
            test_score_path = test_score_dir / f"{explainer}__{method}.npy"
            if test_score_path.exists():
                held_out_scores = np.load(test_score_path)
            else:
                started = time.time()
                conformal = ConformalImageExplainer(
                    method,
                    alpha=1.0 - args.confidence,
                    rho=100,
                    baseline=0.0,
                    batch_size=args.batch_size,
                    quantile_mode="paper",
                    summed_order="descending",
                    summed_accumulation="signed",
                )
                fitted = conformal.fit(
                    test_images,
                    test_attr,
                    predict,
                    segmentations=test_segments if method in {"superpixel", "scaled"} else None,
                    original_predictions=test_predictions,
                )
                held_out_scores = fitted.per_image_scores
                np.save(test_score_path, held_out_scores)
                print(json.dumps({"stage": "test_scores", "explainer": explainer, "method": method, "seconds": time.time() - started}), flush=True)
            scores = np.empty(total, dtype=np.float64)
            scores[cal_indices], scores[test_indices] = cal_scores, held_out_scores
            full_scores[(explainer, method)] = scores

    candidates = [("current", protocol.seed, cal_indices, test_indices)]
    seen = {tuple(sorted(test_indices.tolist()))}
    for algorithm in args.algorithms:
        for seed in args.seeds:
            candidate_cal, candidate_test = candidate_split(algorithm, seed, targets, len(test_indices))
            signature = tuple(sorted(candidate_test.tolist()))
            if signature in seen:
                continue
            seen.add(signature)
            candidates.append((algorithm, seed, candidate_cal, candidate_test))

    rows = []
    for candidate_number, (algorithm, seed, candidate_cal, candidate_test) in enumerate(candidates, start=1):
        started = time.time()
        images = take_combined(cal_images, test_images, candidate_test, cal_lookup, test_lookup)
        segments = take_combined(cal_segments, test_segments, candidate_test, cal_lookup, test_lookup)
        predictions = take_combined(cal_predictions, test_predictions, candidate_test, cal_lookup, test_lookup)
        for explainer in args.explainers:
            cal_attr = np.load(cal_root / f"{explainer}.npy", mmap_mode="r")
            test_attr = np.load(test_root / f"{explainer}.npy", mmap_mode="r")
            attributions = take_combined(cal_attr, test_attr, candidate_test, cal_lookup, test_lookup)
            for method in args.methods:
                conformal = ConformalImageExplainer(
                    method,
                    alpha=1.0 - args.confidence,
                    rho=100,
                    baseline=0.0,
                    batch_size=args.batch_size,
                    quantile_mode="paper",
                    summed_order="descending",
                    summed_accumulation="signed",
                )
                fitted = conformal.set_calibration_scores(full_scores[(explainer, method)][candidate_cal])
                evaluation = conformal.evaluate(
                    images,
                    attributions,
                    predict,
                    segmentations=segments if method in {"superpixel", "scaled"} else None,
                    original_predictions=predictions,
                )
                paper_fidelity, paper_size, paper_std = PAPER_95[(explainer, method)]
                row = {
                    "algorithm": algorithm,
                    "seed": seed,
                    "explainer": explainer,
                    "method": method,
                    "threshold": fitted.threshold,
                    "fidelity": evaluation.fidelity,
                    "mean_region_size": evaluation.mean_region_size,
                    "region_size_std": evaluation.region_size_std,
                    "paper_fidelity": paper_fidelity,
                    "paper_mean_region_size": paper_size,
                    "paper_region_size_std": paper_std,
                    "fidelity_abs_error": abs(evaluation.fidelity - paper_fidelity),
                    "size_abs_error": abs(evaluation.mean_region_size - paper_size),
                    "std_abs_error": abs(evaluation.region_size_std - paper_std),
                }
                rows.append(row)
        write_rows(rows, args.output_dir)
        ranking = summarize(rows, args.output_dir)
        print(json.dumps({"stage": "candidate", "candidate": candidate_number, "total": len(candidates), "algorithm": algorithm, "seed": seed, "seconds": time.time() - started, "best_so_far": ranking[0]}), flush=True)


if __name__ == "__main__":
    main()
