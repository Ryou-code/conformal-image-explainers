"""Cache configurable Captum GradientSHAP maps from frozen Imagenette inputs."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import captum
import numpy as np
import torch
from captum.attr import GradientShap
from numpy.lib.format import open_memmap
from torch import nn
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load_model(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(checkpoint["class_names"]))
    model.load_state_dict(checkpoint["model"])
    return model.to(device, memory_format=torch.channels_last).eval()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "outputs" / "imagenette_cache_stretch_recomputed")
    parser.add_argument(
        "--checkpoint", type=Path, default=ROOT / "outputs" / "imagenette_resnet50_stretch" / "best.pt"
    )
    parser.add_argument("--splits", nargs="+", choices=["calibration", "test"], default=["calibration", "test"])
    parser.add_argument("--output-name", default="gradient_shap_captum_default_stretch")
    parser.add_argument("--n-samples", type=int, default=5)
    parser.add_argument("--stdev", type=float, default=0.0)
    parser.add_argument(
        "--baseline-mode",
        choices=["zero", "black_white"],
        default="zero",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    model = load_model(args.checkpoint, device)
    explainer = GradientShap(model)
    classifier_config = json.loads(
        (args.checkpoint.parent / "config.json").read_text(encoding="utf-8")
    )
    mean = np.asarray(classifier_config["normalization_mean"], dtype=np.float32)[:, None, None]
    std = np.asarray(classifier_config["normalization_std"], dtype=np.float32)[:, None, None]

    for split_name in args.splits:
        split_dir = args.cache_dir / split_name
        images = np.load(split_dir / "images.npy", mmap_mode="r")
        predictions = np.load(split_dir / "predictions.npy", mmap_mode="r")
        n = min(len(images), args.limit) if args.limit else len(images)
        output_path = split_dir / f"{args.output_name}.npy"
        if output_path.exists():
            output = np.load(output_path, mmap_mode="r+")
            if output.shape != (n, images.shape[2], images.shape[3]):
                raise ValueError(f"existing cache has wrong shape: {output.shape}")
        else:
            output = open_memmap(
                output_path, mode="w+", dtype=np.float32,
                shape=(n, images.shape[2], images.shape[3]),
            )
        progress_path = split_dir / f"{args.output_name}_progress.json"
        progress = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {}
        completed = int(progress.get("completed", 0))
        started = time.time()
        for start in range(completed, n, args.batch_size):
            stop = min(start + args.batch_size, n)
            inputs = torch.as_tensor(
                np.asarray(images[start:stop]).copy(), dtype=torch.float32, device=device
            ).contiguous(memory_format=torch.channels_last)
            targets = torch.as_tensor(
                np.asarray(predictions[start:stop]).copy(), dtype=torch.long, device=device
            )
            if args.baseline_mode == "zero":
                baselines = torch.zeros(
                    (1, *inputs.shape[1:]), dtype=inputs.dtype, device=device
                )
            else:
                shape = tuple(inputs.shape[1:])
                black = np.broadcast_to((np.zeros_like(mean) - mean) / std, shape).copy()
                white = np.broadcast_to((np.ones_like(mean) - mean) / std, shape).copy()
                baselines = torch.from_numpy(np.stack([black, white])).to(device=device)
            attribution = explainer.attribute(
                inputs,
                baselines=baselines,
                n_samples=args.n_samples,
                stdevs=args.stdev,
                target=targets,
            )
            output[start:stop] = attribution.sum(dim=1).detach().cpu().numpy()
            output.flush()
            progress = {
                "completed": stop,
                "size": n,
                "n_samples": args.n_samples,
                "stdev": args.stdev,
                "baseline_mode": args.baseline_mode,
                "seconds_this_run": time.time() - started,
            }
            progress_path.write_text(json.dumps(progress, indent=2), encoding="utf-8")
            print(json.dumps({"split": split_name, **progress}), flush=True)
        metadata = {
            "method": "captum.GradientShap",
            "n_samples": args.n_samples,
            "stdev": args.stdev,
            "baseline": args.baseline_mode,
            "target": "cached model argmax",
            "channel_reduction": "sum",
            "seed": args.seed,
            "captum_version": captum.__version__,
        }
        (split_dir / f"{args.output_name}_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
