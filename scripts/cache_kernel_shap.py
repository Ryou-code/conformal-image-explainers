"""Generate resumable superpixel KernelSHAP maps with Captum."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import captum
from captum.attr import KernelShap
from numpy.lib.format import open_memmap
from torch import nn
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load_model(checkpoint_path: Path, device):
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
    parser.add_argument("--n-samples", type=int, default=25)
    parser.add_argument("--perturbations-per-eval", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output-name", default="kernel_shap_elements_n25_stretch")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int, default=0, help="Exclusive end; 0 means split end")
    parser.add_argument("--shard-id", default="")
    parser.add_argument(
        "--feature-mode",
        choices=["slic", "pixels", "elements", "grid"],
        default="elements",
        help="KernelSHAP players: SLIC regions, RGB pixels, scalar elements, or a fixed grid.",
    )
    parser.add_argument("--grid-size", type=int, default=14)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    model = load_model(args.checkpoint, device)

    def forward(inputs):
        inputs = inputs.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return model(inputs).float()

    explainer = KernelShap(forward)
    for split_name in args.splits:
        split_dir = args.cache_dir / split_name
        images = np.load(split_dir / "images.npy", mmap_mode="r")
        segments = np.load(split_dir / "segmentations.npy", mmap_mode="r")
        predictions = np.load(split_dir / "predictions.npy", mmap_mode="r")
        n = min(len(images), args.limit) if args.limit else len(images)
        start_index = max(0, args.start_index)
        end_index = min(n, args.end_index) if args.end_index else n
        if start_index >= end_index:
            raise ValueError(f"empty shard range [{start_index}, {end_index})")
        output_path = split_dir / f"{args.output_name}.npy"
        if output_path.exists():
            output = np.load(output_path, mmap_mode="r+")
            if output.shape != (n, images.shape[2], images.shape[3]):
                raise ValueError(f"existing KernelSHAP cache has wrong shape: {output.shape}")
        else:
            output = open_memmap(
                output_path,
                mode="w+",
                dtype=np.float32,
                shape=(n, images.shape[2], images.shape[3]),
            )
        progress_suffix = f"_{args.shard_id}" if args.shard_id else ""
        progress_path = split_dir / f"{args.output_name}_progress{progress_suffix}.json"
        progress = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {}
        completed = max(start_index, int(progress.get("completed", start_index)))
        started = time.time()
        for index in range(completed, end_index):
            # Per-image seeding makes disjoint shards exactly reproducible.
            torch.manual_seed(args.seed + index)
            image = torch.as_tensor(
                np.asarray(images[index : index + 1]).copy(), dtype=torch.float32, device=device
            )
            segmentation = np.asarray(segments[index], dtype=np.int64)
            feature_mask = None
            if args.feature_mode == "slic":
                _, contiguous = np.unique(segmentation, return_inverse=True)
                mask = contiguous.reshape(segmentation.shape)
                feature_mask = torch.as_tensor(
                    mask.reshape(1, 1, *mask.shape), dtype=torch.long, device=device
                )
            elif args.feature_mode == "pixels":
                mask = np.arange(segmentation.size, dtype=np.int64).reshape(segmentation.shape)
                feature_mask = torch.as_tensor(
                    mask.reshape(1, 1, *mask.shape), dtype=torch.long, device=device
                )
            elif args.feature_mode == "grid":
                height, width = segmentation.shape
                rows = np.minimum(np.arange(height) * args.grid_size // height, args.grid_size - 1)
                cols = np.minimum(np.arange(width) * args.grid_size // width, args.grid_size - 1)
                mask = rows[:, None] * args.grid_size + cols[None, :]
                feature_mask = torch.as_tensor(
                    mask.reshape(1, 1, height, width), dtype=torch.long, device=device
                )
            attribution = explainer.attribute(
                image,
                baselines=0.0,
                target=int(predictions[index]),
                feature_mask=feature_mask,
                n_samples=args.n_samples,
                perturbations_per_eval=args.perturbations_per_eval,
                show_progress=False,
            )
            output[index] = attribution.sum(dim=1)[0].detach().cpu().numpy()
            if (index + 1 - start_index) % 5 == 0 or index + 1 == end_index:
                output.flush()
                progress = {
                    "completed": index + 1,
                    "size": end_index - start_index,
                    "start_index": start_index,
                    "end_index": end_index,
                    "n_samples": args.n_samples,
                    "perturbations_per_eval": args.perturbations_per_eval,
                    "seconds_this_run": time.time() - started,
                }
                progress_path.write_text(json.dumps(progress, indent=2), encoding="utf-8")
                print(json.dumps({"split": split_name, **progress}), flush=True)
        metadata = {
            "method": "captum.KernelShap",
            "feature_mode": args.feature_mode,
            "grid_size": args.grid_size if args.feature_mode == "grid" else None,
            "n_samples": args.n_samples,
            "perturbations_per_eval": args.perturbations_per_eval,
            "baseline": 0.0,
            "target": "cached model argmax",
            "channel_reduction": "sum",
            "seed": args.seed,
            "captum_version": captum.__version__,
            "solver": "Captum default sklearn LinearRegression",
            "seed_schedule": "seed + absolute split index",
        }
        (split_dir / f"{args.output_name}_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
