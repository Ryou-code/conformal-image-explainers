"""Cache maps from an original TensorFlow-style FastSHAP checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from numpy.lib.format import open_memmap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conformal_explainer.fastshap_original import TruncatedResNet50Explainer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "outputs" / "imagenette_cache_stretch_recomputed")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", choices=["calibration", "test"], default=["calibration", "test"])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output-name", default="fastshap_original_stretch")
    parser.add_argument(
        "--upsample-mode",
        choices=["nearest", "bilinear"],
        default="nearest",
        help="Spatial interpolation used to expand the FastSHAP player grid.",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    device = torch.device("cuda")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = state["config"]
    model = TruncatedResNet50Explainer(len(state["class_names"]), imagenet_init=False)
    model.load_state_dict(state["explainer"])
    model.to(device, memory_format=torch.channels_last).eval()
    grid_size = int(config["grid_size"])
    image_size = int(config["image_size"])
    player_size = int(config["player_size"])

    for split in args.splits:
        root = args.cache_dir / split
        images = np.load(root / "images.npy", mmap_mode="r")
        predictions = np.load(root / "predictions.npy", mmap_mode="r")
        output_path = root / f"{args.output_name}.npy"
        output = (np.load(output_path, mmap_mode="r+") if output_path.exists() else
                  open_memmap(output_path, mode="w+", dtype=np.float32,
                              shape=(len(images), image_size, image_size)))
        progress_path = root / f"{args.output_name}_progress.json"
        completed = 0
        if progress_path.exists():
            completed = int(json.loads(progress_path.read_text(encoding="utf-8")).get("completed", 0))
        for start in range(completed, len(images), args.batch_size):
            stop = min(start + args.batch_size, len(images))
            x = torch.from_numpy(np.array(images[start:stop], copy=True)).to(
                device, non_blocking=True, memory_format=torch.channels_last
            )
            target = torch.from_numpy(np.array(predictions[start:stop], copy=True)).long().to(device)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                raw = model(x)
                chosen = raw[torch.arange(len(x), device=device), target]
                interpolate_kwargs = (
                    {"align_corners": False} if args.upsample_mode == "bilinear" else {}
                )
                maps = F.interpolate(
                    chosen[:, None],
                    size=(image_size, image_size),
                    mode=args.upsample_mode,
                    **interpolate_kwargs,
                )[:, 0]
                maps = maps / player_size
            output[start:stop] = maps.float().cpu().numpy()
            output.flush()
            progress_path.write_text(json.dumps({"completed": stop, "size": len(images)}), encoding="utf-8")
            print(json.dumps({"split": split, "completed": stop, "size": len(images)}), flush=True)
        metadata = {"method": "FastSHAP", "checkpoint": str(args.checkpoint),
                    "architecture": config["architecture"], "link": config["link"],
                    "normalization": config["normalization"],
                    "players": f"{grid_size}x{grid_size} fixed grid",
                    "upsample_mode": args.upsample_mode}
        (root / f"{args.output_name}_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
