"""Compute channel mean/std on the recorded Imagenette training subset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import Imagenette

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conformal_explainer.experiment.imagenette import ImagenetteProtocol


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--split-file", type=Path, default=ROOT / "outputs" / "imagenette_split.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "imagenette_stats.json")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--resize-mode", choices=["crop", "stretch"], default="crop")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    protocol = ImagenetteProtocol.load(args.split_file)
    spatial = (
        [transforms.Resize(256), transforms.CenterCrop(args.image_size)]
        if args.resize_mode == "crop"
        else [transforms.Resize((args.image_size, args.image_size))]
    )
    transform = transforms.Compose([*spatial, transforms.ToTensor()])
    full = Imagenette(args.data_root, split="train", size="320px", transform=transform)
    dataset = Subset(full, protocol.train_indices)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    channel_sum = torch.zeros(3, dtype=torch.float64)
    channel_squared_sum = torch.zeros(3, dtype=torch.float64)
    pixel_count = 0
    for images, _ in loader:
        values = images.to(dtype=torch.float64)
        channel_sum += values.sum(dim=(0, 2, 3))
        channel_squared_sum += values.square().sum(dim=(0, 2, 3))
        pixel_count += images.shape[0] * images.shape[2] * images.shape[3]
    mean = channel_sum / pixel_count
    variance = channel_squared_sum / pixel_count - mean.square()
    result = {
        "mean": mean.tolist(),
        "std": variance.clamp_min(0).sqrt().tolist(),
        "images": len(dataset),
        "pixels_per_channel": pixel_count,
        "resize_mode": args.resize_mode,
        "resize": 256 if args.resize_mode == "crop" else [args.image_size, args.image_size],
        "crop": args.image_size if args.resize_mode == "crop" else None,
        "split_seed": protocol.seed,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
