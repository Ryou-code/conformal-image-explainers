"""Cache gradient attributions for another model while reusing image/SLIC files."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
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
    return model.to(device, memory_format=torch.channels_last).eval(), checkpoint


def link_static_files(source: Path, target: Path):
    target.mkdir(parents=True, exist_ok=True)
    for name in ["images.npy", "labels.npy", "segmentations.npy", "segmentations_normalized.npy"]:
        destination = target / name
        if not destination.exists():
            os.link(source / name, destination)


def open_or_create(path: Path, dtype, shape):
    if path.exists():
        array = np.load(path, mmap_mode="r+")
        if array.shape != shape or array.dtype != np.dtype(dtype):
            raise ValueError(f"cache mismatch for {path}")
        return array
    return open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["calibration", "test"])
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    model, checkpoint = load_model(args.checkpoint, device)

    for split in args.splits:
        source, target = args.source_cache / split, args.output_dir / split
        link_static_files(source, target)
        images = np.load(source / "images.npy", mmap_mode="r")
        labels = np.load(source / "labels.npy", mmap_mode="r")
        n, _, height, width = images.shape
        predictions = open_or_create(target / "predictions.npy", np.int16, (n,))
        saliency = open_or_create(target / "saliency.npy", np.float32, (n, height, width))
        input_x_gradient = open_or_create(
            target / "input_x_gradient.npy", np.float32, (n, height, width)
        )
        progress_path = target / "progress.json"
        progress = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {}
        completed = int(progress.get("completed", 0))
        correct = int(progress.get("correct", 0)) if completed else 0
        started = time.time()

        for start in range(completed, n, args.batch_size):
            stop = min(start + args.batch_size, n)
            x = torch.as_tensor(images[start:stop], dtype=torch.float32, device=device)
            x = x.contiguous(memory_format=torch.channels_last).requires_grad_(True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x)
            predicted = logits.argmax(dim=1)
            score = logits.gather(1, predicted[:, None]).sum()
            gradient = torch.autograd.grad(score, x)[0]
            predictions[start:stop] = predicted.detach().cpu().numpy().astype(np.int16)
            saliency[start:stop] = gradient.abs().sum(dim=1).detach().cpu().numpy()
            input_x_gradient[start:stop] = (x * gradient).sum(dim=1).detach().cpu().numpy()
            correct += int((predicted.cpu().numpy() == labels[start:stop]).sum())
            for array in (predictions, saliency, input_x_gradient):
                array.flush()
            progress = {
                "completed": stop,
                "correct": correct,
                "accuracy_so_far": correct / stop,
                "seconds": time.time() - started,
            }
            progress_path.write_text(json.dumps(progress, indent=2), encoding="utf-8")
            print(json.dumps({"split": split, **progress}), flush=True)

        metadata = {
            "split": split,
            "size": n,
            "accuracy": correct / n,
            "checkpoint": str(args.checkpoint),
            "source_cache": str(args.source_cache),
            "methods": ["saliency", "input_x_gradient"],
            "resize_mode": checkpoint["config"].get("resize_mode", "crop"),
            "channel_reduction": "sum",
            "target": "model_argmax",
        }
        (target / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
