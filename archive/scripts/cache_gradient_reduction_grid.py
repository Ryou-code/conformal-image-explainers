"""Cache 2-D Saliency/InputXGradient variants from the existing image cache.

This isolates two details omitted by the paper: whether gradients target the
predicted logit or its softmax probability, and how RGB channels are reduced.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from numpy.lib.format import open_memmap
from torch import nn
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]


def load_model(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(checkpoint["class_names"]))
    model.load_state_dict(checkpoint["model"])
    return model.to(device, memory_format=torch.channels_last).eval()


def open_or_create(path: Path, shape):
    if path.exists():
        output = np.load(path, mmap_mode="r+")
        if output.shape != shape or output.dtype != np.float32:
            raise ValueError(f"cache mismatch for {path}")
        return output
    return open_memmap(path, mode="w+", dtype=np.float32, shape=shape)


def reductions(gradient: torch.Tensor, inputs: torch.Tensor, prefix: str):
    magnitude = gradient.abs()
    product = inputs * gradient
    return {
        f"saliency_{prefix}_abssum": magnitude.sum(dim=1),
        f"saliency_{prefix}_maxabs": magnitude.amax(dim=1),
        f"saliency_{prefix}_l2": torch.linalg.vector_norm(gradient, dim=1),
        f"ixg_{prefix}_signedsum": product.sum(dim=1),
        f"ixg_{prefix}_abssum": product.abs().sum(dim=1),
        f"ixg_{prefix}_maxabs": product.abs().amax(dim=1),
        f"ixg_{prefix}_l2": torch.linalg.vector_norm(product, dim=1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache-dir", type=Path, default=ROOT / "outputs/imagenette_cache_stretch"
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=ROOT / "outputs/imagenette_resnet50_stretch/best.pt"
    )
    parser.add_argument("--splits", nargs="+", default=["calibration", "test"])
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    model = load_model(args.checkpoint, device)

    names = [
        "saliency_logit_maxabs",
        "saliency_logit_l2",
        "ixg_logit_abssum",
        "ixg_logit_maxabs",
        "ixg_logit_l2",
        "saliency_prob_abssum",
        "saliency_prob_maxabs",
        "saliency_prob_l2",
        "ixg_prob_signedsum",
        "ixg_prob_abssum",
        "ixg_prob_maxabs",
        "ixg_prob_l2",
    ]
    for split in args.splits:
        root = args.cache_dir / split
        images = np.load(root / "images.npy", mmap_mode="r")
        predictions = np.load(root / "predictions.npy", mmap_mode="r")
        n, _, height, width = images.shape
        outputs = {
            name: open_or_create(root / f"{name}.npy", (n, height, width)) for name in names
        }
        progress_path = root / "gradient_reduction_grid_progress.json"
        progress = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {}
        completed = int(progress.get("completed", 0))
        started = time.time()

        for start in range(completed, n, args.batch_size):
            stop = min(start + args.batch_size, n)
            x = torch.from_numpy(np.array(images[start:stop], copy=True)).to(
                device, non_blocking=True, memory_format=torch.channels_last
            ).requires_grad_(True)
            target = torch.from_numpy(np.array(predictions[start:stop], copy=True)).long().to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x)
                selected_logits = logits.gather(1, target[:, None]).sum()
                selected_probabilities = logits.softmax(dim=1).gather(1, target[:, None]).sum()
            logit_gradient = torch.autograd.grad(selected_logits, x, retain_graph=True)[0]
            probability_gradient = torch.autograd.grad(selected_probabilities, x)[0]
            variants = reductions(logit_gradient, x, "logit")
            variants.update(reductions(probability_gradient, x, "prob"))

            # Existing caches already contain these two variants.
            variants.pop("saliency_logit_abssum")
            variants.pop("ixg_logit_signedsum")
            for name, values in variants.items():
                outputs[name][start:stop] = values.detach().float().cpu().numpy()
            for output in outputs.values():
                output.flush()
            progress = {
                "completed": stop,
                "size": n,
                "seconds": time.time() - started,
                "variants": names,
            }
            progress_path.write_text(json.dumps(progress, indent=2), encoding="utf-8")
            print(json.dumps({"split": split, **progress}), flush=True)

        metadata = {
            "checkpoint": str(args.checkpoint),
            "target_class": "model_argmax",
            "targets": ["logit", "softmax_probability"],
            "channel_reductions": ["signedsum", "abssum", "maxabs", "l2"],
            "variants": names,
        }
        (root / "gradient_reduction_grid_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
