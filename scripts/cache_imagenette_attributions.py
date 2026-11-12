"""Cache normalized images, SLIC maps, predictions, and attribution maps.

The cache uses .npy memmaps and a progress file so a long GradientSHAP run can
be resumed without redoing completed batches.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from numpy.lib.format import open_memmap
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import models, transforms
from torchvision.datasets import Imagenette

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conformal_explainer.experiment.imagenette import ImagenetteProtocol
from conformal_explainer.segmentation import slic_segmentations
from conformal_explainer.torch_utils import gradient_shap


def load_model(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(checkpoint["class_names"]))
    model.load_state_dict(checkpoint["model"])
    model.to(device, memory_format=torch.channels_last).eval()
    return model, checkpoint


def open_or_create(path: Path, dtype, shape):
    if path.exists():
        array = np.load(path, mmap_mode="r+")
        if array.shape != shape or array.dtype != np.dtype(dtype):
            raise ValueError(f"cache mismatch for {path}: {array.shape}/{array.dtype}, expected {shape}/{dtype}")
        return array
    return open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def attribution_pair(model, inputs, targets):
    x = inputs.detach().clone().requires_grad_(True)
    scores = model(x).gather(1, targets[:, None]).sum()
    gradients = torch.autograd.grad(scores, x)[0]
    saliency = gradients.abs().sum(dim=1)
    input_x_gradient = (x * gradients).sum(dim=1)
    return saliency.detach(), input_x_gradient.detach()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--split-file", type=Path, default=ROOT / "outputs" / "imagenette_split.json")
    parser.add_argument(
        "--checkpoint", type=Path, default=ROOT / "outputs" / "imagenette_resnet50_stretch" / "best.pt"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "imagenette_cache_stretch_recomputed")
    parser.add_argument("--splits", nargs="+", choices=["calibration", "test"], default=["calibration", "test"])
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["saliency", "input_x_gradient", "gradient_shap"],
        default=["saliency", "input_x_gradient"],
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--gradient-shap-samples", type=int, default=16)
    parser.add_argument("--gradient-shap-noise", type=float, default=0.09)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--limit", type=int, default=0, help="Debug limit per split; 0 means full split")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    model, checkpoint = load_model(args.checkpoint, device)
    protocol = ImagenetteProtocol.load(args.split_file)
    config = checkpoint["config"]
    mean = np.asarray(config["normalization_mean"], dtype=np.float32)
    std = np.asarray(config["normalization_std"], dtype=np.float32)
    image_size = int(config["image_size"])
    spatial = (
        [transforms.Resize((image_size, image_size))]
        if config.get("resize_mode") == "stretch"
        else [transforms.Resize(256), transforms.CenterCrop(image_size)]
    )
    transform = transforms.Compose(
        [*spatial, transforms.ToTensor(), transforms.Normalize(mean.tolist(), std.tolist())]
    )
    official_val = Imagenette(args.data_root, split="val", size="320px", transform=transform)

    for split_name in args.splits:
        indices = getattr(protocol, f"{split_name}_indices")
        if args.limit:
            indices = indices[: args.limit]
        dataset = Subset(official_val, indices)
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=True,
            persistent_workers=args.workers > 0,
        )
        split_dir = args.output_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        n = len(dataset)
        images_cache = open_or_create(split_dir / "images.npy", np.float16, (n, 3, image_size, image_size))
        segments_cache = open_or_create(
            split_dir / "segmentations.npy", np.uint16, (n, image_size, image_size)
        )
        labels_cache = open_or_create(split_dir / "labels.npy", np.int16, (n,))
        predictions_cache = open_or_create(split_dir / "predictions.npy", np.int16, (n,))
        attribution_caches = {
            method: open_or_create(
                split_dir / f"{method}.npy", np.float32, (n, image_size, image_size)
            )
            for method in args.methods
        }
        progress_path = split_dir / "progress.json"
        progress = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {}
        completed = int(progress.get("completed", 0))
        started = time.time()
        offset = 0
        correct = int(progress.get("correct", 0)) if completed else 0
        seen = completed

        for batch_index, (images, labels) in enumerate(loader):
            batch_start = offset
            batch_stop = offset + len(images)
            offset = batch_stop
            if batch_stop <= completed:
                continue
            if batch_start < completed:
                trim = completed - batch_start
                images = images[trim:]
                labels = labels[trim:]
                batch_start = completed
            inputs = images.to(device, non_blocking=True, memory_format=torch.channels_last)
            labels_gpu = labels.to(device, non_blocking=True)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                predictions = model(inputs).argmax(dim=1)
            saliency_map = input_x_gradient_map = None
            if {"saliency", "input_x_gradient"} & set(args.methods):
                saliency_map, input_x_gradient_map = attribution_pair(model, inputs, predictions)
            gradient_shap_map = None
            if "gradient_shap" in args.methods:
                generator = torch.Generator(device=device).manual_seed(args.seed + batch_index)
                gradient_shap_map = gradient_shap(
                    model,
                    inputs,
                    predictions,
                    baseline=0.0,
                    n_samples=args.gradient_shap_samples,
                    noise_std=args.gradient_shap_noise,
                    generator=generator,
                )

            stop = batch_start + len(images)
            normalized = images.numpy()
            display = np.clip(
                normalized * std[None, :, None, None] + mean[None, :, None, None], 0.0, 1.0
            )
            images_cache[batch_start:stop] = normalized.astype(np.float16)
            segments_cache[batch_start:stop] = slic_segmentations(display).astype(np.uint16)
            labels_cache[batch_start:stop] = labels.numpy().astype(np.int16)
            predictions_cache[batch_start:stop] = predictions.cpu().numpy().astype(np.int16)
            if saliency_map is not None and "saliency" in attribution_caches:
                attribution_caches["saliency"][batch_start:stop] = saliency_map.cpu().numpy()
            if input_x_gradient_map is not None and "input_x_gradient" in attribution_caches:
                attribution_caches["input_x_gradient"][batch_start:stop] = input_x_gradient_map.cpu().numpy()
            if gradient_shap_map is not None:
                attribution_caches["gradient_shap"][batch_start:stop] = gradient_shap_map.cpu().numpy()
            correct += int((predictions == labels_gpu).sum())
            seen += len(images)
            for array in [images_cache, segments_cache, labels_cache, predictions_cache, *attribution_caches.values()]:
                array.flush()
            progress = {
                "completed": stop,
                "correct": correct,
                "accuracy_so_far": correct / seen,
                "seconds": time.time() - started,
                "methods": args.methods,
            }
            progress_path.write_text(json.dumps(progress, indent=2), encoding="utf-8")
            print(json.dumps({"split": split_name, **progress}), flush=True)

        metadata = {
            "split": split_name,
            "size": n,
            "accuracy": correct / n,
            "checkpoint": str(args.checkpoint),
            "methods": args.methods,
            "gradient_shap_samples": args.gradient_shap_samples,
            "gradient_shap_noise": args.gradient_shap_noise,
            "resize_mode": config.get("resize_mode", "crop"),
            "slic": {"n_segments": 50, "compactness": 10, "sigma": 1, "start_label": 1},
            "normalization_mean": mean.tolist(),
            "normalization_std": std.tolist(),
            "channel_reduction": "sum",
            "target": "model_argmax",
            "seed": args.seed,
        }
        (split_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
