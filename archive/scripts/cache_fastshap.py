"""Cache trained FastSHAP maps for the paper calibration/test splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from numpy.lib.format import open_memmap
from torch import nn
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "fastshap" / "notebooks"))
from unet import UNet


def load_surrogate(path: Path, num_classes: int, device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = models.resnet50(weights=None)
    model.conv1 = nn.Conv2d(4, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(state["surrogate"])
    return model.to(device, memory_format=torch.channels_last).eval()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "outputs" / "imagenette_cache")
    parser.add_argument(
        "--checkpoint", type=Path, default=ROOT / "outputs" / "imagenette_fastshap" / "best.pt"
    )
    parser.add_argument("--splits", nargs="+", choices=["calibration", "test"], default=["calibration", "test"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output-name", default="fastshap")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    device = torch.device("cuda")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = state["config"]
    explainer = UNet(
        n_classes=len(state["class_names"]),
        num_down=5,
        num_up=1,
        base_channels=config["base_channels"],
        num_convs=2,
        batchnorm=True,
    ).to(device, memory_format=torch.channels_last)
    explainer.load_state_dict(state["explainer"])
    explainer.eval()
    null = state["null"].to(device)
    grid_size = int(config["grid_size"])
    num_players = int(config["num_players"])
    classifier_state = torch.load(Path(config["classifier"]), map_location="cpu", weights_only=False)
    classifier = models.resnet50(weights=None)
    classifier.fc = nn.Linear(classifier.fc.in_features, len(state["class_names"]))
    classifier.load_state_dict(classifier_state["model"])
    classifier.to(device, memory_format=torch.channels_last).eval()
    surrogate = None
    if config.get("surrogate_checkpoint"):
        surrogate = load_surrogate(
            Path(config["surrogate_checkpoint"]), len(state["class_names"]), device
        )

    for split_name in args.splits:
        split_dir = args.cache_dir / split_name
        images = np.load(split_dir / "images.npy", mmap_mode="r")
        predictions = np.load(split_dir / "predictions.npy", mmap_mode="r")
        output_path = split_dir / f"{args.output_name}.npy"
        if output_path.exists():
            output = np.load(output_path, mmap_mode="r+")
        else:
            output = open_memmap(
                output_path,
                mode="w+",
                dtype=np.float32,
                shape=(len(images), images.shape[2], images.shape[3]),
            )
        progress_path = split_dir / f"{args.output_name}_progress.json"
        progress = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {}
        completed = int(progress.get("completed", 0))
        for start in range(completed, len(images), args.batch_size):
            stop = min(start + args.batch_size, len(images))
            x = torch.as_tensor(
                np.asarray(images[start:stop]), dtype=torch.float32, device=device
            ).contiguous(memory_format=torch.channels_last)
            targets = torch.as_tensor(
                np.asarray(predictions[start:stop]), dtype=torch.long, device=device
            )
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                raw = explainer(x)
                values = raw.reshape(len(x), -1, num_players).permute(0, 2, 1)
                if surrogate is None:
                    grand = classifier(x).log_softmax(dim=1)
                else:
                    full_mask = torch.ones(
                        (len(x), 1, x.shape[2], x.shape[3]),
                        dtype=x.dtype,
                        device=device,
                    )
                    grand = surrogate(torch.cat((x, full_mask), dim=1)).log_softmax(dim=1)
                gap = (grand - null) - values.sum(dim=1)
                values = values + gap[:, None, :] / num_players
                target_values = values[torch.arange(len(x), device=device), :, targets]
                maps = target_values.reshape(len(x), 1, grid_size, grid_size)
                maps = torch.nn.functional.interpolate(
                    maps, size=images.shape[2:], mode="nearest"
                )[:, 0]
            output[start:stop] = maps.float().cpu().numpy()
            output.flush()
            progress = {"completed": stop, "size": len(images)}
            progress_path.write_text(json.dumps(progress, indent=2), encoding="utf-8")
            print(json.dumps({"split": split_name, **progress}), flush=True)
        metadata = {
            "method": "FastSHAP",
            "checkpoint": str(args.checkpoint),
            "players": f"{grid_size}x{grid_size} fixed grid",
            "upsampling": "nearest",
            "normalization": "additive efficiency normalization",
            "baseline": 0.0,
            "surrogate_checkpoint": config.get("surrogate_checkpoint"),
        }
        (split_dir / f"{args.output_name}_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
