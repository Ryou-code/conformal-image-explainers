"""Compare FastSHAP checkpoints on the same fixed coalition validation set."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import Imagenette

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "fastshap"))
sys.path.insert(0, str(ROOT / "third_party" / "fastshap" / "notebooks"))
sys.path.insert(0, str(ROOT / "scripts"))

from conformal_explainer.experiment.imagenette import ImagenetteProtocol
from fastshap.utils import ShapleySampler
from train_fastshap_imagenette import InputOnly, load_classifier, validate
from unet import UNet


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--split-file", type=Path, default=ROOT / "outputs" / "imagenette_split.json"
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--limit-val", type=int, default=0)
    parser.add_argument("--seed", type=int, default=12025)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    device = torch.device("cuda")
    first = torch.load(args.checkpoints[0], map_location="cpu", weights_only=False)
    config = first["config"]
    classifier, classifier_state = load_classifier(Path(config["classifier"]), device)
    classifier_config = classifier_state["config"]
    image_size = int(classifier_config["image_size"])
    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(
                classifier_config["normalization_mean"], classifier_config["normalization_std"]
            ),
        ]
    )
    protocol = ImagenetteProtocol.load(args.split_file)
    base = Imagenette(args.data_root, split="train", size="320px", transform=transform)
    indices = protocol.validation_indices[: args.limit_val or None]
    loader = DataLoader(
        InputOnly(Subset(base, indices)),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    rows = []
    for checkpoint_path in args.checkpoints:
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        run = state["config"]
        explainer = UNet(
            n_classes=len(state["class_names"]),
            num_down=5,
            num_up=1,
            base_channels=int(run["base_channels"]),
            num_convs=2,
            batchnorm=True,
        ).to(device, memory_format=torch.channels_last)
        explainer.load_state_dict(state["explainer"])
        sampler = ShapleySampler(int(run["num_players"]))
        sampler.rng = np.random.default_rng(args.seed)
        loss = validate(
            classifier,
            explainer,
            loader,
            sampler,
            state["null"].to(device),
            device,
            args.num_samples,
            int(run["grid_size"]),
            int(run["player_size"]),
        )
        row = {
            "checkpoint": str(checkpoint_path),
            "best_epoch": state["best_epoch"],
            "training_validation_loss": state["best_loss"],
            "common_validation_loss": loss,
            "validation_size": len(indices),
            "num_samples": args.num_samples,
            "seed": args.seed,
        }
        rows.append(row)
        print(json.dumps(row), flush=True)

    output = ROOT / "outputs" / "imagenette_results" / "fastshap_checkpoint_comparison.json"
    output.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
