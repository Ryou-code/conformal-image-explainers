"""Train a resumable FastSHAP explainer for the Imagenette classifier.

This uses the official authors' ShapleySampler and UNet architecture, adapted
to 224x224 images and a 14x14 grid of 16-pixel players.  The value function is
the paper's zero-baseline removal model, so no separate surrogate is required.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import models, transforms
from torchvision.datasets import Imagenette

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "fastshap"))
sys.path.insert(0, str(ROOT / "third_party" / "fastshap" / "notebooks"))

from conformal_explainer.experiment.imagenette import ImagenetteProtocol
from fastshap.utils import ShapleySampler
from unet import UNet


class InputOnly(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[index][0]


def load_classifier(path: Path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(checkpoint["class_names"]))
    model.load_state_dict(checkpoint["model"])
    model.to(device, memory_format=torch.channels_last).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, checkpoint


def masks_to_images(x, coalitions, grid_size: int, player_size: int, surrogate=None):
    masks = coalitions.reshape(-1, 1, grid_size, grid_size)
    masks = torch.nn.functional.interpolate(masks, scale_factor=player_size, mode="nearest")
    tiled = x[:, None].expand(-1, coalitions.shape[1], -1, -1, -1)
    tiled = tiled.reshape(-1, *x.shape[1:])
    masked = tiled * masks
    return torch.cat((masked, masks), dim=1) if surrogate is not None else masked


def load_surrogate(path: Path, device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = models.resnet50(weights=None)
    model.conv1 = nn.Conv2d(4, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, len(state["class_names"]))
    model.load_state_dict(state["surrogate"])
    model.to(device, memory_format=torch.channels_last).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def grand_values(classifier, surrogate, x):
    if surrogate is None:
        return classifier(x).log_softmax(dim=1)
    mask = torch.ones((len(x), 1, x.shape[2], x.shape[3]), dtype=x.dtype, device=x.device)
    return surrogate(torch.cat((x, mask), dim=1)).log_softmax(dim=1)


def explainer_values(explainer, x, grand, null, num_players):
    raw = explainer(x)
    values = raw.reshape(len(x), -1, num_players).permute(0, 2, 1)
    gap = (grand - null) - values.sum(dim=1)
    return values + gap[:, None, :] / num_players


@torch.no_grad()
def validate(
    classifier,
    explainer,
    loader,
    sampler,
    null,
    device,
    num_samples,
    grid_size,
    player_size,
    surrogate,
):
    classifier.eval()
    explainer.eval()
    total_loss = 0.0
    seen = 0
    for x in loader:
        x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
        b = len(x)
        coalitions = sampler.sample(b * num_samples, paired_sampling=True).to(device)
        coalitions = coalitions.reshape(b, num_samples, -1)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            grand = grand_values(classifier, surrogate, x)
            masked = masks_to_images(
                x, coalitions, grid_size, player_size, surrogate=surrogate
            )
            value_model = surrogate if surrogate is not None else classifier
            targets = value_model(masked).log_softmax(dim=1).reshape(b, num_samples, -1)
            values = explainer_values(explainer, x, grand, null, coalitions.shape[-1])
            approximation = null[:, None, :] + torch.matmul(coalitions, values)
            loss = torch.nn.functional.mse_loss(approximation.float(), targets.float())
        total_loss += float(loss) * b * coalitions.shape[-1]
        seen += b
    return total_loss / seen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--split-file", type=Path, default=ROOT / "outputs" / "imagenette_split.json")
    parser.add_argument(
        "--classifier", type=Path, default=ROOT / "outputs" / "imagenette_resnet50" / "best.pt"
    )
    parser.add_argument("--surrogate-checkpoint", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "imagenette_fastshap")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-samples", type=int, default=2)
    parser.add_argument("--validation-samples", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--player-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-val", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    device = torch.device("cuda")
    classifier, classifier_checkpoint = load_classifier(args.classifier, device)
    surrogate = (
        load_surrogate(args.surrogate_checkpoint, device)
        if args.surrogate_checkpoint is not None
        else None
    )
    config = classifier_checkpoint["config"]
    image_size = int(config["image_size"])
    if image_size % args.player_size:
        raise ValueError("image size must be divisible by player size")
    grid_size = image_size // args.player_size
    num_players = grid_size * grid_size
    protocol = ImagenetteProtocol.load(args.split_file)
    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(config["normalization_mean"], config["normalization_std"]),
        ]
    )
    base = Imagenette(args.data_root, split="train", size="320px", transform=transform)
    train_indices = protocol.train_indices[: args.limit_train or None]
    val_indices = protocol.validation_indices[: args.limit_val or None]
    train_set = InputOnly(Subset(base, train_indices))
    val_set = InputOnly(Subset(base, val_indices))
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )
    # Five downsamplings and one upsampling map 224 -> 7 -> 14.
    explainer = UNet(
        n_classes=len(protocol.class_names),
        num_down=5,
        num_up=1,
        base_channels=args.base_channels,
        num_convs=2,
        batchnorm=True,
    ).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(explainer.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=max(2, args.patience // 3), min_lr=args.min_lr
    )
    sampler = ShapleySampler(num_players)
    sampler.rng = np.random.default_rng(args.seed)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        example = train_set[0].unsqueeze(0).to(device)
        if surrogate is None:
            null = classifier(torch.zeros_like(example)).log_softmax(dim=1).float()
        else:
            zero_mask = torch.zeros(
                (1, 1, image_size, image_size), dtype=example.dtype, device=device
            )
            null = surrogate(
                torch.cat((torch.zeros_like(example), zero_mask), dim=1)
            ).log_softmax(dim=1).float()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    last_path = args.output_dir / "last.pt"
    best_path = args.output_dir / "best.pt"
    start_epoch = 0
    best_loss = float("inf")
    best_epoch = -1
    if args.resume and last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        explainer.load_state_dict(state["explainer"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = state["epoch"] + 1
        best_loss = state["best_loss"]
        best_epoch = state["best_epoch"]
        null = state["null"].to(device)

    run_config = vars(args).copy()
    run_config.update(
        {
            "data_root": str(args.data_root),
            "split_file": str(args.split_file),
            "classifier": str(args.classifier),
            "output_dir": str(args.output_dir),
            "image_size": image_size,
            "grid_size": grid_size,
            "num_players": num_players,
            "value_function": (
                "mask-aware surrogate log-probability"
                if surrogate is not None
                else "zero-baseline masked classifier log-probability"
            ),
            "surrogate_checkpoint": (
                str(args.surrogate_checkpoint) if args.surrogate_checkpoint is not None else None
            ),
            "architecture": "official FastSHAP UNet adapted to 224px",
        }
    )
    (args.output_dir / "config.json").write_text(
        json.dumps(run_config, indent=2, default=str), encoding="utf-8"
    )
    history_path = args.output_dir / "history.jsonl"
    for epoch in range(start_epoch, args.epochs):
        started = time.time()
        explainer.train()
        total_loss = 0.0
        seen = 0
        for batch_index, x in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
            b = len(x)
            coalitions = sampler.sample(b * args.num_samples, paired_sampling=True).to(device)
            coalitions = coalitions.reshape(b, args.num_samples, num_players)
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                grand = grand_values(classifier, surrogate, x)
                masked = masks_to_images(
                    x, coalitions, grid_size, args.player_size, surrogate=surrogate
                )
                value_model = surrogate if surrogate is not None else classifier
                targets = value_model(masked).log_softmax(dim=1).reshape(b, args.num_samples, -1)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                values = explainer_values(explainer, x, grand, null, num_players)
                approximation = null[:, None, :] + torch.matmul(coalitions, values)
                loss = torch.nn.functional.mse_loss(approximation.float(), targets.float()) * num_players
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * b
            seen += b
            if batch_index % 100 == 0:
                print(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "batch": batch_index,
                            "batches": len(train_loader),
                            "loss_so_far": total_loss / seen,
                        }
                    ),
                    flush=True,
                )
        val_sampler = ShapleySampler(num_players)
        val_sampler.rng = np.random.default_rng(args.seed + 10_000)
        torch.manual_seed(args.seed + 10_000)
        validation_loss = validate(
            classifier,
            explainer,
            val_loader,
            val_sampler,
            null,
            device,
            args.validation_samples,
            grid_size,
            args.player_size,
            surrogate,
        )
        scheduler.step(validation_loss)
        record = {
            "epoch": epoch,
            "train_loss": total_loss / seen,
            "validation_loss": validation_loss,
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": time.time() - started,
        }
        with history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        improved = validation_loss < best_loss
        if improved:
            best_loss = validation_loss
            best_epoch = epoch
        state = {
            "epoch": epoch,
            "explainer": explainer.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_loss": best_loss,
            "best_epoch": best_epoch,
            "null": null.detach().cpu(),
            "config": run_config,
            "class_names": protocol.class_names,
        }
        temporary = last_path.with_suffix(".tmp")
        torch.save(state, temporary)
        temporary.replace(last_path)
        if improved:
            temporary_best = best_path.with_suffix(".tmp")
            torch.save(state, temporary_best)
            temporary_best.replace(best_path)
        if epoch - best_epoch >= args.patience:
            print(json.dumps({"early_stop": True, "epoch": epoch}), flush=True)
            break


if __name__ == "__main__":
    main()
