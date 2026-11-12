"""Train the mask-aware image surrogate used by official FastSHAP examples."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import models, transforms
from torchvision.datasets import Imagenette

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "fastshap"))

from conformal_explainer.experiment.imagenette import ImagenetteProtocol
from fastshap.utils import UniformSampler


def load_classifier(path: Path, device: torch.device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(checkpoint["class_names"]))
    model.load_state_dict(checkpoint["model"])
    model.to(device, memory_format=torch.channels_last).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, checkpoint


def make_surrogate(
    classifier: nn.Module,
    num_classes: int,
    style: str,
    imagenet_version: str = "v2",
) -> nn.Module:
    """Build either the newer mask-channel or original FastSHAP surrogate."""

    if style == "original":
        weights = (
            models.ResNet50_Weights.IMAGENET1K_V1
            if imagenet_version == "v1"
            else models.ResNet50_Weights.IMAGENET1K_V2
        )
        surrogate = models.resnet50(weights=weights)
        surrogate.fc = nn.Linear(surrogate.fc.in_features, num_classes)
        return surrogate

    surrogate = models.resnet50(weights=None)
    surrogate.fc = nn.Linear(surrogate.fc.in_features, num_classes)
    state = classifier.state_dict()
    adapted = {key: value.detach().cpu().clone() for key, value in state.items()}
    original_conv = adapted.pop("conv1.weight")
    surrogate.conv1 = nn.Conv2d(4, 64, kernel_size=7, stride=2, padding=3, bias=False)
    surrogate.load_state_dict(adapted, strict=False)
    with torch.no_grad():
        surrogate.conv1.weight[:, :3].copy_(original_conv)
        surrogate.conv1.weight[:, 3:].zero_()
    return surrogate


def expand_masks(coalitions: torch.Tensor, grid_size: int, player_size: int) -> torch.Tensor:
    masks = coalitions.reshape(-1, 1, grid_size, grid_size)
    return F.interpolate(masks, scale_factor=player_size, mode="nearest")


def masked_surrogate(
    surrogate: nn.Module, images: torch.Tensor, masks: torch.Tensor, style: str
):
    masked = images * masks
    return surrogate(torch.cat((masked, masks), dim=1) if style == "mask_channel" else masked)


@torch.no_grad()
def validate(classifier, surrogate, loader, masks, device, grid_size, player_size, style):
    surrogate.eval()
    total = 0.0
    seen = 0
    offset = 0
    for images, _labels in loader:
        images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        batch_masks = expand_masks(
            masks[offset : offset + len(images)].to(device), grid_size, player_size
        )
        offset += len(images)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            targets = classifier(images).softmax(dim=1)
            logits = masked_surrogate(surrogate, images, batch_masks, style)
            loss = F.kl_div(
                logits.float().log_softmax(dim=1), targets.float(), reduction="batchmean"
            )
        total += float(loss) * len(images)
        seen += len(images)
    return total / seen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--split-file", type=Path, default=ROOT / "outputs" / "imagenette_split.json")
    parser.add_argument(
        "--classifier", type=Path, default=ROOT / "outputs" / "imagenette_resnet50_stretch" / "best.pt"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs" / "fastshap_surrogate_stretch_retrained"
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--player-size", type=int, default=16)
    parser.add_argument(
        "--imagenet-version",
        choices=["v1", "v2"],
        default="v2",
        help="Initialization used by the original three-channel surrogate.",
    )
    parser.add_argument(
        "--surrogate-style",
        choices=["mask_channel", "original"],
        default="mask_channel",
        help="Original FastSHAP uses a three-channel zero-masking ResNet50.",
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--lr-patience", type=int, default=5)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-val", type=int, default=0)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    classifier, checkpoint = load_classifier(args.classifier, device)
    config = checkpoint["config"]
    image_size = int(config["image_size"])
    if image_size % args.player_size:
        raise ValueError("image size must be divisible by player size")
    grid_size = image_size // args.player_size
    num_players = grid_size * grid_size
    protocol = ImagenetteProtocol.load(args.split_file)
    train_spatial = (
        [transforms.Resize((image_size, image_size))]
        if config.get("resize_mode") == "stretch"
        else [transforms.RandomResizedCrop(image_size, scale=(0.6, 1.0))]
    )
    eval_spatial = (
        [transforms.Resize((image_size, image_size))]
        if config.get("resize_mode") == "stretch"
        else [transforms.Resize(256), transforms.CenterCrop(image_size)]
    )
    train_transform = transforms.Compose(
        [
            *train_spatial,
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(config["normalization_mean"], config["normalization_std"]),
        ]
    )
    eval_transform = transforms.Compose(
        [
            *eval_spatial,
            transforms.ToTensor(),
            transforms.Normalize(config["normalization_mean"], config["normalization_std"]),
        ]
    )
    train_base = Imagenette(args.data_root, split="train", size="320px", transform=train_transform)
    val_base = Imagenette(args.data_root, split="train", size="320px", transform=eval_transform)
    train_indices = protocol.train_indices[: args.limit_train or None]
    val_indices = protocol.validation_indices[: args.limit_val or None]
    train_set = Subset(train_base, train_indices)
    val_set = Subset(val_base, val_indices)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, generator=generator,
        drop_last=True, num_workers=args.workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True,
    )
    surrogate = make_surrogate(
        classifier,
        len(protocol.class_names),
        args.surrogate_style,
        args.imagenet_version,
    ).to(
        device, memory_format=torch.channels_last
    )
    optimizer = torch.optim.Adam(surrogate.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=args.lr_factor, patience=args.lr_patience, min_lr=args.min_lr
    )
    sampler = UniformSampler(num_players)
    torch.manual_seed(args.seed + 10_000)
    validation_masks = sampler.sample(len(val_set))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    last_path = args.output_dir / "last.pt"
    best_path = args.output_dir / "best.pt"
    start_epoch = 0
    best_loss = float("inf")
    best_epoch = -1
    if args.resume and last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        surrogate.load_state_dict(state["surrogate"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"]) + 1
        best_loss = float(state["best_loss"])
        best_epoch = int(state["best_epoch"])

    run_config = vars(args).copy()
    run_config.update(
        {
            "classifier": str(args.classifier),
            "output_dir": str(args.output_dir),
            "image_size": image_size,
            "grid_size": grid_size,
            "num_players": num_players,
            "architecture": (
                "ImageNet ResNet50 with three-channel zero masking"
                if args.surrogate_style == "original"
                else "mask-channel ResNet50 initialized from classifier"
            ),
            "target": "original classifier probabilities",
        }
    )
    (args.output_dir / "config.json").write_text(
        json.dumps(run_config, indent=2, default=str), encoding="utf-8"
    )
    history_path = args.output_dir / "history.jsonl"
    torch.manual_seed(args.seed)
    for epoch in range(start_epoch, args.epochs):
        started = time.time()
        surrogate.train()
        total = 0.0
        seen = 0
        for batch_index, (images, _labels) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
            coalitions = sampler.sample(len(images)).to(device)
            masks = expand_masks(coalitions, grid_size, args.player_size)
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                targets = classifier(images).softmax(dim=1)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = masked_surrogate(surrogate, images, masks, args.surrogate_style)
                loss = F.kl_div(
                    logits.float().log_softmax(dim=1), targets.float(), reduction="batchmean"
                )
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(images)
            seen += len(images)
            if batch_index % 100 == 0:
                print(json.dumps({"epoch": epoch, "batch": batch_index, "loss": total / seen}), flush=True)
        val_loss = validate(
            classifier, surrogate, val_loader, validation_masks,
            device, grid_size, args.player_size, args.surrogate_style,
        )
        scheduler.step(val_loss)
        improved = val_loss < best_loss
        if improved:
            best_loss = val_loss
            best_epoch = epoch
        record = {
            "epoch": epoch,
            "train_loss": total / seen,
            "validation_loss": val_loss,
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": time.time() - started,
        }
        with history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        state = {
            "epoch": epoch,
            "surrogate": surrogate.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_loss": best_loss,
            "best_epoch": best_epoch,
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
