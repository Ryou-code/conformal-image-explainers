"""Fine-tune ResNet-50 on the paper's Imagenette train/validation sizes."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conformal_explainer.experiment.imagenette import (
    ImagenetteProtocol,
    datasets_from_protocol,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def atomic_torch_save(obj, destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(obj, temporary)
    temporary.replace(destination)


def evaluate(model, loader, device) -> tuple[float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_correct = 0
    total = 0
    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
            targets = targets.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(images)
                loss = criterion(logits, targets)
            total_loss += float(loss) * len(images)
            total_correct += int((logits.argmax(1) == targets).sum())
            total += len(images)
    return total_loss / total, total_correct / total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--split-file", type=Path, default=ROOT / "outputs" / "imagenette_split.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "imagenette_resnet50_stretch_retrained")
    parser.add_argument("--stats-file", type=Path, default=ROOT / "outputs" / "imagenette_stats_stretch.json")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--resize-mode", choices=["crop", "stretch"], default="stretch")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--weights", choices=["imagenet", "random"], default="imagenet")
    parser.add_argument(
        "--imagenet-version",
        choices=["v1", "v2"],
        default="v2",
        help="Torchvision ImageNet initialization used when --weights=imagenet.",
    )
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--log-every", type=int, default=20)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for the overnight training run")
    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    protocol = ImagenetteProtocol.load(args.split_file)
    if not args.stats_file.exists():
        raise FileNotFoundError(
            f"training-set statistics not found: {args.stats_file}; "
            "restore outputs/imagenette_stats_stretch.json from the repository"
        )
    statistics = json.loads(args.stats_file.read_text(encoding="utf-8"))
    mean = statistics["mean"]
    std = statistics["std"]
    train_spatial = (
        [transforms.RandomResizedCrop(args.image_size, scale=(0.6, 1.0))]
        if args.resize_mode == "crop"
        else [transforms.Resize((args.image_size, args.image_size))]
    )
    eval_spatial = (
        [transforms.Resize(256), transforms.CenterCrop(args.image_size)]
        if args.resize_mode == "crop"
        else [transforms.Resize((args.image_size, args.image_size))]
    )
    train_transform = transforms.Compose(
        [
            *train_spatial,
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    eval_transform = transforms.Compose(
        [*eval_spatial, transforms.ToTensor(), transforms.Normalize(mean, std)]
    )
    datasets = datasets_from_protocol(args.data_root, protocol, train_transform, eval_transform)
    loader_options = dict(
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        datasets["train"], shuffle=True, generator=generator, drop_last=True, **loader_options
    )
    val_loader = DataLoader(datasets["validation"], shuffle=False, **loader_options)

    if args.weights == "imagenet":
        weights = (
            models.ResNet50_Weights.IMAGENET1K_V1
            if args.imagenet_version == "v1"
            else models.ResNet50_Weights.IMAGENET1K_V2
        )
    else:
        weights = None
    model = models.resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(protocol.class_names))
    model = model.to(device, memory_format=torch.channels_last)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.lr, momentum=0.9, nesterov=True, weight_decay=args.weight_decay
    )

    def schedule(epoch: int) -> float:
        if epoch < args.warmup_epochs:
            return (epoch + 1) / max(args.warmup_epochs, 1)
        progress = (epoch - args.warmup_epochs) / max(args.epochs - args.warmup_epochs, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    start_epoch = 0
    best_accuracy = -1.0
    stale_epochs = 0
    last_path = args.output_dir / "last.pt"
    best_path = args.output_dir / "best.pt"
    if args.resume and last_path.exists():
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_accuracy = float(checkpoint["best_accuracy"])
        stale_epochs = int(checkpoint.get("stale_epochs", 0))

    run_config = vars(args).copy()
    run_config.update(
        {
            "data_root": str(args.data_root),
            "split_file": str(args.split_file),
            "output_dir": str(args.output_dir),
            "stats_file": str(args.stats_file),
            "normalization_mean": mean,
            "normalization_std": std,
            "device": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "split_seed": protocol.seed,
        }
    )
    (args.output_dir / "config.json").write_text(
        json.dumps(run_config, indent=2, default=str), encoding="utf-8"
    )
    history_path = args.output_dir / "history.jsonl"

    for epoch in range(start_epoch, args.epochs):
        started = time.time()
        model.train()
        running_loss = 0.0
        running_correct = 0
        seen = 0
        for batch_index, (images, targets) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(images)
                loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.detach()) * len(images)
            running_correct += int((logits.argmax(1) == targets).sum())
            seen += len(images)
            if batch_index % args.log_every == 0:
                print(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "batch": batch_index,
                            "batches": len(train_loader),
                            "train_loss_so_far": running_loss / seen,
                            "train_accuracy_so_far": running_correct / seen,
                        }
                    ),
                    flush=True,
                )
        scheduler.step()
        val_loss, val_accuracy = evaluate(model, val_loader, device)
        record = {
            "epoch": epoch,
            "train_loss": running_loss / seen,
            "train_accuracy": running_correct / seen,
            "validation_loss": val_loss,
            "validation_accuracy": val_accuracy,
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": time.time() - started,
        }
        with history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

        improved = val_accuracy > best_accuracy
        if improved:
            best_accuracy = val_accuracy
            stale_epochs = 0
        else:
            stale_epochs += 1
        checkpoint = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_accuracy": best_accuracy,
            "stale_epochs": stale_epochs,
            "config": run_config,
            "class_names": protocol.class_names,
        }
        atomic_torch_save(checkpoint, last_path)
        if improved:
            atomic_torch_save(checkpoint, best_path)
        if stale_epochs >= args.patience:
            print(json.dumps({"early_stop": True, "epoch": epoch}), flush=True)
            break


if __name__ == "__main__":
    main()
