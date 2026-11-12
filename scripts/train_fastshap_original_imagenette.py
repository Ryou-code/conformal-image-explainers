"""Train the original TensorFlow-style FastSHAP Imagenette explainer.

The architecture, logit link, lack of efficiency normalization, paired single
sample, and optimizer settings follow the official FastSHAP image notebook.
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.datasets import Imagenette

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "fastshap"))

from conformal_explainer.experiment.imagenette import ImagenetteProtocol
from conformal_explainer.fastshap_original import (
    TruncatedResNet50Explainer,
    logit_link,
    make_original_surrogate,
)
from fastshap.utils import ShapleySampler


class InputOnly(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[index][0]


def load_surrogate(path: Path, device: torch.device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["config"].get("surrogate_style") != "original":
        raise ValueError("checkpoint is not an original three-channel FastSHAP surrogate")
    model = make_original_surrogate(len(state["class_names"]))
    model.load_state_dict(state["surrogate"])
    model.to(device, memory_format=torch.channels_last).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, state


def masks_to_images(x, coalitions, grid_size: int, player_size: int):
    masks = coalitions.reshape(-1, 1, grid_size, grid_size)
    masks = F.interpolate(masks, scale_factor=player_size, mode="nearest")
    tiled = x[:, None].expand(-1, coalitions.shape[1], -1, -1, -1)
    return tiled.reshape(-1, *x.shape[1:]) * masks


def attribution_values(explainer, x, num_players):
    raw = explainer(x)
    return raw.reshape(len(x), -1, num_players).permute(0, 2, 1)


@torch.no_grad()
def validate(explainer, surrogate, loader, sampler, null, device, num_samples, grid_size, player_size):
    explainer.eval()
    total = 0.0
    seen = 0
    for x in loader:
        x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
        b = len(x)
        coalitions = sampler.sample(b * num_samples, paired_sampling=True).to(device)
        coalitions = coalitions.reshape(b, num_samples, -1)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            masked = masks_to_images(x, coalitions, grid_size, player_size)
            probabilities = surrogate(masked).softmax(dim=1)
            targets = (logit_link(probabilities) - null).reshape(b, num_samples, -1)
            values = attribution_values(explainer, x, coalitions.shape[-1])
            approximation = torch.matmul(coalitions, values)
            loss = F.mse_loss(approximation.float(), targets.float())
        total += float(loss) * b
        seen += b
    return total / seen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--split-file", type=Path, default=ROOT / "outputs" / "imagenette_split.json")
    parser.add_argument("--classifier", type=Path, default=ROOT / "outputs" / "imagenette_resnet50_stretch" / "best.pt")
    parser.add_argument("--surrogate-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "fastshap_stretch_retrained")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-samples", type=int, default=2, help="Total paired coalitions per image.")
    parser.add_argument("--validation-samples", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--lr-factor", type=float, default=0.9)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--player-size", type=int, default=16)
    parser.add_argument(
        "--imagenet-version",
        choices=["v1", "v2"],
        default="v2",
        help="Initialization for the truncated ResNet50 explainer.",
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-val", type=int, default=0)
    args = parser.parse_args()

    if args.num_samples % 2 or args.validation_samples % 2:
        raise ValueError("paired sample counts must be even")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")

    classifier_state = torch.load(args.classifier, map_location="cpu", weights_only=False)
    classifier_config = classifier_state["config"]
    surrogate, surrogate_state = load_surrogate(args.surrogate_checkpoint, device)
    image_size = int(classifier_config["image_size"])
    if image_size % args.player_size:
        raise ValueError("image size must be divisible by player size")
    grid_size = image_size // args.player_size
    num_players = grid_size * grid_size
    protocol = ImagenetteProtocol.load(args.split_file)
    spatial = (
        [transforms.Resize((image_size, image_size))]
        if classifier_config.get("resize_mode") == "stretch"
        else [transforms.Resize(256), transforms.CenterCrop(image_size)]
    )
    transform = transforms.Compose([
        *spatial,
        transforms.ToTensor(),
        transforms.Normalize(classifier_config["normalization_mean"], classifier_config["normalization_std"]),
    ])
    base = Imagenette(args.data_root, split="train", size="320px", transform=transform)
    train_set = InputOnly(Subset(base, protocol.train_indices[: args.limit_train or None]))
    val_set = InputOnly(Subset(base, protocol.validation_indices[: args.limit_val or None]))
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, generator=generator,
                              drop_last=True, num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=True)

    explainer = TruncatedResNet50Explainer(
        len(protocol.class_names),
        imagenet_init=True,
        imagenet_version=args.imagenet_version,
    ).to(
        device, memory_format=torch.channels_last
    )
    optimizer = torch.optim.Adam(explainer.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=args.lr_factor, patience=2, min_lr=args.min_lr
    )
    sampler = ShapleySampler(num_players)
    sampler.rng = np.random.default_rng(args.seed)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        example = train_set[0].unsqueeze(0).to(device)
        null = logit_link(surrogate(torch.zeros_like(example)).softmax(dim=1)).float()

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
        null = state["null"].to(device)
        start_epoch = int(state["epoch"]) + 1
        best_loss = float(state["best_loss"])
        best_epoch = int(state["best_epoch"])

    run_config = vars(args).copy()
    run_config.update({
        "data_root": str(args.data_root), "split_file": str(args.split_file),
        "classifier": str(args.classifier), "surrogate_checkpoint": str(args.surrogate_checkpoint),
        "output_dir": str(args.output_dir), "image_size": image_size, "grid_size": grid_size,
        "num_players": num_players, "architecture": "ResNet50 truncated at conv4_block3_2_conv",
        "link": "logit", "normalization": None, "eff_lambda": 0,
        "surrogate_best_loss": surrogate_state.get("best_loss"),
    })
    (args.output_dir / "config.json").write_text(json.dumps(run_config, indent=2, default=str), encoding="utf-8")
    history_path = args.output_dir / "history.jsonl"

    for epoch in range(start_epoch, args.epochs):
        started = time.time()
        explainer.train()
        total = 0.0
        seen = 0
        for batch_index, x in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
            b = len(x)
            coalitions = sampler.sample(b * args.num_samples, paired_sampling=True).to(device)
            coalitions = coalitions.reshape(b, args.num_samples, num_players)
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                masked = masks_to_images(x, coalitions, grid_size, args.player_size)
                probabilities = surrogate(masked).softmax(dim=1)
                targets = (logit_link(probabilities) - null).reshape(b, args.num_samples, -1)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                values = attribution_values(explainer, x, num_players)
                approximation = torch.matmul(coalitions, values)
                loss = F.mse_loss(approximation.float(), targets.float())
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * b
            seen += b
            if batch_index % 100 == 0:
                print(json.dumps({"epoch": epoch, "batch": batch_index, "batches": len(train_loader),
                                  "loss_so_far": total / seen}), flush=True)

        val_sampler = ShapleySampler(num_players)
        val_sampler.rng = np.random.default_rng(args.seed + 10_000)
        validation_loss = validate(explainer, surrogate, val_loader, val_sampler, null, device,
                                   args.validation_samples, grid_size, args.player_size)
        scheduler.step(validation_loss)
        improved = validation_loss < best_loss
        if improved:
            best_loss = validation_loss
            best_epoch = epoch
        record = {"epoch": epoch, "train_loss": total / seen, "validation_loss": validation_loss,
                  "lr": optimizer.param_groups[0]["lr"], "seconds": time.time() - started}
        with history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        state = {"epoch": epoch, "explainer": explainer.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "best_loss": best_loss, "best_epoch": best_epoch,
                 "null": null.detach().cpu(), "config": run_config, "class_names": protocol.class_names}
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
