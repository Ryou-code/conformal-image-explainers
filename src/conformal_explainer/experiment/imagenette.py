"""Deterministic Imagenette splits matching Table 5 of the paper."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from torch.utils.data import Subset
from torchvision.datasets import Imagenette


@dataclass(frozen=True)
class ImagenetteProtocol:
    seed: int
    train_indices: list[int]
    validation_indices: list[int]
    calibration_indices: list[int]
    test_indices: list[int]
    class_names: list[str]
    class_to_idx: dict[str, int]

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ImagenetteProtocol":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def _stratified_partition(
    targets: list[int], second_size: int, seed: int
) -> tuple[list[int], list[int]]:
    """Split indices while preserving class ratios and exact total size."""

    y = np.asarray(targets, dtype=np.int64)
    n = len(y)
    if not 0 < second_size < n:
        raise ValueError("second_size must be between zero and dataset size")
    classes, counts = np.unique(y, return_counts=True)
    exact = counts * (second_size / n)
    allocations = np.floor(exact).astype(int)
    remainder = second_size - int(allocations.sum())
    order = np.argsort(-(exact - allocations), kind="stable")
    allocations[order[:remainder]] += 1

    rng = np.random.default_rng(seed)
    first: list[int] = []
    second: list[int] = []
    for class_id, allocation in zip(classes, allocations):
        indices = np.flatnonzero(y == class_id)
        rng.shuffle(indices)
        second.extend(indices[:allocation].tolist())
        first.extend(indices[allocation:].tolist())
    rng.shuffle(first)
    rng.shuffle(second)
    return first, second


def build_imagenette_protocol(
    root: str | Path,
    *,
    seed: int = 2025,
    download: bool = False,
) -> ImagenetteProtocol:
    """Build the exact 8522/947/2924/1001 sizes reported in Table 5.

    The official train and validation folders have 9469 and 3925 images.  The
    paper does not publish indices, so we use a seeded stratified split and save
    every index for later audit and reuse.
    """

    official_train = Imagenette(root, split="train", size="320px", download=download)
    official_val = Imagenette(root, split="val", size="320px", download=False)
    train_targets = [label for _, label in official_train._samples]
    val_targets = [label for _, label in official_val._samples]
    train, validation = _stratified_partition(train_targets, 947, seed)
    calibration, test = _stratified_partition(val_targets, 1001, seed + 1)
    protocol = ImagenetteProtocol(
        seed=seed,
        train_indices=train,
        validation_indices=validation,
        calibration_indices=calibration,
        test_indices=test,
        class_names=list(official_train.classes),
        class_to_idx={str(k): int(v) for k, v in official_train.class_to_idx.items()},
    )
    expected = (8522, 947, 2924, 1001)
    actual = tuple(
        len(part)
        for part in (
            protocol.train_indices,
            protocol.validation_indices,
            protocol.calibration_indices,
            protocol.test_indices,
        )
    )
    if actual != expected:
        raise RuntimeError(f"unexpected split sizes: {actual}, expected {expected}")
    return protocol


def datasets_from_protocol(root, protocol, train_transform, eval_transform):
    """Create transformed Subsets while preserving the recorded indices."""

    train_augmented = Imagenette(root, split="train", size="320px", transform=train_transform)
    train_evaluation = Imagenette(root, split="train", size="320px", transform=eval_transform)
    official_val = Imagenette(root, split="val", size="320px", transform=eval_transform)
    return {
        "train": Subset(train_augmented, protocol.train_indices),
        "validation": Subset(train_evaluation, protocol.validation_indices),
        "calibration": Subset(official_val, protocol.calibration_indices),
        "test": Subset(official_val, protocol.test_indices),
    }
