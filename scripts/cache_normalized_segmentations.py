"""Compute the Appendix-I SLIC path directly on normalized cached images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap
from skimage.segmentation import slic

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "outputs" / "imagenette_cache_stretch_recomputed")
    parser.add_argument("--splits", nargs="+", choices=["calibration", "test"], default=["calibration", "test"])
    parser.add_argument("--output-name", default="segmentations_normalized.npy")
    parser.add_argument("--n-segments", type=int, default=50)
    parser.add_argument("--compactness", type=float, default=10.0)
    parser.add_argument("--sigma", type=float, default=1.0)
    args = parser.parse_args()

    for split_name in args.splits:
        split_dir = args.cache_dir / split_name
        images = np.load(split_dir / "images.npy", mmap_mode="r")
        output_path = split_dir / args.output_name
        if output_path.exists():
            output = np.load(output_path, mmap_mode="r+")
            if output.shape != (len(images), images.shape[2], images.shape[3]):
                raise ValueError(f"existing cache has wrong shape: {output.shape}")
        else:
            output = open_memmap(
                output_path, mode="w+", dtype=np.uint16,
                shape=(len(images), images.shape[2], images.shape[3]),
            )
        completed = 0
        while completed < len(output) and np.any(output[completed]):
            completed += 1
        for index in range(completed, len(images)):
            image = images[index]
            output[index] = slic(
                np.asarray(image, dtype=np.float32).transpose(1, 2, 0),
                n_segments=args.n_segments,
                compactness=args.compactness,
                sigma=args.sigma,
                start_label=1,
            ).astype(np.uint16)
            if (index + 1) % 100 == 0 or index + 1 == len(images):
                output.flush()
                print(json.dumps({"split": split_name, "completed": index + 1, "size": len(images)}), flush=True)


if __name__ == "__main__":
    main()
