"""Download Imagenette-320 and record the paper-sized deterministic splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conformal_explainer.experiment.imagenette import build_imagenette_protocol


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "imagenette_split.json")
    parser.add_argument("--seed", type=int, default=2025)
    args = parser.parse_args()
    protocol = build_imagenette_protocol(args.data_root, seed=args.seed, download=True)
    protocol.save(args.output)
    print(
        json.dumps(
            {
                "split_file": str(args.output),
                "seed": protocol.seed,
                "train": len(protocol.train_indices),
                "validation": len(protocol.validation_indices),
                "calibration": len(protocol.calibration_indices),
                "test": len(protocol.test_indices),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

