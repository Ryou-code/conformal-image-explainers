"""Summarize fixed-predictor sensitivity to attribution construction choices."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs" / "gradient_reduction_screen.json"
OUTPUT = ROOT / "outputs" / "stage_isolation" / "explanation_stage.json"


def main() -> None:
    rows = json.loads(SOURCE.read_text(encoding="utf-8"))
    summary = {}
    for family in ("saliency", "ixg"):
        summary[family] = {}
        for method in ("pixelwise", "scaled"):
            selected = [
                row
                for row in rows
                if row["family"] == family and row["method"] == method
            ]
            fidelity = np.asarray([row["fidelity"] for row in selected], dtype=float)
            size = np.asarray([row["mean_region_size"] for row in selected], dtype=float)
            summary[family][method] = {
                "variant_count": len(selected),
                "fidelity_min": float(fidelity.min()),
                "fidelity_max": float(fidelity.max()),
                "fidelity_range": float(np.ptp(fidelity)),
                "mean_region_size_min": float(size.min()),
                "mean_region_size_max": float(size.max()),
                "mean_region_size_range": float(np.ptp(size)),
                "smallest_subset_variant": selected[int(np.argmin(size))]["candidate"],
                "largest_subset_variant": selected[int(np.argmax(size))]["candidate"],
            }
    report = {
        "design": (
            "The predictor, data split, masking baseline, confidence, and "
            "conformal implementation are fixed. Only gradient target and RGB "
            "channel reduction are changed."
        ),
        "source": str(SOURCE.relative_to(ROOT)),
        "calibration_size": 512,
        "test_size": 256,
        "confidence": 0.95,
        "summary": summary,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
