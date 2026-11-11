"""Quantify how much the conformal quantile rule changes fixed image paths."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs" / "imagenette_results_protocol_ablation" / "results.json"
PAPER = (
    ROOT
    / "outputs"
    / "imagenette_results_protocol_ablation"
    / "paper_comparison_0.95.csv"
)
OUTPUT = ROOT / "outputs" / "conformal_ablation_decision" / "fixed_path_quantiles.json"

NAME = {
    "saliency": "Saliency",
    "input_x_gradient": "InputXGradient",
    "gradient_shap_captum_default": "GradientSHAP",
    "kernel_shap_elements_n25": "KernelSHAP",
}


def describe(values: list[float]) -> dict[str, float]:
    x = np.asarray(values, dtype=float)
    return {
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "p95": float(np.quantile(x, 0.95)),
        "max": float(x.max()),
    }


def main() -> None:
    rows = json.loads(RESULTS.read_text(encoding="utf-8"))
    relevant = [
        row
        for row in rows
        if row.get("explainer") in NAME
        and row.get("segmentation_name") == "segmentations_normalized.npy"
        and row.get("summed_order", "descending") == "descending"
        and row.get("summed_accumulation", "signed") == "signed"
        and row.get("quantile_mode") in {"paper", "exact"}
    ]
    by_key = {
        (
            row["explainer"],
            row["method"],
            float(row["confidence"]),
            row["quantile_mode"],
        ): row
        for row in relevant
    }
    pairs = []
    for explainer in NAME:
        for method in ("pixelwise", "superpixel", "scaled", "summed"):
            for confidence in (0.85, 0.90, 0.95, 0.99):
                paper = by_key[(explainer, method, confidence, "paper")]
                exact = by_key[(explainer, method, confidence, "exact")]
                pairs.append(
                    {
                        "explainer": NAME[explainer],
                        "method": method,
                        "confidence": confidence,
                        "paper_mode_fidelity": paper["fidelity"],
                        "exact_mode_fidelity": exact["fidelity"],
                        "absolute_fidelity_change": abs(exact["fidelity"] - paper["fidelity"]),
                        "paper_mode_size": paper["mean_region_size"],
                        "exact_mode_size": exact["mean_region_size"],
                        "absolute_size_change": abs(
                            exact["mean_region_size"] - paper["mean_region_size"]
                        ),
                    }
                )

    with PAPER.open(newline="", encoding="utf-8") as stream:
        reference_rows = list(csv.DictReader(stream))
    reference = {
        (row["explainer"], row["method"]): row
        for row in reference_rows
        if row["explainer"] in set(NAME.values())
    }
    attribution = []
    for pair in [row for row in pairs if row["confidence"] == 0.95]:
        ref = reference[(pair["explainer"], pair["method"])]
        for metric, paper_mode_key, exact_key, target_key in (
            ("fidelity", "paper_mode_fidelity", "exact_mode_fidelity", "paper_fidelity"),
            ("size", "paper_mode_size", "exact_mode_size", "paper_mean_region_size"),
        ):
            base = float(pair[paper_mode_key])
            exact = float(pair[exact_key])
            target = float(ref[target_key])
            original_gap = abs(base - target)
            quantile_change = abs(exact - base)
            attribution.append(
                {
                    "explainer": pair["explainer"],
                    "method": pair["method"],
                    "metric": metric,
                    "paper_target": target,
                    "paper_quantile_result": base,
                    "exact_quantile_result": exact,
                    "original_gap": original_gap,
                    "quantile_change": quantile_change,
                    "change_to_gap_ratio": (
                        quantile_change / original_gap if original_gap > 1e-12 else None
                    ),
                    "exact_is_closer": abs(exact - target) < original_gap,
                    "target_between_two_quantile_results": min(base, exact)
                    <= target
                    <= max(base, exact),
                }
            )

    ratios = [
        row["change_to_gap_ratio"]
        for row in attribution
        if row["change_to_gap_ratio"] is not None
    ]
    report = {
        "question": "Can the paper-vs-exact finite-sample quantile convention explain the reproduction gap when all upstream paths are fixed?",
        "fixed_path_pairs": len(pairs),
        "all_confidences": {
            "absolute_fidelity_change": describe(
                [row["absolute_fidelity_change"] for row in pairs]
            ),
            "absolute_size_change": describe(
                [row["absolute_size_change"] for row in pairs]
            ),
        },
        "paper_gap_at_95pct": {
            "comparisons": len(attribution),
            "change_to_gap_ratio": describe(ratios),
            "exact_closer_count": sum(row["exact_is_closer"] for row in attribution),
            "paper_target_between_quantile_results_count": sum(
                row["target_between_two_quantile_results"] for row in attribution
            ),
        },
        "interpretation": (
            "This isolates only the finite-sample quantile convention. It does not test "
            "unreleased paper prediction paths or every possible conformity-score definition."
        ),
        "pairs": pairs,
        "attribution_95pct": attribution,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
