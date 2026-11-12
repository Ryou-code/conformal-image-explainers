"""Create a compact paper-vs-reproduction comparison for Imagenette."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

EXPLAINERS = {
    "kernel_shap_elements_n25": ("kernel_shap", "KernelSHAP"),
    "kernel_shap_elements_n25_stretch": ("kernel_shap", "KernelSHAP"),
    "fastshap_original": ("fastshap", "FastSHAP"),
    "fastshap_original_stretch": ("fastshap", "FastSHAP"),
    "gradient_shap_captum_default": ("gradient_shap", "GradientSHAP"),
    "gradient_shap_captum_default_stretch": ("gradient_shap", "GradientSHAP"),
    "saliency": ("saliency", "Saliency"),
    "input_x_gradient": ("input_x_gradient", "InputXGradient"),
}

# Appendix Tables 1 and 2, Imagenette rows at 95% confidence.
PAPER_SIZE = {
    "superpixel": {
        "kernel_shap": 0.955,
        "fastshap": 0.367,
        "gradient_shap": 0.641,
        "saliency": 0.589,
        "input_x_gradient": 0.561,
    },
    "scaled": {
        "kernel_shap": 0.950,
        "fastshap": 0.337,
        "gradient_shap": 0.384,
        "saliency": 0.479,
        "input_x_gradient": 0.499,
    },
    "pixelwise": {
        "kernel_shap": 0.958,
        "fastshap": 0.374,
        "gradient_shap": 0.795,
        "saliency": 0.674,
        "input_x_gradient": 0.810,
    },
    "summed": {
        "kernel_shap": 0.975,
        "fastshap": 0.782,
        "gradient_shap": 0.865,
        "saliency": 0.877,
        "input_x_gradient": 0.907,
    },
}

PAPER_FIDELITY = {
    "superpixel": {
        "kernel_shap": 0.957,
        "fastshap": 0.960,
        "gradient_shap": 0.970,
        "saliency": 0.961,
        "input_x_gradient": 0.960,
    },
    "scaled": {
        "kernel_shap": 0.955,
        "fastshap": 0.965,
        "gradient_shap": 0.940,
        "saliency": 0.946,
        "input_x_gradient": 0.938,
    },
    "pixelwise": {
        "kernel_shap": 0.960,
        "fastshap": 0.848,
        "gradient_shap": 0.902,
        "saliency": 0.872,
        "input_x_gradient": 0.904,
    },
    "summed": {
        "kernel_shap": 0.989,
        "fastshap": 0.958,
        "gradient_shap": 0.908,
        "saliency": 0.916,
        "input_x_gradient": 0.930,
    },
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results",
        type=Path,
        default=ROOT / "outputs" / "imagenette_results_stretch_recomputed" / "results.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "imagenette_results_stretch_recomputed",
    )
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--segmentation-name", default="segmentations_normalized.npy")
    parser.add_argument("--quantile-mode", default="paper")
    parser.add_argument("--summed-order", default="descending")
    parser.add_argument("--summed-accumulation", default="signed")
    args = parser.parse_args()

    rows = json.loads(args.results.read_text(encoding="utf-8"))
    selected_by_key = {}
    for row in rows:
        if row["explainer"] not in EXPLAINERS:
            continue
        if abs(row["confidence"] - args.confidence) >= 1e-9:
            continue
        if row.get("segmentation_name") != args.segmentation_name:
            continue
        if row.get("quantile_mode") != args.quantile_mode:
            continue
        if row["method"] == "summed" and (
            row.get("summed_order", "descending") != args.summed_order
            or row.get("summed_accumulation", "absolute") != args.summed_accumulation
        ):
            continue
        selected_by_key[(row["explainer"], row["method"])] = row
    selected = list(selected_by_key.values())
    selected.sort(key=lambda row: (row["method"], row["explainer"]))
    comparisons = []
    for row in selected:
        method = row["method"]
        explainer = row["explainer"]
        paper_key, display_name = EXPLAINERS[explainer]
        paper_size = PAPER_SIZE.get(method, {}).get(paper_key)
        paper_fidelity = PAPER_FIDELITY.get(method, {}).get(paper_key)
        comparisons.append(
            {
                "explainer": display_name,
                "method": method,
                "confidence": row["confidence"],
                "reproduction_fidelity": row["fidelity"],
                "paper_fidelity": paper_fidelity,
                "fidelity_delta": None if paper_fidelity is None else row["fidelity"] - paper_fidelity,
                "reproduction_mean_region_size": row["mean_region_size"],
                "paper_mean_region_size": paper_size,
                "region_size_delta": None if paper_size is None else row["mean_region_size"] - paper_size,
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / f"paper_comparison_{args.confidence:.2f}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]) if comparisons else [])
        if comparisons:
            writer.writeheader()
            writer.writerows(comparisons)

    md_path = args.output_dir / f"paper_comparison_{args.confidence:.2f}.md"
    lines = [
        f"# Imagenette comparison at {args.confidence:.0%} confidence",
        "",
        "| Explainer | Conformity | Fidelity (ours / paper) | Size (ours / paper) |",
        "|---|---|---:|---:|",
    ]
    for row in comparisons:
        paper_fidelity = row["paper_fidelity"]
        paper_size = row["paper_mean_region_size"]
        fidelity_text = f'{row["reproduction_fidelity"]:.3f} / {paper_fidelity:.3f}' if paper_fidelity is not None else f'{row["reproduction_fidelity"]:.3f} / -'
        size_text = f'{row["reproduction_mean_region_size"]:.3f} / {paper_size:.3f}' if paper_size is not None else f'{row["reproduction_mean_region_size"]:.3f} / -'
        lines.append(f'| {row["explainer"]} | {row["method"]} | {fidelity_text} | {size_text} |')
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(comparisons), "csv": str(csv_path), "markdown": str(md_path)}))


if __name__ == "__main__":
    main()
