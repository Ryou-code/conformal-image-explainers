# Conformal Image Explainers — Imagenette reproduction

Independent reproduction of Learning Conformal Explainers for Image Classifiers (arXiv:2509.21209). This is not the authors' implementation, and exact paper numbers have not been reproduced.

## Setup

Requires Python 3.10 or newer. Run commands from this repository root:

```powershell
python -m pip install -e ".[torch,explainers,plots]"
python scripts/prepare_imagenette.py --help
python scripts/train_imagenette.py --help
python scripts/run_cached_conformal_experiments.py --help
```

## Contents

- `src/`: conformal image explanation and calibration implementation.
- `scripts/`: data preparation, training, attribution, evaluation and plotting.
- `configs/`: recorded paper protocol.
- `outputs/`: small result tables, JSON records and selected figures.
- `third_party/`: retained FastSHAP source and upstream license files.
- `REPRODUCTION_NOTES.md`: assumptions and unresolved interpretation issues.
- `EXPERIMENT_LOG.md`: historical experiment log; references to removed tests or old text experiments are historical only.

## Current results

See `outputs/imagenette_results_stretch/paper_comparison_0.95.md` for the 95% comparison and `outputs/conformal_ablation_decision/fixed_path_quantiles.json` for the later quantile ablation. Super-Pixels fidelity is close to the paper; FastSHAP region sizes, especially Summed, remain substantially different.

This export excludes datasets, checkpoints, attribution arrays, temporary files, and clinical data. Result records may reference excluded local artifacts; regenerate those before rerunning cached evaluations. No training or tests were rerun for this export.
