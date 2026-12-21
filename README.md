# Imagenette conformal image explainers

The [video reproduction guide](video-conformal-explanations/README.md) covers the final Within-bin video experiments in the report, including the 95% and 96% policies and matched controls. The [earlier block-based video protocol](action/README.md) is also available. The instructions below cover the Imagenette workflow.

Independent reproduction of *Learning Conformal Explainers for Image Classifiers*. Exact paper numbers have **not** been reproduced. The active workflow below uses the final **stretch ResNet50** and computes **Saliency / Input×Gradient**. Historical experiments and duplicate implementations have been removed from the current tree; they remain only in Git history.

## 1. Install first (PowerShell, NVIDIA GPU)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e ".[torch,explainers]"
python -c "import torch; print(torch.__version__); assert torch.cuda.is_available(), 'CUDA GPU is required'"
```

The commands below assume this virtual environment is active. If PowerShell prevents activation, invoke `.\.venv\Scripts\python.exe` instead of `python`. Downloading the CUDA packages requires several GB.

## Start here: model and data

1. Download `imagenette-stretch-model-v1.zip` from the [model Release](https://github.com/Ryou-code/conformal-image-explainers/releases/tag/imagenette-stretch-model-v1).
2. Extract `best.pt` to `outputs/imagenette_resnet50_stretch/best.pt`. The ZIP also includes the matching split, normalization statistics, configuration and SHA256 checksums. The split and statistics already in this repository are identical to those in the bundle. Both standalone configs use portable paths. The binary checkpoint is unchanged; its embedded historical path strings are metadata and are not used to locate input files.
3. Obtain Imagenette **320px**, with `imagenette2-320` inside your data directory. From Python, if it is not already downloaded:

```python
from torchvision.datasets import Imagenette
Imagenette('data', split='train', size='320px', download=True)
```

Do not regenerate the split: use [outputs/imagenette_split.json](outputs/imagenette_split.json). Training/validation indices refer to torchvision's official train split (8522/947 images); calibration/test indices refer to its official val split (2924/1001). Preserve the dataset ordering. Split seed: 2025.

## Install and compute explanations

Run from the repository root with Python 3.10+ and CUDA-enabled PyTorch. The scripts require a CUDA GPU. The original environment used torch 2.9.0+cu128; this repository does not provide a fully locked environment.

```powershell
python -m pip install -e ".[torch,explainers]"
python scripts/cache_imagenette_attributions.py --data-root data --checkpoint outputs/imagenette_resnet50_stretch/best.pt --split-file outputs/imagenette_split.json --output-dir outputs/imagenette_cache_stretch_recomputed --methods saliency input_x_gradient
```

This loads the checkpoint in evaluation mode, reads preprocessing from its config, and processes calibration and test images. Change `--data-root` to your own directory if needed. Use a fresh output directory for a different model/configuration: existing progress files are resumed.

**Preprocessing:** resize the whole image to 224×224, no CenterCrop; normalize using the checkpoint's training-set RGB mean/std (not ImageNet defaults). Mean ≈ [0.462506, 0.457962, 0.430243], std ≈ [0.280637, 0.277109, 0.299749].

**Attributions:** target the original-image predicted class logit. Saliency sums absolute gradients across RGB channels. Input×Gradient sums normalized input times gradient across RGB channels, retaining the sign. `best.pt` is a checkpoint dictionary; weights are in `checkpoint['model']`, configuration in `checkpoint['config']`.

## Optional: run conformal evaluation

The first script produces display-space SLIC maps. The retained paper protocol instead uses normalized-image SLIC, so run this additional step before evaluation:

```powershell
python scripts/cache_normalized_segmentations.py --cache-dir outputs/imagenette_cache_stretch_recomputed
python scripts/run_cached_conformal_experiments.py --cache-dir outputs/imagenette_cache_stretch_recomputed --checkpoint outputs/imagenette_resnet50_stretch/best.pt --output-dir outputs/imagenette_results_stretch_recomputed --explainers saliency input_x_gradient --segmentation-name segmentations_normalized.npy --quantile-mode paper
```

The evaluation covers Pixelwise, Super-Pixels, Scaled and Summed at 85/90/95/99%. Masked pixels are set to normalized zero (the training RGB mean when displayed). `paper` quantiles and signed descending Summed accumulation reproduce the recorded protocol; they are not a claim of universal prediction-preservation guarantees. Do not interpret `--quantile-mode exact` alone as a solution to non-monotone prediction paths; the classifier prediction can change non-monotonically when pixels are added.

## Where everything lives

| Location | Purpose |
|---|---|
| `src/conformal_explainer/` | Core methods and model helpers |
| `scripts/` | Attribution, calibration, classifier/FastSHAP training and result summarization |
| `outputs/imagenette_resnet50_stretch/` | Portable model config and model download instructions |
| `outputs/imagenette_split.json` | Exact shared sample indices and class mapping |
| `outputs/imagenette_stats_stretch.json` | Matching normalization statistics |
| `outputs/imagenette_results_stretch/` | Frozen reference results, including all five explainers |
| `configs/paper_protocol.yaml` | Recorded Imagenette paper protocol |
| `third_party/` | Only upstream FastSHAP sampling utilities required by the two FastSHAP trainers, with license |

The active two-explainer commands do not regenerate the full five-explainer table. Additional explainer checkpoints and attribution caches are not included in the Release. Frozen results are never the default output destination.

See the [95% reference comparison](outputs/imagenette_results_stretch/paper_comparison_0.95.md). Recorded stretch classifier test accuracy: 0.997003. FastSHAP explanation sizes remain substantially different from the paper. For actual clean-download validation, dataset sizes, training limits and observed numerical differences, see [VERIFICATION.md](VERIFICATION.md).

## Remaining three explainers: complete pipeline

Run the initial Saliency/Input×Gradient caching and normalized SLIC steps above first. Then:

```powershell
python scripts/cache_gradient_shap.py
python scripts/cache_kernel_shap.py
python scripts/train_fastshap_surrogate_imagenette.py --surrogate-style original --batch-size 32 --output-dir outputs/fastshap_surrogate_stretch_retrained
python scripts/train_fastshap_original_imagenette.py --surrogate-checkpoint outputs/fastshap_surrogate_stretch_retrained/best.pt --output-dir outputs/fastshap_stretch_retrained
python scripts/cache_fastshap_original.py --checkpoint outputs/fastshap_stretch_retrained/best.pt
python scripts/run_cached_conformal_experiments.py --explainers saliency input_x_gradient gradient_shap_captum_default_stretch kernel_shap_elements_n25_stretch fastshap_original_stretch
```

FastSHAP requires training its surrogate and explainer: the Release contains only the ResNet50 classifier. Retraining is not claimed to reproduce the original FastSHAP checkpoint exactly. GradientSHAP defaults to zero baseline, 5 samples and zero noise. KernelSHAP defaults to raw RGB elements, 25 coalition samples and the Captum/sklearn solver; this underdetermined setup is retained to match the reference protocol, not as a recommendation for robust attribution.

Optional classifier retraining: `python scripts/train_imagenette.py`. It uses stretch and the saved normalization statistics and split, and writes to a separate retrained directory. For matching existing results, use the released classifier instead. `scripts/summarize_imagenette_results.py --help` exposes result-table summarization arguments.

No datasets, cached arrays, old experiment branches, clinical data, or alternative pretrained classifiers are included in the current source tree. Historical visualization and diagnostic experiments are not part of this delivery.

## Runtime and scope

The two-explainer full calibration runs thousands of masked predictions and may take tens of minutes on a laptop GPU. Raw-element KernelSHAP is especially slow; a full cache may take hours. FastSHAP commands train up to 100 epochs. Do not use the small integration-check results as scientific benchmark results. A successful execution is not a claim of matching paper metrics or bitwise reproduction across library/GPU versions.
