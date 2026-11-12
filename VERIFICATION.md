# Clean-download verification — 2026-11-11

Started from a fresh GitHub clone and downloaded the private model Release again. Created a new Python 3.13 virtual environment, installed CUDA PyTorch and project dependencies, and downloaded Imagenette from the official source. No original attribution caches were reused.

## Completed

- Release file hashes and exact dataset split verified.
- Dependency installation and `pip check` passed. Added the previously undeclared scikit-learn dependency; README now installs CUDA PyTorch before downloading data.
- Dataset: 9469 official train / 3925 official validation images; class order and complete, disjoint saved partitions verified.
- Full Saliency/Input×Gradient caching: 2924 calibration + 1001 test images. Array shapes and finite values checked. Classifier test accuracy: 0.997002997002997.
- Normalized SLIC: all 3925 images completed.
- Full calibration/evaluation: Saliency Pixelwise and Super-Pixels completed at 85/90/95/99%, 8 rows total. The user stopped the run before the remaining six explainer/method groups finished.
- Separate integration run: calibration/test each used 8 images; all five explainers produced finite 224x224 maps, 80 unique evaluation rows and a 20-row 95% comparison table.
- FastSHAP surrogate and explainer: each trained for one epoch on 64 train / 32 validation images; saved checkpoints were reloaded to generate FastSHAP maps.
- ResNet50 retraining: one epoch over the full training split, validation completed, best.pt saved and reloaded for a 10-class prediction.

## Limits

This is not a completed full benchmark rerun. The remaining six full calibration groups, full-data KernelSHAP/GradientSHAP/FastSHAP pipelines and convergence training for 30/100 epochs were not verified. Small integration metrics are not scientific benchmark results.

Numerical reproduction is not bitwise: full Saliency Pixelwise at 95% yielded fidelity 0.9380619381 and mean size 0.6862497157, versus retained reference 0.9390609391 / 0.6886229802. Reference tables were not replaced with these new results. Four unrelated bilinear FastSHAP ablation rows were removed; the retained reference contains exactly 5 explainers x 4 methods x 4 confidence levels.

Environment used: Windows, NVIDIA RTX 5090 Laptop GPU, torch 2.9.0+cu128, torchvision 0.24.0+cu128, Captum 0.9.0, NumPy 2.5.4, scikit-image 0.26.0, scikit-learn 1.9.1. Library/GPU differences may change results.

Unused legacy GradientSHAP helpers, diagnostic KernelSHAP solver and unused third-party helper classes were removed. No generated datasets, virtual environment, training checkpoints or integration caches are tracked in Git. Local verification artifacts were designated for deletion by the user after pushing these fixes.
