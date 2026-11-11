# Center-crop vs direct-stretch at 95% confidence

Mean absolute error against the paper across each explainer's four conformity
functions. Lower is closer to the reported experiment.

| Explainer | Fidelity MAE crop | Fidelity MAE stretch | Size MAE crop | Size MAE stretch |
|---|---:|---:|---:|---:|
| KernelSHAP | 0.0262 | 0.0085 | 0.0334 | 0.0343 |
| FastSHAP | 0.0337 | 0.0337 | 0.1997 | 0.2608 |
| GradientSHAP | 0.0318 | 0.0298 | 0.0774 | 0.0938 |
| Saliency | 0.0228 | 0.0198 | 0.0419 | 0.0534 |
| InputXGradient | 0.0213 | 0.0213 | 0.0763 | 0.0748 |
| **All 20 points** | **0.0272** | **0.0226** | **0.0857** | **0.1034** |

By conformity function, direct stretch most clearly improves Super-Pixels:
fidelity MAE drops from 0.0162 to 0.0042 and size MAE from 0.0450 to 0.0429.
It also improves Scaled fidelity MAE from 0.0142 to 0.0092, but worsens its
size MAE from 0.0489 to 0.0876. This supports the full-frame preprocessing
hypothesis without treating it as a complete explanation of the remaining
FastSHAP and Summed Values gaps.
