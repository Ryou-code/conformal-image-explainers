# Imagenette comparison at 95% confidence

| Explainer | Conformity | Fidelity (ours / paper) | Size (ours / paper) |
|---|---|---:|---:|
| fastshap | pixelwise | 0.937 / 0.848 | 0.512 / 0.374 |
| fastshap_b64_s4 | pixelwise | 0.939 / - | 0.593 / - |
| gradient_shap | pixelwise | 0.914 / 0.902 | 0.884 / 0.795 |
| input_x_gradient | pixelwise | 0.935 / 0.904 | 0.928 / 0.810 |
| kernel_shap | pixelwise | 0.941 / 0.960 | 0.248 / 0.958 |
| saliency | pixelwise | 0.936 / 0.872 | 0.726 / 0.674 |
| fastshap | scaled | 0.926 / 0.965 | 0.630 / 0.337 |
| fastshap_b64_s4 | scaled | 0.923 / - | 0.702 / - |
| gradient_shap | scaled | 0.956 / 0.940 | 0.311 / 0.384 |
| input_x_gradient | scaled | 0.941 / 0.938 | 0.548 / 0.499 |
| kernel_shap | scaled | 0.946 / 0.955 | 0.197 / 0.950 |
| saliency | scaled | 0.948 / 0.946 | 0.481 / 0.479 |
| fastshap | summed | 0.943 / 0.958 | 0.601 / 0.782 |
| fastshap_b64_s4 | summed | 0.941 / - | 0.681 / - |
| gradient_shap | summed | 0.923 / 0.908 | 0.921 / 0.865 |
| input_x_gradient | summed | 0.935 / 0.930 | 0.942 / 0.907 |
| kernel_shap | summed | 0.984 / 0.989 | 0.303 / 0.975 |
| saliency | summed | 0.932 / 0.916 | 0.918 / 0.877 |
| fastshap | superpixel | 0.931 / 0.960 | 0.626 / 0.367 |
| fastshap_b64_s4 | superpixel | 0.947 / - | 0.694 / - |
| gradient_shap | superpixel | 0.973 / 0.970 | 0.444 / 0.641 |
| input_x_gradient | superpixel | 0.950 / 0.960 | 0.610 / 0.561 |
| kernel_shap | superpixel | 0.941 / 0.957 | 0.248 / 0.955 |
| saliency | superpixel | 0.965 / 0.961 | 0.661 / 0.589 |
