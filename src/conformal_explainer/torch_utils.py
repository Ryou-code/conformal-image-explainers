"""Small PyTorch adapters and gradient attribution baselines."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def torch_predictor(model, *, device: str | None = None) -> Callable[[np.ndarray], np.ndarray]:
    """Wrap a PyTorch classifier as the NumPy predictor expected by the core."""

    import torch

    target_device = torch.device(device or next(model.parameters()).device)
    model.eval()

    def predict(batch: np.ndarray) -> np.ndarray:
        inputs = torch.as_tensor(batch, dtype=torch.float32, device=target_device)
        with torch.inference_mode():
            return model(inputs).detach().cpu().numpy()

    return predict


def _targets(model, inputs, targets):
    import torch

    if targets is not None:
        return torch.as_tensor(targets, dtype=torch.long, device=inputs.device)
    with torch.no_grad():
        return model(inputs).argmax(dim=1)


def saliency(model, inputs, targets=None, *, absolute: bool = True):
    """Vanilla saliency, returned as a spatial [N,H,W] map."""

    x = inputs.detach().clone().requires_grad_(True)
    labels = _targets(model, x, targets)
    scores = model(x).gather(1, labels[:, None]).sum()
    gradients = __import__("torch").autograd.grad(scores, x)[0]
    if absolute:
        gradients = gradients.abs()
    return gradients.sum(dim=1).detach()


def input_x_gradient(model, inputs, targets=None):
    """Input-times-gradient attribution, summed over image channels."""

    x = inputs.detach().clone().requires_grad_(True)
    labels = _targets(model, x, targets)
    scores = model(x).gather(1, labels[:, None]).sum()
    gradients = __import__("torch").autograd.grad(scores, x)[0]
    return (x * gradients).sum(dim=1).detach()


def gradient_shap(
    model,
    inputs,
    targets=None,
    *,
    baseline=0.0,
    n_samples: int = 32,
    noise_std: float = 0.0,
    generator=None,
):
    """A minimal GradientSHAP estimator without a Captum dependency."""

    import torch

    labels = _targets(model, inputs, targets)
    base = torch.as_tensor(baseline, dtype=inputs.dtype, device=inputs.device)
    base = torch.broadcast_to(base, inputs.shape)
    total = torch.zeros_like(inputs)
    for _ in range(n_samples):
        alpha = torch.rand(
            (len(inputs), 1, 1, 1), device=inputs.device, generator=generator
        )
        noise = torch.randn(
            inputs.shape, device=inputs.device, dtype=inputs.dtype, generator=generator
        ) * noise_std
        sample = (base + alpha * (inputs - base) + noise).detach().requires_grad_(True)
        scores = model(sample).gather(1, labels[:, None]).sum()
        gradient = torch.autograd.grad(scores, sample)[0]
        total += gradient * (inputs - base)
    return (total / n_samples).sum(dim=1).detach()

