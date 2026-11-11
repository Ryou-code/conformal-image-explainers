"""SLIC segmentation matching Appendix I of the paper."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from skimage.segmentation import slic


def slic_segmentations(
    images: ArrayLike,
    *,
    n_segments: int = 50,
    compactness: float = 10.0,
    sigma: float = 1.0,
    start_label: int = 1,
    **kwargs: Any,
) -> NDArray[np.int64]:
    """Segment NCHW images with the paper's stated SLIC defaults.

    SLIC should normally receive display-space (denormalized) RGB images.
    """

    x = np.asarray(images, dtype=float)
    if x.ndim != 4:
        raise ValueError("images must have shape [N,C,H,W]")
    segmentations = [
        slic(
            np.moveaxis(image, 0, -1),
            n_segments=n_segments,
            compactness=compactness,
            sigma=sigma,
            start_label=start_label,
            channel_axis=-1,
            **kwargs,
        )
        for image in x
    ]
    return np.asarray(segmentations, dtype=np.int64)

