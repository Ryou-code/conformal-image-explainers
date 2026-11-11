"""Conformal sufficient explanations for image classifiers."""

from .core import (
    CalibrationResult,
    ConformalImageExplainer,
    EvaluationResult,
    conformal_lower_quantile,
    conformal_upper_quantile,
)
from .segmentation import slic_segmentations

from .subset import (
    ConformalSubsetCalibrator,
    SubsetCalibrationResult,
    SubsetEvaluationResult,
)

__all__ = [
    "CalibrationResult",
    "ConformalImageExplainer",
    "EvaluationResult",
    "conformal_lower_quantile",
    "conformal_upper_quantile",
    "slic_segmentations",
    "ConformalSubsetCalibrator",
    "SubsetCalibrationResult",
    "SubsetEvaluationResult",
]
