"""Model-agnostic conformal calibration for nested sufficient subsets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .core import conformal_upper_quantile


@dataclass(frozen=True)
class SubsetCalibrationResult:
    alpha: float
    confidence: float
    threshold: float
    selected_index: int
    calibration_size: int
    per_sample_scores: NDArray[np.float64]


@dataclass(frozen=True)
class SubsetEvaluationResult:
    fidelity: float
    stable_fidelity: float
    selected_value: float
    selected_index: int
    sample_size: int


class ConformalSubsetCalibrator:
    """Calibrate a nested retained-subset size from preservation paths.

    Each row of a preservation matrix corresponds to one exchangeable sample.
    Columns correspond to increasing retained-subset sizes.  A value is true
    when the reduced input preserves the full-input model prediction.

    The score is the first column whose entire suffix is true.  This stable-
    suffix definition remains valid when adding a feature temporarily flips a
    prediction, and it makes ``score <= q`` a sufficient condition for
    preservation at ``q`` and every larger candidate.
    """

    def __init__(self, candidates: ArrayLike, *, alpha: float = 0.05) -> None:
        values = np.asarray(candidates, dtype=float).reshape(-1)
        if values.size == 0 or not np.isfinite(values).all():
            raise ValueError("candidates must be finite and non-empty")
        if np.any(np.diff(values) <= 0):
            raise ValueError("candidates must be strictly increasing")
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must lie in (0, 1)")
        self.candidates = values
        self.alpha = float(alpha)
        self.calibration_: SubsetCalibrationResult | None = None

    def scores(self, preservation: ArrayLike) -> NDArray[np.float64]:
        matrix = np.asarray(preservation, dtype=bool)
        if matrix.ndim != 2 or matrix.shape[1] != len(self.candidates):
            raise ValueError(
                "preservation must have shape [N, len(candidates)]"
            )
        if len(matrix) == 0:
            raise ValueError("preservation must contain at least one sample")
        if not matrix[:, -1].all():
            raise ValueError(
                "the full-input candidate must preserve every prediction; "
                "use deterministic inference or treat failures explicitly"
            )
        stable = np.logical_and.accumulate(matrix[:, ::-1], axis=1)[:, ::-1]
        first = np.argmax(stable, axis=1)
        return self.candidates[first].astype(float, copy=False)

    def fit(self, preservation: ArrayLike) -> SubsetCalibrationResult:
        scores = self.scores(preservation)
        threshold = conformal_upper_quantile(scores, self.alpha)
        if not np.isfinite(threshold):
            threshold = float(self.candidates[-1])
        selected_index = int(np.searchsorted(self.candidates, threshold, side="left"))
        selected_index = min(selected_index, len(self.candidates) - 1)
        result = SubsetCalibrationResult(
            alpha=self.alpha,
            confidence=1.0 - self.alpha,
            threshold=float(threshold),
            selected_index=selected_index,
            calibration_size=len(scores),
            per_sample_scores=scores.copy(),
        )
        self.calibration_ = result
        return result

    def evaluate(self, preservation: ArrayLike) -> SubsetEvaluationResult:
        if self.calibration_ is None:
            raise RuntimeError("fit must be called before evaluate")
        matrix = np.asarray(preservation, dtype=bool)
        scores = self.scores(matrix)
        index = self.calibration_.selected_index
        return SubsetEvaluationResult(
            fidelity=float(matrix[:, index].mean()),
            stable_fidelity=float((scores <= self.calibration_.threshold).mean()),
            selected_value=float(self.candidates[index]),
            selected_index=index,
            sample_size=len(matrix),
        )
