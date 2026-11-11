"""Core calibration and inference algorithms.

The implementation follows equations (3)--(5) and Algorithms A/B of
Alkhatib & Lowry (2025).  It deliberately keeps the classifier behind a
small NumPy callable interface so the conformal layer is independent of the
deep-learning framework used to train the black box.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

Method = Literal["pixelwise", "superpixel", "scaled", "summed"]
QuantileMode = Literal["exact", "paper"]
SummedOrder = Literal["descending", "ascending_absolute"]
SummedAccumulation = Literal["signed", "absolute"]
PredictFn = Callable[[NDArray[np.floating]], ArrayLike]


def _check_alpha(alpha: float) -> None:
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")


def conformal_lower_quantile(scores: ArrayLike, alpha: float) -> float:
    """Finite-sample-valid lower order statistic for a conformity score.

    For ``n`` calibration scores, the largest admissible one-based rank is
    ``floor((n + 1) * alpha)``.  Returning ``-inf`` when that rank is zero is
    the conservative small-calibration-set behavior: every feature passes the
    resulting lower threshold.
    """

    _check_alpha(alpha)
    values = np.asarray(scores, dtype=float).reshape(-1)
    if values.size == 0 or np.isnan(values).any():
        raise ValueError("scores must be non-empty and contain no NaNs")
    rank = int(np.floor((values.size + 1) * alpha))
    if rank < 1:
        return float("-inf")
    rank = min(rank, values.size)
    return float(np.sort(values)[rank - 1])


def conformal_upper_quantile(scores: ArrayLike, alpha: float) -> float:
    """Finite-sample-valid upper order statistic for nonconformity scores.

    The one-based rank is ``ceil((n + 1) * (1 - alpha))``.  If the requested
    rank exceeds the calibration size, ``+inf`` is the conservative split-
    conformal threshold unless the caller can substitute a known finite upper
    bound for its score space.
    """

    _check_alpha(alpha)
    values = np.asarray(scores, dtype=float).reshape(-1)
    if values.size == 0 or np.isnan(values).any():
        raise ValueError("scores must be non-empty and contain no NaNs")
    rank = int(np.ceil((values.size + 1) * (1.0 - alpha)))
    if rank > values.size:
        return float("inf")
    rank = max(rank, 1)
    return float(np.sort(values)[rank - 1])


def _to_labels(output: ArrayLike) -> NDArray[np.int64]:
    array = np.asarray(output)
    if array.ndim == 1:
        return array.astype(np.int64, copy=False)
    if array.ndim != 2:
        raise ValueError(
            "predict_fn must return class labels [N] or logits/probabilities [N, K]"
        )
    return np.argmax(array, axis=1).astype(np.int64, copy=False)


def _predict_batched(
    predict_fn: PredictFn, images: NDArray[np.floating], batch_size: int
) -> NDArray[np.int64]:
    outputs: list[NDArray[np.int64]] = []
    for start in range(0, len(images), batch_size):
        labels = _to_labels(predict_fn(images[start : start + batch_size]))
        if len(labels) != len(images[start : start + batch_size]):
            raise ValueError("predict_fn returned the wrong batch length")
        outputs.append(labels)
    return np.concatenate(outputs) if outputs else np.empty(0, dtype=np.int64)


def _spatial_attributions(attributions: ArrayLike) -> NDArray[np.floating]:
    """Convert [N,H,W] or [N,C,H,W] attribution arrays to [N,H,W].

    Channel attributions are summed, matching the additive interpretation of
    feature attributions.  Callers that need a different convention should
    aggregate channels before passing the array.
    """

    values = np.asarray(attributions)
    if not np.issubdtype(values.dtype, np.floating):
        values = values.astype(np.float32)
    if values.ndim == 4:
        values = values.sum(axis=1)
    if values.ndim != 3:
        raise ValueError("attributions must have shape [N,H,W] or [N,C,H,W]")
    if not np.isfinite(values).all():
        raise ValueError("attributions must be finite")
    return values


def _standardize_per_image(values: NDArray[np.floating]) -> NDArray[np.floating]:
    flat = values.reshape(len(values), -1)
    means = flat.mean(axis=1)[:, None, None]
    stds = flat.std(axis=1)[:, None, None]
    # A constant attribution map carries no ranking information.  Keeping it at
    # zero is deterministic and avoids NaNs in calibration.
    return np.divide(values - means, stds, out=np.zeros_like(values), where=stds > 0)


def _validate_images_and_maps(
    images: ArrayLike, attributions: ArrayLike
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    x = np.asarray(images)
    if not np.issubdtype(x.dtype, np.floating):
        x = x.astype(np.float32)
    phi = _spatial_attributions(attributions)
    if x.ndim != 4:
        raise ValueError("images must have shape [N,C,H,W]")
    if x.shape[0] != phi.shape[0] or x.shape[2:] != phi.shape[1:]:
        raise ValueError(
            f"image shape {x.shape} and attribution shape {phi.shape} are incompatible"
        )
    if not np.isfinite(x).all():
        raise ValueError("images must be finite")
    return x, phi


def _validate_segmentations(
    segmentations: ArrayLike | None, n: int, height: int, width: int
) -> NDArray[np.int64]:
    if segmentations is None:
        raise ValueError("segmentations are required for superpixel/scaled methods")
    segments = np.asarray(segmentations)
    if segments.shape != (n, height, width):
        raise ValueError(
            f"segmentations must have shape {(n, height, width)}, got {segments.shape}"
        )
    segments = segments.astype(np.int64, copy=False)
    if segments.size and segments.min() < 0:
        raise ValueError("segmentation labels must be non-negative integers")
    return segments


def _superpixel_masks(
    pixel_masks: NDArray[np.bool_],
    segmentations: NDArray[np.int64],
    rho: float | int,
) -> NDArray[np.bool_]:
    """Expand selected pixels to SLIC regions.

    A float ``rho`` in (0, 1] is interpreted as a proportion, following the
    paper's equation (4).  An integer is interpreted as an absolute pixel
    count, following Appendix I (which uses ``rho=100``).
    """

    if isinstance(rho, (float, np.floating)) and 0.0 < rho <= 1.0:
        proportional = True
    elif isinstance(rho, (int, np.integer)) and rho >= 1:
        proportional = False
    else:
        raise ValueError("rho must be a float in (0,1] or a positive integer")

    result = np.zeros_like(pixel_masks, dtype=bool)
    for i, segmentation in enumerate(segmentations):
        # SLIC labels are small non-negative integers.  Using them directly in
        # bincount avoids recomputing a 50k-element unique/inverse map for every
        # image at every one of the 99 attribution thresholds.
        flat_regions = segmentation.reshape(-1)
        region_sizes = np.bincount(flat_regions)
        overlaps = np.bincount(
            flat_regions, weights=pixel_masks[i].reshape(-1).astype(np.uint8)
        )
        if proportional:
            proportions = np.divide(
                overlaps,
                region_sizes,
                out=np.zeros_like(overlaps, dtype=float),
                where=region_sizes > 0,
            )
            selected_regions = proportions >= float(rho)
        else:
            selected_regions = overlaps >= rho
        result[i] = selected_regions[flat_regions].reshape(segmentation.shape)
    return result


def _superpixel_activation_thresholds(
    maps: NDArray[np.floating],
    segmentations: NDArray[np.int64],
    rho: float | int,
) -> NDArray[np.float32]:
    """Precompute the attribution threshold at which each region activates.

    A region with ``k`` required selected pixels is active exactly when the
    image-level threshold is no larger than its k-th largest attribution.  This
    turns 99 repeated pixel-count scans into one preprocessing pass.
    """

    proportional = isinstance(rho, (float, np.floating)) and 0.0 < rho <= 1.0
    absolute = isinstance(rho, (int, np.integer)) and rho >= 1
    if not (proportional or absolute):
        raise ValueError("rho must be a float in (0,1] or a positive integer")
    max_label = int(segmentations.max(initial=0))
    activation = np.full((len(maps), max_label + 1), -np.inf, dtype=np.float32)
    for i, segmentation in enumerate(segmentations):
        flat_labels = segmentation.reshape(-1)
        counts = np.bincount(flat_labels, minlength=max_label + 1)
        # Group pixels once.  Repeated ``segmentation == label`` scans would
        # inspect each 224x224 image roughly 50 times.
        order = np.argsort(flat_labels, kind="quicksort")
        grouped_values = maps[i].reshape(-1)[order]
        offset = 0
        for label, count in enumerate(counts):
            if count:
                values = grouped_values[offset : offset + count]
                required = int(np.ceil(float(rho) * count)) if proportional else int(rho)
                if required <= count:
                    activation[i, label] = np.partition(values, count - required)[
                        count - required
                    ]
                offset += count
    return activation


def _superpixel_masks_from_activation(
    activation: NDArray[np.float32],
    thresholds: NDArray[np.floating],
    segmentations: NDArray[np.int64],
) -> NDArray[np.bool_]:
    selected_regions = activation >= thresholds[:, None]
    flat_labels = segmentations.reshape(len(segmentations), -1)
    masks = np.take_along_axis(selected_regions, flat_labels, axis=1)
    return masks.reshape(segmentations.shape)


def _broadcast_baseline(
    baseline: ArrayLike | float, images: NDArray[np.floating]
) -> NDArray[np.floating]:
    base = np.asarray(baseline, dtype=images.dtype)
    try:
        return np.broadcast_to(base, images.shape)
    except ValueError as exc:
        # [C] is a natural baseline representation for NCHW data.
        if base.ndim == 1 and base.shape[0] == images.shape[1]:
            return np.broadcast_to(base[None, :, None, None], images.shape)
        raise ValueError(f"baseline with shape {base.shape} is not broadcastable to images") from exc


def _apply_mask(
    images: NDArray[np.floating], masks: NDArray[np.bool_], baseline: ArrayLike | float
) -> NDArray[np.floating]:
    base = _broadcast_baseline(baseline, images)
    expanded = masks[:, None, :, :]
    return np.where(expanded, images, base)


@dataclass(frozen=True)
class CalibrationResult:
    method: Method
    alpha: float
    confidence: float
    threshold: float
    calibration_size: int
    per_image_scores: NDArray[np.float64]
    percentiles: tuple[float, ...]
    rho: float | int


@dataclass(frozen=True)
class EvaluationResult:
    fidelity: float
    mean_region_size: float
    region_size_std: float
    per_image_region_size: NDArray[np.float64]
    original_predictions: NDArray[np.int64]
    masked_predictions: NDArray[np.int64]


class ConformalImageExplainer:
    """Calibrate and apply a conformal sufficient-explanation mask.

    Parameters mirror the paper.  ``rho=100`` reproduces Appendix I, while a
    float such as ``rho=0.1`` follows equation (4)'s proportional wording.
    """

    def __init__(
        self,
        method: Method = "scaled",
        *,
        alpha: float = 0.05,
        percentiles: Sequence[float] = tuple(range(99, 0, -1)),
        rho: float | int = 100,
        baseline: ArrayLike | float = 0.0,
        batch_size: int = 64,
        summed_include_crossing: bool = False,
        summed_order: SummedOrder = "descending",
        summed_accumulation: SummedAccumulation = "signed",
        quantile_mode: QuantileMode = "exact",
    ) -> None:
        if method not in {"pixelwise", "superpixel", "scaled", "summed"}:
            raise ValueError(f"unknown method: {method}")
        _check_alpha(alpha)
        candidate_percentiles = tuple(float(p) for p in percentiles)
        if not candidate_percentiles or any(p <= 0 or p >= 100 for p in candidate_percentiles):
            raise ValueError("percentiles must be a non-empty sequence strictly between 0 and 100")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if quantile_mode not in {"exact", "paper"}:
            raise ValueError("quantile_mode must be 'exact' or 'paper'")
        if summed_order not in {"descending", "ascending_absolute"}:
            raise ValueError("summed_order must be 'descending' or 'ascending_absolute'")
        if summed_accumulation not in {"signed", "absolute"}:
            raise ValueError("summed_accumulation must be 'signed' or 'absolute'")
        if summed_include_crossing and summed_accumulation == "signed":
            raise ValueError(
                "summed_include_crossing requires monotone absolute accumulation"
            )
        self.method = method
        self.alpha = float(alpha)
        self.percentiles = candidate_percentiles
        self.rho = rho
        self.baseline = baseline
        self.batch_size = int(batch_size)
        self.summed_include_crossing = bool(summed_include_crossing)
        self.summed_order = summed_order
        self.summed_accumulation = summed_accumulation
        self.quantile_mode = quantile_mode
        self.calibration_: CalibrationResult | None = None

    def _calibration_threshold(self, scores: NDArray[np.floating], alpha: float) -> float:
        """Select the calibration threshold.

        ``paper`` reproduces Appendix I's executable pseudo-code, which calls
        ``np.percentile(max_val, epsilon)``.  ``exact`` follows the finite-sample
        order statistic in the main-text equations.
        """

        if self.quantile_mode == "paper":
            percentile = 100.0 * (1.0 - alpha) if self.method == "summed" else 100.0 * alpha
            return float(np.percentile(scores, percentile))
        return (
            conformal_upper_quantile(scores, alpha)
            if self.method == "summed"
            else conformal_lower_quantile(scores, alpha)
        )

    def _maps(self, attributions: NDArray[np.float64]) -> NDArray[np.float64]:
        return _standardize_per_image(attributions) if self.method == "scaled" else attributions

    def _candidate_masks(
        self,
        maps: NDArray[np.float64],
        percentile: float,
        segmentations: NDArray[np.int64] | None,
    ) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
        thresholds = np.percentile(maps.reshape(len(maps), -1), percentile, axis=1)
        pixel_masks = maps >= thresholds[:, None, None]
        if self.method in {"superpixel", "scaled"}:
            assert segmentations is not None
            return _superpixel_masks(pixel_masks, segmentations, self.rho), thresholds
        return pixel_masks, thresholds

    def _masks_at_thresholds(
        self,
        maps: NDArray[np.floating],
        thresholds: NDArray[np.floating],
        segmentations: NDArray[np.int64] | None,
    ) -> NDArray[np.bool_]:
        pixel_masks = maps >= thresholds[:, None, None]
        if self.method in {"superpixel", "scaled"}:
            assert segmentations is not None
            return _superpixel_masks(pixel_masks, segmentations, self.rho)
        return pixel_masks

    def fit(
        self,
        images: ArrayLike,
        attributions: ArrayLike,
        predict_fn: PredictFn,
        *,
        segmentations: ArrayLike | None = None,
        original_predictions: ArrayLike | None = None,
    ) -> CalibrationResult:
        """Learn the global conformal threshold from a held-out calibration set."""

        x, raw_maps = _validate_images_and_maps(images, attributions)
        if len(x) == 0:
            raise ValueError("calibration set must not be empty")
        maps = self._maps(raw_maps)
        segments = None
        if self.method in {"superpixel", "scaled"}:
            segments = _validate_segmentations(segmentations, len(x), *x.shape[2:])

        original = (
            _predict_batched(predict_fn, x, self.batch_size)
            if original_predictions is None
            else _to_labels(original_predictions)
        )
        if len(original) != len(x):
            raise ValueError("original_predictions has the wrong length")
        if self.method == "summed":
            scores = np.full(len(x), np.inf, dtype=float)
        else:
            scores = np.full(len(x), -np.inf, dtype=float)

        superpixel_activation = None
        if self.method in {"superpixel", "scaled"}:
            assert segments is not None
            superpixel_activation = _superpixel_activation_thresholds(maps, segments, self.rho)

        flat_maps = maps.reshape(len(maps), -1)
        for percentile in self.percentiles:
            thresholds = np.percentile(flat_maps, percentile, axis=1)
            # Stream masked images.  A paper-sized calibration split would
            # otherwise allocate several GB for every one of the 99 candidates.
            for start in range(0, len(x), self.batch_size):
                stop = min(start + self.batch_size, len(x))
                batch_segments = None if segments is None else segments[start:stop]
                if superpixel_activation is not None:
                    assert batch_segments is not None
                    masks = _superpixel_masks_from_activation(
                        superpixel_activation[start:stop],
                        thresholds[start:stop],
                        batch_segments,
                    )
                else:
                    masks = self._masks_at_thresholds(
                        maps[start:stop], thresholds[start:stop], batch_segments
                    )
                masked = _apply_mask(x[start:stop], masks, self.baseline)
                preserved = _predict_batched(predict_fn, masked, self.batch_size) == original[start:stop]
                if self.method == "summed":
                    mass = (
                        np.abs(maps[start:stop]) * masks
                    ).reshape(stop - start, -1).sum(axis=1)
                    scores[start:stop] = np.where(
                        preserved, np.minimum(scores[start:stop], mass), scores[start:stop]
                    )
                else:
                    scores[start:stop] = np.where(
                        preserved,
                        np.maximum(scores[start:stop], thresholds[start:stop]),
                        scores[start:stop],
                    )

        threshold = self._calibration_threshold(scores, self.alpha)
        result = CalibrationResult(
            method=self.method,
            alpha=self.alpha,
            confidence=1.0 - self.alpha,
            threshold=threshold,
            calibration_size=len(x),
            per_image_scores=scores.copy(),
            percentiles=self.percentiles,
            rho=self.rho,
        )
        self.calibration_ = result
        return result

    def recalibrate(self, alpha: float) -> CalibrationResult:
        """Reuse per-image calibration scores at another confidence level.

        Score construction is independent of alpha, so this avoids repeating
        the expensive 99-threshold model evaluation for every table column.
        """

        if self.calibration_ is None:
            raise RuntimeError("fit must be called before recalibrate")
        _check_alpha(alpha)
        scores = self.calibration_.per_image_scores
        threshold = self._calibration_threshold(scores, alpha)
        self.alpha = float(alpha)
        self.calibration_ = CalibrationResult(
            method=self.method,
            alpha=self.alpha,
            confidence=1.0 - self.alpha,
            threshold=threshold,
            calibration_size=len(scores),
            per_image_scores=scores,
            percentiles=self.percentiles,
            rho=self.rho,
        )
        return self.calibration_

    def set_calibration_scores(
        self, scores: ArrayLike, *, alpha: float | None = None
    ) -> CalibrationResult:
        """Restore cached per-image scores without rerunning the classifier."""

        values = np.asarray(scores, dtype=float).reshape(-1)
        if values.size == 0 or np.isnan(values).any():
            raise ValueError("scores must be non-empty and contain no NaNs")
        selected_alpha = self.alpha if alpha is None else float(alpha)
        _check_alpha(selected_alpha)
        # Seed the state, then use one quantile implementation for both restored
        # and freshly fitted scores.
        self.calibration_ = CalibrationResult(
            method=self.method,
            alpha=selected_alpha,
            confidence=1.0 - selected_alpha,
            threshold=0.0,
            calibration_size=len(values),
            per_image_scores=values,
            percentiles=self.percentiles,
            rho=self.rho,
        )
        return self.recalibrate(selected_alpha)

    def masks(
        self,
        attributions: ArrayLike,
        *,
        segmentations: ArrayLike | None = None,
    ) -> NDArray[np.bool_]:
        """Create sufficient-explanation masks using the calibrated threshold."""

        if self.calibration_ is None:
            raise RuntimeError("fit must be called before masks/explain/evaluate")
        raw_maps = _spatial_attributions(attributions)
        maps = self._maps(raw_maps)
        n, height, width = maps.shape
        threshold = self.calibration_.threshold

        if self.method == "summed":
            flat = maps.reshape(n, -1)
            result = np.zeros_like(flat, dtype=bool)
            for i, row in enumerate(flat):
                order = (
                    np.argsort(np.abs(row), kind="stable")
                    if self.summed_order == "ascending_absolute"
                    else np.argsort(-row, kind="stable")
                )
                ordered = row[order]
                cumulative = np.cumsum(
                    ordered if self.summed_accumulation == "signed" else np.abs(ordered)
                )
                keep = cumulative <= threshold
                if self.summed_include_crossing and np.isfinite(threshold):
                    crossing = int(np.searchsorted(cumulative, threshold, side="left"))
                    if crossing < len(keep):
                        keep[crossing] = True
                result[i, order[keep]] = True
            return result.reshape(n, height, width)

        pixel_masks = maps >= threshold
        if self.method in {"superpixel", "scaled"}:
            segments = _validate_segmentations(segmentations, n, height, width)
            return _superpixel_masks(pixel_masks, segments, self.rho)
        return pixel_masks

    def explain(
        self,
        images: ArrayLike,
        attributions: ArrayLike,
        *,
        segmentations: ArrayLike | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """Return baseline-masked images and their binary explanation masks."""

        x, _ = _validate_images_and_maps(images, attributions)
        masks = self.masks(attributions, segmentations=segmentations)
        return _apply_mask(x, masks, self.baseline), masks

    def evaluate(
        self,
        images: ArrayLike,
        attributions: ArrayLike,
        predict_fn: PredictFn,
        *,
        segmentations: ArrayLike | None = None,
        original_predictions: ArrayLike | None = None,
    ) -> EvaluationResult:
        """Measure paper-style fidelity and informational efficiency."""

        x, _ = _validate_images_and_maps(images, attributions)
        masks = self.masks(attributions, segmentations=segmentations)
        original = (
            _predict_batched(predict_fn, x, self.batch_size)
            if original_predictions is None
            else _to_labels(original_predictions)
        )
        if len(original) != len(x):
            raise ValueError("original_predictions has the wrong length")
        masked_parts: list[NDArray[np.int64]] = []
        for start in range(0, len(x), self.batch_size):
            stop = min(start + self.batch_size, len(x))
            masked_batch = _apply_mask(x[start:stop], masks[start:stop], self.baseline)
            masked_parts.append(_predict_batched(predict_fn, masked_batch, self.batch_size))
        masked_predictions = np.concatenate(masked_parts)
        sizes = masks.reshape(len(masks), -1).mean(axis=1)
        return EvaluationResult(
            fidelity=float(np.mean(original == masked_predictions)),
            mean_region_size=float(np.mean(sizes)),
            region_size_std=float(np.std(sizes)),
            per_image_region_size=sizes,
            original_predictions=original,
            masked_predictions=masked_predictions,
        )
