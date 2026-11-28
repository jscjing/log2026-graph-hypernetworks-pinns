"""Auditable metrics used by the manuscript's deployment analyses.

All public functions accept NumPy-compatible, real-valued array-like inputs and
accumulate in ``float64``.  They return Python scalars or immutable records so
that experiment writers can serialize results without preserving NumPy scalar
types.  Non-finite values are rejected rather than silently omitted.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

ConditionRelation = Literal["below", "at_or_above"]


@dataclass(frozen=True, slots=True)
class FieldwiseRelativeL2:
    """Relative-L2 values for each field and their equal-weight mean.

    ``per_field`` follows the field order of the input array. ``mean`` gives
    every field one vote, irrespective of its reference norm or number of
    components.
    """

    per_field: tuple[float, ...]
    mean: float


@dataclass(frozen=True, slots=True)
class OracleTrajectoryMetrics:
    """Oracle diagnostics for one ordered deployment error trajectory.

    ``best_step`` is the earliest step attaining ``best``. ``n_tau`` is the
    earliest reported optimizer step whose error is at most the threshold, or
    ``None`` when the trajectory never hits it.
    """

    init: float
    best: float
    best_step: int
    n_tau: int | None
    hit: bool
    threshold: float


@dataclass(frozen=True, slots=True)
class ConditionalSuccess:
    """A conditional success rate with its auditable integer counts."""

    numerator: int
    denominator: int
    rate: float


def fieldwise_relative_l2(
    prediction: ArrayLike,
    reference: ArrayLike,
    *,
    field_axis: int = -1,
) -> FieldwiseRelativeL2:
    """Compute relative L2 independently per field, then average equally.

    Parameters
    ----------
    prediction, reference:
        Real numeric arrays with identical shape. Any number of sample axes is
        allowed, but one axis must enumerate fields. Inputs are converted to
        NumPy ``float64`` before norms are accumulated.
    field_axis:
        Axis containing fields. The default expects ``[..., n_fields]``. A
        scalar field should therefore retain a singleton final field dimension.

    Returns
    -------
    FieldwiseRelativeL2
        Per-field ``||prediction-reference||_2 / ||reference||_2`` followed by
        their arithmetic mean. This is intentionally not one global ratio.

    Raises
    ------
    ValueError
        If shapes differ, an axis is invalid, an input is empty, or a reference
        field has zero norm.
    TypeError
        If an input is not real numeric data.
    FloatingPointError
        If an input or computed metric contains NaN or infinity.
    """

    predicted = _as_real_float64(prediction, "prediction")
    expected = _as_real_float64(reference, "reference")
    if predicted.shape != expected.shape:
        raise ValueError(
            f"prediction and reference shapes differ: {predicted.shape} != {expected.shape}"
        )
    if predicted.ndim == 0 or predicted.size == 0:
        raise ValueError("prediction and reference must be non-empty arrays with a field axis")
    axis = _normalize_axis(field_axis, predicted.ndim)
    predicted_by_field = np.moveaxis(predicted, axis, -1).reshape(-1, predicted.shape[axis])
    expected_by_field = np.moveaxis(expected, axis, -1).reshape(-1, expected.shape[axis])
    denominators = np.linalg.norm(expected_by_field, axis=0)
    zero_fields = np.flatnonzero(denominators == 0.0)
    if zero_fields.size:
        listed = ", ".join(str(int(index)) for index in zero_fields)
        raise ValueError(f"reference field(s) {listed} have zero L2 norm")
    numerators = np.linalg.norm(predicted_by_field - expected_by_field, axis=0)
    values = numerators / denominators
    _require_finite_array(values, "fieldwise relative L2")
    per_field = tuple(float(value) for value in values)
    return FieldwiseRelativeL2(per_field=per_field, mean=float(np.mean(values)))


def oracle_trajectory_metrics(
    errors: ArrayLike,
    *,
    threshold: float,
    steps: ArrayLike | None = None,
) -> OracleTrajectoryMetrics:
    """Summarize an ordered relative-L2 trajectory using oracle diagnostics.

    ``errors`` must have shape ``[n_reports]`` and contain non-negative relative
    errors. ``steps`` must contain the corresponding non-negative, strictly
    increasing integer optimizer steps; when omitted it defaults to
    ``0, ..., n_reports-1``. Comparisons to ``threshold`` are inclusive.
    """

    values = _as_real_float64(errors, "errors")
    if values.ndim != 1 or values.size == 0:
        raise ValueError("errors must have shape [n_reports] with n_reports > 0")
    if np.any(values < 0.0):
        raise ValueError("relative-L2 errors must be non-negative")
    tau = _positive_finite_threshold(threshold, "threshold")
    report_steps = _trajectory_steps(steps, values.size)
    best_index = int(np.argmin(values))
    hit_indices = np.flatnonzero(values <= tau)
    hit = bool(hit_indices.size)
    first_hit_step = int(report_steps[int(hit_indices[0])]) if hit else None
    return OracleTrajectoryMetrics(
        init=float(values[0]),
        best=float(values[best_index]),
        best_step=int(report_steps[best_index]),
        n_tau=first_hit_step,
        hit=hit,
        threshold=tau,
    )


def spearman_rank_correlation(x: ArrayLike, y: ArrayLike) -> float:
    """Compute Spearman correlation with average ranks for exact ties.

    Inputs must be finite one-dimensional real arrays of equal length at least
    two. The implementation uses the Pearson correlation of one-based average
    ranks and has no SciPy dependency. A constant-ranked input is undefined and
    raises rather than returning NaN.
    """

    left = _as_real_float64(x, "x")
    right = _as_real_float64(y, "y")
    if left.ndim != 1 or right.ndim != 1:
        raise ValueError("x and y must both have shape [n_samples]")
    if left.shape != right.shape:
        raise ValueError(f"x and y shapes differ: {left.shape} != {right.shape}")
    if left.size < 2:
        raise ValueError("Spearman correlation requires at least two samples")
    left_ranks = _average_ranks(left)
    right_ranks = _average_ranks(right)
    left_centered = left_ranks - np.mean(left_ranks)
    right_centered = right_ranks - np.mean(right_ranks)
    left_energy = float(np.dot(left_centered, left_centered))
    right_energy = float(np.dot(right_centered, right_centered))
    if left_energy == 0.0 or right_energy == 0.0:
        raise ValueError("Spearman correlation is undefined for a constant-ranked input")
    correlation = float(np.dot(left_centered, right_centered) / np.sqrt(left_energy * right_energy))
    if not isfinite(correlation):
        raise FloatingPointError("Spearman correlation is not finite")
    return float(np.clip(correlation, -1.0, 1.0))


def conditional_success_rate(
    outcomes: ArrayLike,
    conditioning_values: ArrayLike,
    *,
    success_threshold: float,
    condition_threshold: float,
    condition_relation: ConditionRelation = "below",
) -> ConditionalSuccess:
    """Compute a thresholded conditional success rate and retain its denominator.

    ``outcomes`` and ``conditioning_values`` must have shape ``[n_samples]`` and
    contain non-negative finite values. Success means
    ``outcome <= success_threshold``. ``condition_relation='below'`` selects
    ``conditioning_value < condition_threshold``; ``'at_or_above'`` selects the
    complementary ``>=`` group. Both thresholds must be finite and positive.
    An empty conditioned group raises instead of producing an undefined rate.
    """

    result_values = _as_real_float64(outcomes, "outcomes")
    condition_values = _as_real_float64(conditioning_values, "conditioning_values")
    if result_values.ndim != 1 or condition_values.ndim != 1:
        raise ValueError("outcomes and conditioning_values must have shape [n_samples]")
    if result_values.shape != condition_values.shape:
        raise ValueError(
            "outcomes and conditioning_values shapes differ: "
            f"{result_values.shape} != {condition_values.shape}"
        )
    if result_values.size == 0:
        raise ValueError("conditional success requires at least one sample")
    if np.any(result_values < 0.0) or np.any(condition_values < 0.0):
        raise ValueError("outcomes and conditioning_values must be non-negative")
    success_tau = _positive_finite_threshold(success_threshold, "success_threshold")
    condition_tau = _positive_finite_threshold(condition_threshold, "condition_threshold")
    if condition_relation == "below":
        conditioned = condition_values < condition_tau
    elif condition_relation == "at_or_above":
        conditioned = condition_values >= condition_tau
    else:
        raise ValueError("condition_relation must be 'below' or 'at_or_above'")
    denominator = int(np.count_nonzero(conditioned))
    if denominator == 0:
        raise ValueError("No samples satisfy the requested condition")
    succeeded = result_values <= success_tau
    numerator = int(np.count_nonzero(succeeded & conditioned))
    return ConditionalSuccess(
        numerator=numerator,
        denominator=denominator,
        rate=numerator / denominator,
    )


def _as_real_float64(value: ArrayLike, name: str) -> NDArray[np.float64]:
    """Convert real numeric data to float64 and reject non-finite values."""

    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.complexfloating):
        raise TypeError(f"{name} must contain real numeric values")
    converted = np.asarray(array, dtype=np.float64)
    _require_finite_array(converted, name)
    return converted


def _require_finite_array(value: NDArray[np.float64], name: str) -> None:
    """Raise when an array contains NaN or infinity."""

    if not np.isfinite(value).all():
        raise FloatingPointError(f"{name} contains NaN or infinity")


def _normalize_axis(axis: int, ndim: int) -> int:
    """Normalize one possibly negative axis without private NumPy helpers."""

    if not isinstance(axis, int) or isinstance(axis, bool):
        raise TypeError("field_axis must be an integer")
    normalized = axis + ndim if axis < 0 else axis
    if normalized < 0 or normalized >= ndim:
        raise ValueError(f"field_axis {axis} is invalid for an array with {ndim} dimensions")
    return normalized


def _positive_finite_threshold(value: float, name: str) -> float:
    """Validate one positive finite scalar threshold."""

    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real scalar")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a real scalar") from exc
    if not isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _trajectory_steps(steps: ArrayLike | None, size: int) -> NDArray[np.int64]:
    """Return validated non-negative, strictly increasing report steps."""

    if steps is None:
        return np.arange(size, dtype=np.int64)
    values = np.asarray(steps)
    if values.ndim != 1 or values.shape[0] != size:
        raise ValueError(f"steps must have shape [{size}]")
    if not np.issubdtype(values.dtype, np.integer) or np.issubdtype(values.dtype, np.bool_):
        raise TypeError("steps must contain integers")
    converted = np.asarray(values, dtype=np.int64)
    if np.any(converted < 0):
        raise ValueError("steps must be non-negative")
    if converted.size > 1 and np.any(np.diff(converted) <= 0):
        raise ValueError("steps must be strictly increasing")
    return converted


def _average_ranks(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return one-based average ranks, assigning equal values the same rank."""

    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        stop = start + 1
        while stop < values.size and sorted_values[stop] == sorted_values[start]:
            stop += 1
        average_rank = 0.5 * ((start + 1) + stop)
        ranks[order[start:stop]] = average_rank
        start = stop
    return ranks
