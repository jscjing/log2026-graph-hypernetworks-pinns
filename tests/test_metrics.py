"""Hand-checked tests for manuscript-level scientific metrics."""

from __future__ import annotations

import numpy as np
import pytest

from amortized_pinn.metrics import (
    conditional_success_rate,
    fieldwise_relative_l2,
    oracle_trajectory_metrics,
    spearman_rank_correlation,
)


def test_fieldwise_relative_l2_normalizes_before_equal_weight_mean() -> None:
    reference = np.array([[3.0, 0.0], [4.0, 2.0]], dtype=np.float32)
    prediction = np.array([[0.0, 0.0], [0.0, 3.0]], dtype=np.float32)

    result = fieldwise_relative_l2(prediction, reference)

    assert result.per_field == pytest.approx((1.0, 0.5))
    assert result.mean == pytest.approx(0.75)
    global_ratio = np.linalg.norm(prediction - reference) / np.linalg.norm(reference)
    assert result.mean != pytest.approx(float(global_ratio))


def test_fieldwise_relative_l2_supports_an_explicit_nonfinal_field_axis() -> None:
    reference = np.array([[3.0, 4.0], [0.0, 2.0]])
    prediction = np.array([[0.0, 0.0], [0.0, 3.0]])

    result = fieldwise_relative_l2(prediction, reference, field_axis=0)

    assert result.per_field == pytest.approx((1.0, 0.5))
    assert result.mean == pytest.approx(0.75)


def test_fieldwise_relative_l2_rejects_invalid_data() -> None:
    with pytest.raises(ValueError, match="shapes differ"):
        fieldwise_relative_l2(np.zeros((2, 1)), np.zeros((3, 1)))
    with pytest.raises(ValueError, match="zero L2 norm"):
        fieldwise_relative_l2(np.ones((2, 2)), np.array([[1.0, 0.0], [2.0, 0.0]]))
    with pytest.raises(FloatingPointError, match="prediction"):
        fieldwise_relative_l2(np.array([[np.nan]]), np.array([[1.0]]))
    with pytest.raises(TypeError, match="real numeric"):
        fieldwise_relative_l2(np.array([["bad"]]), np.array([["data"]]))
    with pytest.raises(ValueError, match="field_axis"):
        fieldwise_relative_l2(np.ones((2, 1)), np.ones((2, 1)), field_axis=2)


def test_oracle_trajectory_uses_earliest_best_and_first_threshold_hit() -> None:
    result = oracle_trajectory_metrics(
        [0.8, 0.2, 0.09, 0.05, 0.05, 0.2],
        threshold=0.1,
        steps=[0, 200, 400, 600, 800, 1000],
    )

    assert result.init == pytest.approx(0.8)
    assert result.best == pytest.approx(0.05)
    assert result.best_step == 600
    assert result.n_tau == 400
    assert result.hit is True
    assert result.threshold == pytest.approx(0.1)


def test_oracle_trajectory_records_a_miss_and_validates_inputs() -> None:
    result = oracle_trajectory_metrics([0.8, 0.4, 0.2], threshold=0.1)
    assert result.n_tau is None
    assert result.hit is False
    assert result.best_step == 2

    with pytest.raises(ValueError, match="n_reports"):
        oracle_trajectory_metrics([], threshold=0.1)
    with pytest.raises(ValueError, match="non-negative"):
        oracle_trajectory_metrics([0.2, -0.1], threshold=0.1)
    with pytest.raises(FloatingPointError, match="errors"):
        oracle_trajectory_metrics([0.2, np.inf], threshold=0.1)
    with pytest.raises(ValueError, match="finite and positive"):
        oracle_trajectory_metrics([0.2], threshold=0.0)
    with pytest.raises(ValueError, match="strictly increasing"):
        oracle_trajectory_metrics([0.2, 0.1], threshold=0.1, steps=[0, 0])
    with pytest.raises(TypeError, match="integers"):
        oracle_trajectory_metrics([0.2, 0.1], threshold=0.1, steps=[0.0, 1.0])


def test_spearman_with_ties_matches_hand_calculation() -> None:
    # Average ranks are x=(1,2.5,2.5,4), y=(4,1.5,1.5,3), giving -1/3.
    correlation = spearman_rank_correlation([1.0, 2.0, 2.0, 4.0], [4.0, 1.0, 1.0, 2.0])
    assert correlation == pytest.approx(-1.0 / 3.0)


def test_spearman_rejects_undefined_or_malformed_inputs() -> None:
    with pytest.raises(ValueError, match="constant-ranked"):
        spearman_rank_correlation([1.0, 1.0, 1.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="shapes differ"):
        spearman_rank_correlation([1.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="at least two"):
        spearman_rank_correlation([1.0], [1.0])
    with pytest.raises(FloatingPointError, match="x"):
        spearman_rank_correlation([1.0, np.nan], [1.0, 2.0])


def test_conditional_success_reports_numerator_denominator_and_rate() -> None:
    outcomes = [0.05, 0.20, 0.10, 0.30]
    initialization = [0.20, 0.40, 0.70, 0.80]

    near = conditional_success_rate(
        outcomes,
        initialization,
        success_threshold=0.1,
        condition_threshold=0.5,
        condition_relation="below",
    )
    far = conditional_success_rate(
        outcomes,
        initialization,
        success_threshold=0.1,
        condition_threshold=0.5,
        condition_relation="at_or_above",
    )

    assert (near.numerator, near.denominator, near.rate) == (1, 2, 0.5)
    assert (far.numerator, far.denominator, far.rate) == (1, 2, 0.5)


def test_conditional_success_validates_thresholds_shapes_and_empty_groups() -> None:
    with pytest.raises(ValueError, match="shapes differ"):
        conditional_success_rate([0.1], [0.2, 0.3], success_threshold=0.1, condition_threshold=0.5)
    with pytest.raises(ValueError, match="non-negative"):
        conditional_success_rate([-0.1], [0.2], success_threshold=0.1, condition_threshold=0.5)
    with pytest.raises(ValueError, match="finite and positive"):
        conditional_success_rate([0.1], [0.2], success_threshold=np.inf, condition_threshold=0.5)
    with pytest.raises(ValueError, match="No samples"):
        conditional_success_rate([0.1], [0.8], success_threshold=0.1, condition_threshold=0.5)
    with pytest.raises(ValueError, match="condition_relation"):
        conditional_success_rate(
            [0.1],
            [0.2],
            success_threshold=0.1,
            condition_threshold=0.5,
            condition_relation="invalid",  # type: ignore[arg-type]
        )
