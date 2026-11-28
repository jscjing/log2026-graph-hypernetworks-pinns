"""Numerical and cache tests for the deterministic clean-room CCP reference."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy", reason="the CCP finite-volume reference requires SciPy")

from amortized_pinn.ccp_cleanroom_protocols import (  # noqa: E402
    CCPPhysicalConstants,
    ccp_primary_instances,
)
from amortized_pinn.ccp_cleanroom_reference import (  # noqa: E402
    CCP_REFERENCE_PERIODIC_RELATIVE_L2_TOLERANCE,
    CCP_REFERENCE_TIMESTEP_RELATIVE_L2_TOLERANCE,
    CCPReferenceConfig,
    CCPReferenceScreenError,
    build_ccp_reference_bank,
    ccp_bernoulli,
    ccp_field_relative_l2,
    ccp_reference_cache_key,
    ccp_reference_diagnostics,
    load_ccp_reference_cache,
    solve_ccp_reference,
    solve_or_load_ccp_reference,
    validate_ccp_reference,
    write_ccp_reference_cache,
)


def _small_config(*, capture_previous_period: bool = False) -> CCPReferenceConfig:
    """Return an intentionally reduced test-only discretization."""

    return CCPReferenceConfig(
        n_cells=8,
        steps_per_period=8,
        gummel_sweeps=3,
        periods=2,
        saved_time_levels=4,
        capture_previous_period=capture_previous_period,
    )


def test_full_config_and_refined_time_bind_exact_recovered_counts() -> None:
    """The production constructor exposes no ambiguity in grid or cycle counts."""

    config = CCPReferenceConfig.full_scale(capture_previous_period=True)
    assert (config.n_cells, config.n_nodes) == (200, 201)
    assert (config.steps_per_period, config.saved_time_levels, config.save_stride) == (
        2_000,
        200,
        10,
    )
    assert (config.gummel_sweeps, config.periods) == (3, 40)
    assert config.capture_previous_period
    assert len(config.canonical_sha256) == 64

    refined = config.refined_time()
    assert refined.steps_per_period == 4_000
    assert refined.saved_time_levels == 200
    assert refined.save_stride == 20
    assert not refined.capture_previous_period
    assert CCP_REFERENCE_PERIODIC_RELATIVE_L2_TOLERANCE == 1.0e-10
    assert CCP_REFERENCE_TIMESTEP_RELATIVE_L2_TOLERANCE == 2.0e-4


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_cells": 3},
        {"steps_per_period": 0},
        {"steps_per_period": 10, "saved_time_levels": 4},
        {"steps_per_period": 4, "saved_time_levels": 8},
        {"periods": 1, "capture_previous_period": True},
    ],
)
def test_config_rejects_invalid_grid_and_capture_contracts(kwargs: dict[str, object]) -> None:
    """Malformed finite-volume configurations fail before allocating arrays."""

    with pytest.raises(ValueError):
        CCPReferenceConfig(**kwargs)  # type: ignore[arg-type]


def test_bernoulli_function_is_stable_and_obeys_flux_identity() -> None:
    """The fitted-flux kernel is accurate at zero and consistent away from it."""

    values = np.array([-2.0, -1.0e-12, 0.0, 1.0e-12, 2.0])
    result = ccp_bernoulli(values)
    assert result.dtype == np.float64
    assert result[2] == 1.0
    np.testing.assert_allclose(result[1:4], 1.0 - values[1:4] / 2.0, atol=1.0e-15)
    np.testing.assert_allclose(
        result - ccp_bernoulli(-values),
        -values,
        rtol=2.0e-15,
        atol=2.0e-15,
    )


def test_reduced_solver_has_boundaries_dtypes_and_deterministic_hash() -> None:
    """A small solve exercises the same SG/Gummel path without building the bank."""

    instance = ccp_primary_instances()[0]
    config = _small_config(capture_previous_period=True)
    first = solve_ccp_reference(instance, config=config, apply_validity_screen=False)
    second = solve_ccp_reference(instance, config=config, apply_validity_screen=False)

    assert first.xi.shape == (9,)
    assert first.xi.dtype == np.float64
    assert first.tau.shape == (4,)
    assert first.tau.dtype == np.float64
    assert first.fields.shape == (4, 9, 2)
    assert first.fields.dtype == np.float32
    assert first.previous_period_fields is not None
    assert first.previous_period_fields.dtype == np.float32
    np.testing.assert_array_equal(first.tau, np.array([0.0, 0.25, 0.5, 0.75]))
    np.testing.assert_array_equal(first.fields, second.fields)
    np.testing.assert_array_equal(first.previous_period_fields, second.previous_period_fields)
    assert first.solution_sha256 == second.solution_sha256
    assert not first.xi.flags.writeable
    assert not first.tau.flags.writeable
    assert not first.fields.flags.writeable
    assert not first.previous_period_fields.flags.writeable
    np.testing.assert_array_equal(first.density[:, 0], 0.0)
    np.testing.assert_array_equal(first.density[:, -1], 0.0)
    np.testing.assert_allclose(first.potential[:, 0], 0.0, rtol=0.0, atol=1.0e-7)
    np.testing.assert_allclose(
        first.potential[:, -1],
        np.sin(2.0 * np.pi * first.tau),
        rtol=0.0,
        atol=4.0e-6,
    )
    assert not first.density.flags.writeable
    assert not first.potential.flags.writeable


def test_reduced_solution_fails_recovered_screen_without_silent_omission() -> None:
    """The validity gate raises explicitly while diagnostics remain inspectable."""

    instance = ccp_primary_instances()[0]
    unscreened = solve_ccp_reference(
        instance,
        config=_small_config(),
        apply_validity_screen=False,
    )
    assert not unscreened.diagnostics.valid
    assert "bulk mean density below 0.7" in unscreened.diagnostics.failure_reasons
    with pytest.raises(CCPReferenceScreenError, match="bulk mean density"):
        solve_ccp_reference(instance, config=_small_config(), apply_validity_screen=True)


def test_diagnostics_and_relative_l2_are_fieldwise() -> None:
    """Screen and comparison reducers retain separate N/Phi semantics."""

    fields = np.zeros((4, 9, 2), dtype=np.float32)
    fields[:, :, 0] = 1.0
    fields[:, 0, 0] = fields[:, -1, 0] = 0.0
    fields[:, -1, 1] = np.array([0.0, 1.0, 0.0, -1.0])
    diagnostics = ccp_reference_diagnostics(fields)
    assert diagnostics.valid
    assert diagnostics.bulk_mean_density == 1.0
    assert diagnostics.maximum_absolute_potential == 1.0

    estimate = fields.copy()
    estimate[:, :, 0] *= 1.1
    estimate[:, :, 1] *= 0.8
    errors = ccp_field_relative_l2(estimate, fields)
    assert errors[0] == pytest.approx(0.1, rel=2.0e-6)
    assert errors[1] == pytest.approx(0.2, rel=2.0e-6)


def test_cache_is_atomic_hash_validated_and_never_overwritten(tmp_path: Path) -> None:
    """Content-addressed cache reuse cannot silently replace scientific data."""

    instance = ccp_primary_instances()[0]
    config = _small_config()
    solution = solve_ccp_reference(instance, config=config, apply_validity_screen=False)
    path = write_ccp_reference_cache(solution, tmp_path)
    assert path.name == f"{ccp_reference_cache_key(instance, config)}.npz"
    original_bytes = path.read_bytes()

    reused = write_ccp_reference_cache(solution, tmp_path)
    assert reused == path
    assert path.read_bytes() == original_bytes
    loaded = load_ccp_reference_cache(
        path,
        expected_instance=instance,
        expected_config=config,
    )
    np.testing.assert_array_equal(loaded.fields, solution.fields)
    assert loaded.solution_sha256 == solution.solution_sha256

    cached, cached_path, cache_hit = solve_or_load_ccp_reference(
        instance,
        config=config,
        cache_directory=tmp_path,
        apply_validity_screen=False,
    )
    assert cache_hit and cached_path == path
    assert cached.solution_sha256 == solution.solution_sha256


def test_cache_rejects_malformed_metadata_without_repairing_file(tmp_path: Path) -> None:
    """A corrupted entry is surfaced, never regenerated over the same path."""

    instance = ccp_primary_instances()[0]
    config = _small_config()
    path = tmp_path / f"{ccp_reference_cache_key(instance, config)}.npz"
    path.write_text(json.dumps({"not": "an npz"}), encoding="utf-8")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="invalid CCP reference cache"):
        solve_or_load_ccp_reference(
            instance,
            config=config,
            cache_directory=tmp_path,
            apply_validity_screen=False,
        )
    assert path.read_bytes() == before


def test_reduced_primary_bank_and_refinement_validation_support() -> None:
    """Both primary cells can pass through bank assembly and the two validation paths."""

    instances = ccp_primary_instances()
    config = _small_config()
    bank = build_ccp_reference_bank(
        instances,
        config=config,
        apply_validity_screen=False,
        require_primary_cells=True,
    )
    assert bank.cell_indices.tolist() == [5, 6]
    assert bank.controls.tolist() == [[200.0, 2.0e20], [200.0, 3.5e20]]
    assert bank.fields.shape == (2, 4, 9, 2)
    assert len(bank.bank_sha256) == 64
    assert not bank.fields.flags.writeable
    assert not bank.solution_for_cell(5).flags.writeable

    validation = validate_ccp_reference(
        instances[0],
        config=config,
        periodic_tolerance=100.0,
        timestep_tolerance=100.0,
    )
    assert len(validation.periodic_field_relative_l2) == 2
    assert len(validation.timestep_field_relative_l2) == 2
    assert all(np.isfinite(validation.periodic_field_relative_l2))
    assert all(np.isfinite(validation.timestep_field_relative_l2))
    assert validation.passed

    frozen_gate = validate_ccp_reference(instances[0], config=config)
    assert frozen_gate.periodic_tolerance == CCP_REFERENCE_PERIODIC_RELATIVE_L2_TOLERANCE
    assert frozen_gate.timestep_tolerance == CCP_REFERENCE_TIMESTEP_RELATIVE_L2_TOLERANCE
    assert not frozen_gate.passed  # The deliberately tiny smoke grid is not evidence-grade.


def test_reference_rejects_nonfrozen_physical_constants() -> None:
    """Cache identities cannot alias solutions generated from altered physics."""

    altered = CCPPhysicalConstants(domain_length_m=0.03)
    with pytest.raises(ValueError, match="frozen recovered constants"):
        solve_ccp_reference(
            ccp_primary_instances()[0],
            config=_small_config(),
            constants=altered,
            apply_validity_screen=False,
        )
