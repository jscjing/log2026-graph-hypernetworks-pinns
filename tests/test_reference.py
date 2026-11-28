"""Analytic and resolution-convergence tests for the CDR reference solver."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy", reason="optional CDR reference solver requires SciPy")

from amortized_pinn.reference import (  # noqa: E402
    CDRReferenceConfig,
    fourier_wavenumbers,
    periodic_grid,
    relative_l2_error,
    solve_cdr_reference,
)


def test_periodic_grid_excludes_duplicate_endpoint_and_has_fourier_order() -> None:
    config = CDRReferenceConfig(n_modes=16, x_start=-0.5, x_stop=1.5)
    grid = periodic_grid(config)
    assert grid.shape == (16,)
    assert grid.dtype == np.float64
    assert grid[0] == -0.5
    assert grid[-1] < 1.5
    assert np.allclose(np.diff(grid), 2.0 / 16.0, rtol=0.0, atol=1e-15)
    wave_numbers = fourier_wavenumbers(config)
    assert wave_numbers.shape == (16,)
    assert wave_numbers[0] == 0.0


def test_pure_advection_matches_analytic_periodic_translation() -> None:
    speed = 1.7
    final_time = 0.3
    config = CDRReferenceConfig(
        n_modes=48,
        relative_tolerance=2.0e-10,
        absolute_tolerance=2.0e-12,
        maximum_step=0.02,
    )

    def initial(x: np.ndarray) -> np.ndarray:
        return 0.4 + 0.2 * np.sin(2.0 * np.pi * x) + 0.1 * np.cos(6.0 * np.pi * x)

    solution = solve_cdr_reference(
        initial,
        np.array([0.0, final_time]),
        advection=speed,
        config=config,
    )
    translated = initial(np.mod(solution.x - speed * final_time, 1.0))
    assert solution.u.shape == (2, 48)
    assert solution.u.dtype == np.float64
    assert relative_l2_error(solution.u[-1], translated) < 2.0e-8


def test_pure_diffusion_matches_single_fourier_mode_decay() -> None:
    diffusion = 0.04
    mode = 3
    final_time = 0.2
    config = CDRReferenceConfig(
        n_modes=40,
        relative_tolerance=2.0e-10,
        absolute_tolerance=2.0e-12,
    )

    def initial(x: np.ndarray) -> np.ndarray:
        return 0.5 + 0.25 * np.cos(2.0 * np.pi * mode * x)

    solution = solve_cdr_reference(
        initial,
        [0.0, final_time],
        diffusion=diffusion,
        config=config,
    )
    decay = np.exp(-diffusion * (2.0 * np.pi * mode) ** 2 * final_time)
    analytic = 0.5 + 0.25 * decay * np.cos(2.0 * np.pi * mode * solution.x)
    assert relative_l2_error(solution.u[-1], analytic) < 2.0e-8


def test_recovered_card_defaults_validate_manuscript_initial_condition() -> None:
    """Submitted CDR tolerances preserve translation and modal-decay checks."""

    config = CDRReferenceConfig()
    times = np.linspace(0.0, 1.0, 101, dtype=np.float64)

    def initial(x: np.ndarray) -> np.ndarray:
        two_pi_x = 2.0 * np.pi * x
        return (
            0.5
            + 0.20 * np.sin(two_pi_x)
            + 0.10 * np.sin(2.0 * two_pi_x + 0.7)
            + 0.05 * np.cos(3.0 * two_pi_x)
        )

    advection = 2.0
    translated = solve_cdr_reference(initial, times, advection=advection, config=config)
    expected_translation = initial(np.mod(translated.x - advection, 1.0))
    assert relative_l2_error(translated.u[-1], expected_translation) < 1.0e-6

    diffusion = 0.03
    diffused = solve_cdr_reference(initial, times, diffusion=diffusion, config=config)
    x = diffused.x
    expected_diffusion = (
        0.5
        + 0.20 * np.exp(-diffusion * (2.0 * np.pi) ** 2) * np.sin(2.0 * np.pi * x)
        + 0.10 * np.exp(-diffusion * (4.0 * np.pi) ** 2) * np.sin(4.0 * np.pi * x + 0.7)
        + 0.05 * np.exp(-diffusion * (6.0 * np.pi) ** 2) * np.cos(6.0 * np.pi * x)
    )
    assert relative_l2_error(diffused.u[-1], expected_diffusion) < 2.0e-8


def test_nonlinear_cdr_refines_toward_nested_fine_grid_solution() -> None:
    """Doubling modes must reduce error for a deliberately under-resolved case."""

    def initial(x: np.ndarray) -> np.ndarray:
        return 0.5 + 0.19 * np.sin(10.0 * np.pi * x) + 0.06 * np.cos(14.0 * np.pi * x)

    def solve(n_modes: int) -> np.ndarray:
        config = CDRReferenceConfig(
            n_modes=n_modes,
            relative_tolerance=5.0e-9,
            absolute_tolerance=5.0e-11,
            maximum_step=0.01,
        )
        return solve_cdr_reference(
            initial,
            [0.0, 0.25],
            advection=1.1,
            diffusion=5.0e-4,
            reaction=4.0,
            config=config,
        ).u[-1]

    coarse = solve(16)
    medium = solve(32)
    fine = solve(64)
    # Endpoint-excluded power-of-two grids are nested: every fourth/every second
    # fine-grid point aligns exactly with the 16/32 point grids.
    coarse_error = relative_l2_error(coarse, fine[::4])
    medium_error = relative_l2_error(medium, fine[::2])
    assert medium_error < 0.35 * coarse_error
    assert medium_error < 6.0e-4


def test_solver_rejects_nonfinite_or_inconsistent_inputs() -> None:
    config = CDRReferenceConfig(n_modes=8)
    with pytest.raises(ValueError, match="strictly increasing"):
        solve_cdr_reference(np.ones(8), [0.0, 0.0], advection=1.0, config=config)
    invalid = np.ones(8)
    invalid[2] = np.nan
    with pytest.raises(FloatingPointError, match="initial condition"):
        solve_cdr_reference(invalid, [0.0, 0.1], advection=1.0, config=config)
    with pytest.raises(ValueError, match="At least one"):
        solve_cdr_reference(np.ones(8), [0.0, 0.1], config=config)
