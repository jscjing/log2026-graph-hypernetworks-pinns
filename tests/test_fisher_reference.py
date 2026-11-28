"""Numerical validation for the clean-room Fisher--KPP reference solver."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("scipy", reason="Fisher reference validation requires SciPy")

from amortized_pinn.families import FisherKPPCoefficients  # noqa: E402
from amortized_pinn.fisher_reference import (  # noqa: E402
    FisherReferenceConfig,
    fisher_periodic_grid,
    solve_fisher_reference,
)


def _config(n_modes: int, t_stop: float) -> FisherReferenceConfig:
    return FisherReferenceConfig(
        n_modes=n_modes,
        x_start=0.0,
        x_stop=1.0,
        t_start=0.0,
        t_stop=t_stop,
        relative_tolerance=2.0e-10,
        absolute_tolerance=2.0e-12,
        maximum_step=0.01,
    )


def _relative_error(estimate: np.ndarray, reference: np.ndarray) -> float:
    return float(np.linalg.norm(estimate - reference) / np.linalg.norm(reference))


def test_initial_state_is_preserved_and_solution_hash_is_deterministic() -> None:
    config = _config(24, 0.03)
    coefficients = FisherKPPCoefficients(
        epsilon_u=0.01,
        advection_u=0.2,
        reaction_u=0.4,
        epsilon_v=0.02,
        advection_v=-0.1,
        reaction_v=0.7,
        coupling_v_to_u=0.1,
        coupling_u_to_v=0.2,
    )

    def initial(x: np.ndarray) -> np.ndarray:
        return np.column_stack(
            (
                0.35 + 0.08 * np.cos(2.0 * np.pi * x),
                0.55 + 0.06 * np.sin(4.0 * np.pi * x),
            )
        )

    first = solve_fisher_reference(
        coefficients,
        initial,
        [0.0, 0.01, 0.03],
        config=config,
    )
    second = solve_fisher_reference(
        coefficients,
        initial,
        [0.0, 0.01, 0.03],
        config=config,
    )

    assert first.fields.shape == (3, 24, 2)
    assert first.fields.dtype == np.float64
    assert first.x[-1] < config.x_stop
    np.testing.assert_array_equal(first.fields[0], initial(first.x))
    np.testing.assert_array_equal(first.fields, second.fields)
    assert first.solution_sha256 == second.solution_sha256
    assert len(first.solution_sha256) == 64


def test_uncoupled_fourier_modes_match_advection_diffusion_solution() -> None:
    final_time = 0.18
    config = _config(48, final_time)
    coefficients = FisherKPPCoefficients(
        epsilon_u=0.035,
        advection_u=1.1,
        reaction_u=0.0,
        epsilon_v=0.012,
        advection_v=-0.6,
        reaction_v=0.0,
        coupling_v_to_u=0.0,
        coupling_u_to_v=None,
    )
    x = fisher_periodic_grid(config)
    initial = np.column_stack(
        (
            0.4 + 0.2 * np.cos(4.0 * np.pi * x),
            0.5 + 0.15 * np.sin(6.0 * np.pi * x),
        )
    )

    solution = solve_fisher_reference(
        coefficients,
        initial,
        [0.0, final_time],
        config=config,
    )
    u_wave = 4.0 * np.pi
    v_wave = 6.0 * np.pi
    expected = np.column_stack(
        (
            0.4
            + 0.2
            * np.exp(-coefficients.epsilon_u * u_wave**2 * final_time)
            * np.cos(u_wave * (solution.x - coefficients.advection_u * final_time)),
            0.5
            + 0.15
            * np.exp(-coefficients.epsilon_v * v_wave**2 * final_time)
            * np.sin(v_wave * (solution.x - coefficients.advection_v * final_time)),
        )
    )

    assert _relative_error(solution.fields[-1], expected) < 3.0e-8


def test_swapping_fields_and_coefficients_swaps_the_solution() -> None:
    config = _config(32, 0.08)
    coefficients = FisherKPPCoefficients(
        epsilon_u=0.009,
        advection_u=0.45,
        reaction_u=1.2,
        epsilon_v=0.017,
        advection_v=-0.25,
        reaction_v=0.8,
        coupling_v_to_u=0.35,
        coupling_u_to_v=0.55,
    )
    swapped_coefficients = FisherKPPCoefficients(
        epsilon_u=coefficients.epsilon_v,
        advection_u=coefficients.advection_v,
        reaction_u=coefficients.reaction_v,
        epsilon_v=coefficients.epsilon_u,
        advection_v=coefficients.advection_u,
        reaction_v=coefficients.reaction_u,
        coupling_v_to_u=coefficients.coupling_u_to_v,
        coupling_u_to_v=coefficients.coupling_v_to_u,
    )

    def initial(x: np.ndarray) -> np.ndarray:
        return np.column_stack(
            (
                0.25 + 0.09 * np.cos(2.0 * np.pi * x),
                0.62 + 0.07 * np.sin(4.0 * np.pi * x),
            )
        )

    times = np.linspace(0.0, config.t_stop, 5)
    original = solve_fisher_reference(coefficients, initial, times, config=config)
    swapped = solve_fisher_reference(
        swapped_coefficients,
        lambda x: initial(x)[:, ::-1],
        times,
        config=config,
    )

    np.testing.assert_allclose(swapped.fields, original.fields[:, :, ::-1], rtol=2e-9, atol=2e-10)


def test_nonlinear_solution_is_stable_under_64_to_128_mode_refinement() -> None:
    coefficients = FisherKPPCoefficients(
        epsilon_u=0.006,
        advection_u=0.7,
        reaction_u=2.1,
        epsilon_v=0.011,
        advection_v=-0.35,
        reaction_v=1.6,
        coupling_v_to_u=0.4,
        coupling_u_to_v=0.25,
    )

    def initial(x: np.ndarray) -> np.ndarray:
        return np.column_stack(
            (
                0.3 + 0.12 * np.cos(6.0 * np.pi * x) + 0.03 * np.sin(10.0 * np.pi * x),
                0.6 + 0.08 * np.sin(8.0 * np.pi * x) - 0.025 * np.cos(12.0 * np.pi * x),
            )
        )

    times = np.linspace(0.0, 0.12, 5)
    coarse = solve_fisher_reference(coefficients, initial, times, config=_config(64, 0.12))
    fine = solve_fisher_reference(coefficients, initial, times, config=_config(128, 0.12))

    assert _relative_error(coarse.fields[-1], fine.fields[-1, ::2]) < 2.0e-6


@pytest.mark.parametrize(
    "kwargs,exception",
    [
        ({"n_modes": True}, TypeError),
        ({"n_modes": 3}, ValueError),
        ({"x_stop": 0.0}, ValueError),
        ({"t_stop": np.inf}, ValueError),
        ({"relative_tolerance": 0.0}, ValueError),
        ({"maximum_step": -0.1}, ValueError),
    ],
)
def test_config_rejects_invalid_values(
    kwargs: dict[str, object], exception: type[Exception]
) -> None:
    values: dict[str, object] = {
        "n_modes": 8,
        "x_start": 0.0,
        "x_stop": 1.0,
        "t_start": 0.0,
        "t_stop": 0.1,
        "relative_tolerance": 1.0e-8,
        "absolute_tolerance": 1.0e-10,
        "maximum_step": None,
    }
    values.update(kwargs)
    with pytest.raises(exception):
        FisherReferenceConfig(**values)  # type: ignore[arg-type]


def test_solver_rejects_bad_times_shapes_nonfinite_data_and_coefficient_signs() -> None:
    config = _config(8, 0.1)
    valid = FisherKPPCoefficients(0.01, 0.2, 0.3, 0.02, 0.1, 0.4, None, None)
    negative_diffusion = FisherKPPCoefficients(-0.01, 0.2, 0.3, 0.02, 0.1, 0.4, None, None)
    negative_reaction = FisherKPPCoefficients(0.01, 0.2, -0.3, 0.02, 0.1, 0.4, None, None)
    negative_coupling = FisherKPPCoefficients(0.01, 0.2, 0.3, 0.02, 0.1, 0.4, -0.1, None)
    initial = np.ones((8, 2), dtype=np.float64) * 0.4

    with pytest.raises(ValueError, match="strictly increasing"):
        solve_fisher_reference(valid, initial, [0.0, 0.1, 0.1], config=config)
    with pytest.raises(ValueError, match="end at"):
        solve_fisher_reference(valid, initial, [0.0, 0.08], config=config)
    with pytest.raises(ValueError, match="initial_condition"):
        solve_fisher_reference(valid, np.ones((8, 1)), [0.0, 0.1], config=config)
    nonfinite = initial.copy()
    nonfinite[2, 1] = np.nan
    with pytest.raises(FloatingPointError, match="initial condition"):
        solve_fisher_reference(valid, nonfinite, [0.0, 0.1], config=config)
    for invalid in (negative_diffusion, negative_reaction, negative_coupling):
        with pytest.raises(ValueError, match="non-negative"):
            solve_fisher_reference(invalid, initial, [0.0, 0.1], config=config)


def test_solver_failure_and_malformed_success_raise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scipy.integrate

    config = _config(8, 0.1)
    coefficients = FisherKPPCoefficients(0.01, 0.2, 0.3, 0.02, 0.1, 0.4, None, None)
    initial = np.ones((8, 2), dtype=np.float64) * 0.4

    def failed_solver(*_args: object, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(success=False, message="forced test failure")

    monkeypatch.setattr(scipy.integrate, "solve_ivp", failed_solver)
    with pytest.raises(RuntimeError, match="forced test failure"):
        solve_fisher_reference(coefficients, initial, [0.0, 0.1], config=config)

    def incomplete_solver(*_args: object, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            success=True,
            message="incomplete",
            t=np.array([0.0]),
            y=np.zeros((16, 1)),
            nfev=1,
            njev=0,
            nlu=0,
            status=0,
        )

    monkeypatch.setattr(scipy.integrate, "solve_ivp", incomplete_solver)
    with pytest.raises(RuntimeError, match="complete requested time grid"):
        solve_fisher_reference(coefficients, initial, [0.0, 0.1], config=config)
