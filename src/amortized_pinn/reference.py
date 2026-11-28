"""Pseudo-spectral method-of-lines reference solver for scalar CDR.

The solver uses a periodic Fourier discretization (256 modes in paper-scale
runs) and SciPy's implicit BDF time integrator.

Conventions
-----------
The scalar PDE is

``u_t + a u_x - D u_xx - r u (1-u) = 0``.

The periodic spatial grid contains ``n_modes`` points on ``[x_start, x_stop)``;
the right endpoint is deliberately excluded because it duplicates the left
endpoint. Returned solutions have shape ``[n_times, n_modes]`` and dtype
``float64``. The implementation performs no unit conversion: the coordinates and
coefficients must already share one dimensional or nondimensional convention."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
InitialCondition = Callable[[FloatArray], FloatArray]


@dataclass(frozen=True, slots=True)
class CDRReferenceConfig:
    """Numerical controls for the Fourier/BDF CDR reference solve.

    Parameters
    ----------
    n_modes:
        Number of Fourier modes and periodic grid points. The manuscript reports
        256. Smaller values are useful for convergence tests.
    x_start, x_stop:
        Spatial interval ``[x_start, x_stop)`` in caller-supplied units.
    relative_tolerance, absolute_tolerance:
        Dimensionless local-error controls passed to ``scipy.integrate.solve_ivp``.
        Defaults match the artifact-linked submitted CDR_CORE_CARD_V3 record.
    maximum_step:
        Optional maximum time step in the same units as ``t_eval``. ``None`` lets
        SciPy choose without an explicit cap.
    """

    n_modes: int = 256
    x_start: float = 0.0
    x_stop: float = 1.0
    relative_tolerance: float = 1.0e-8
    absolute_tolerance: float = 1.0e-10
    maximum_step: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.n_modes, int) or self.n_modes < 4:
            raise ValueError("n_modes must be an integer of at least 4")
        if not (isfinite(self.x_start) and isfinite(self.x_stop) and self.x_start < self.x_stop):
            raise ValueError("Spatial bounds must be finite and satisfy x_start < x_stop")
        if not isfinite(self.relative_tolerance) or self.relative_tolerance <= 0.0:
            raise ValueError("relative_tolerance must be finite and positive")
        if not isfinite(self.absolute_tolerance) or self.absolute_tolerance <= 0.0:
            raise ValueError("absolute_tolerance must be finite and positive")
        if self.maximum_step is not None and (
            not isfinite(self.maximum_step) or self.maximum_step <= 0.0
        ):
            raise ValueError("maximum_step must be finite and positive or None")

    @property
    def domain_length(self) -> float:
        """Return spatial period in caller-supplied length units."""

        return self.x_stop - self.x_start


@dataclass(frozen=True, slots=True)
class CDRReferenceSolution:
    """Successful reference integration and auditable solver diagnostics.

    ``x`` has shape ``[n_modes]``, ``t`` has shape ``[n_times]``, and ``u`` has
    shape ``[n_times, n_modes]``. The periodic endpoint ``x_stop`` is absent.
    """

    x: FloatArray
    t: FloatArray
    u: FloatArray
    function_evaluations: int
    jacobian_evaluations: int
    lu_decompositions: int
    message: str

    def __post_init__(self) -> None:
        if self.x.ndim != 1 or self.t.ndim != 1 or self.u.shape != (self.t.size, self.x.size):
            raise ValueError("Reference solution shapes must be x[n], t[m], u[m,n]")
        if self.x.dtype != np.float64 or self.t.dtype != np.float64 or self.u.dtype != np.float64:
            raise TypeError("Reference solution arrays must have dtype float64")
        _require_finite("solution coordinates", self.x)
        _require_finite("solution times", self.t)
        _require_finite("solution fields", self.u)
        if min(self.function_evaluations, self.jacobian_evaluations, self.lu_decompositions) < 0:
            raise ValueError("Solver diagnostic counts must be non-negative")


def periodic_grid(config: CDRReferenceConfig) -> FloatArray:
    """Return the uniform endpoint-excluded periodic grid ``[n_modes]``."""

    grid = np.linspace(
        config.x_start,
        config.x_stop,
        config.n_modes,
        endpoint=False,
        dtype=np.float64,
    )
    expected_spacing = config.domain_length / config.n_modes
    if grid.shape != (config.n_modes,) or not np.allclose(
        np.diff(grid), expected_spacing, rtol=0.0, atol=8.0 * np.finfo(np.float64).eps
    ):
        raise RuntimeError("Failed to construct a uniform periodic grid")
    if grid[-1] >= config.x_stop:
        raise RuntimeError("Periodic grid must exclude x_stop")
    return grid


def fourier_wavenumbers(config: CDRReferenceConfig) -> FloatArray:
    """Return angular Fourier wavenumbers ``[n_modes]`` in inverse-length units."""

    spacing = config.domain_length / config.n_modes
    wavenumbers = 2.0 * np.pi * np.fft.fftfreq(config.n_modes, d=spacing)
    result = np.asarray(wavenumbers, dtype=np.float64)
    _require_finite("Fourier wavenumbers", result)
    return result


def cdr_spectral_rhs(
    _time: float,
    field: FloatArray,
    *,
    advection: float,
    diffusion: float,
    reaction: float,
    wavenumbers: FloatArray,
) -> FloatArray:
    """Evaluate the Fourier semi-discrete CDR right-hand side.

    Parameters
    ----------
    field:
        Real field samples with shape ``[n_modes]`` and dtype convertible to
        float64.
    advection, diffusion, reaction:
        Coefficients ``a, D, r``. Each must be finite and non-negative; zero turns
        off that motif.
    wavenumbers:
        Angular Fourier wavenumbers with shape ``[n_modes]``.

    Returns
    -------
    numpy.ndarray
        ``-a*u_x + D*u_xx + r*u*(1-u)`` with shape ``[n_modes]`` and float64.
    """

    values = np.asarray(field, dtype=np.float64)
    wave_numbers = np.asarray(wavenumbers, dtype=np.float64)
    if values.ndim != 1 or wave_numbers.shape != values.shape:
        raise ValueError("field and wavenumbers must be aligned vectors [n_modes]")
    _validate_coefficients(advection, diffusion, reaction)
    _require_finite("semi-discrete field", values)
    _require_finite("Fourier wavenumbers", wave_numbers)

    spectrum = np.fft.fft(values)
    first_derivative = np.fft.ifft(1j * wave_numbers * spectrum).real
    second_derivative = np.fft.ifft(-(wave_numbers**2) * spectrum).real
    right_hand_side = (
        -advection * first_derivative
        + diffusion * second_derivative
        + reaction * values * (1.0 - values)
    )
    result = np.asarray(right_hand_side, dtype=np.float64)
    _require_finite("CDR right-hand side", result)
    return result


def solve_cdr_reference(
    initial_condition: InitialCondition | Sequence[float] | FloatArray,
    t_eval: Sequence[float] | FloatArray,
    *,
    advection: float = 0.0,
    diffusion: float = 0.0,
    reaction: float = 0.0,
    config: CDRReferenceConfig | None = None,
) -> CDRReferenceSolution:
    """Integrate a periodic CDR instance with Fourier MOL and SciPy BDF.

    At least one motif coefficient must be positive. Integration failure,
    incomplete output, non-finite state, or time-grid mismatch raises instead of
    returning a partial result.

    SciPy is imported lazily so the core PINN package remains importable without
    the optional reference-solver dependency.
    """

    if config is None:
        config = CDRReferenceConfig()
    try:
        from scipy.integrate import solve_ivp
    except ImportError as exc:  # pragma: no cover - exercised only without optional dependency
        raise ImportError(
            "solve_cdr_reference requires SciPy; install scipy in the active environment"
        ) from exc

    _validate_coefficients(advection, diffusion, reaction)
    if advection == diffusion == reaction == 0.0:
        raise ValueError("At least one CDR motif coefficient must be positive")
    times = np.asarray(t_eval, dtype=np.float64)
    if times.ndim != 1 or times.size < 2:
        raise ValueError("t_eval must be a vector with at least two times")
    _require_finite("evaluation times", times)
    if np.any(np.diff(times) <= 0.0):
        raise ValueError("t_eval must be strictly increasing")

    grid = periodic_grid(config)
    if callable(initial_condition):
        initial = np.asarray(initial_condition(grid.copy()), dtype=np.float64)
    else:
        initial = np.asarray(initial_condition, dtype=np.float64)
    if initial.shape != (config.n_modes,):
        raise ValueError(
            f"Initial condition must have shape {(config.n_modes,)}, got {initial.shape}"
        )
    _require_finite("initial condition", initial)
    wavenumbers = fourier_wavenumbers(config)

    def right_hand_side(time: float, field: FloatArray) -> FloatArray:
        return cdr_spectral_rhs(
            time,
            field,
            advection=advection,
            diffusion=diffusion,
            reaction=reaction,
            wavenumbers=wavenumbers,
        )

    maximum_step = np.inf if config.maximum_step is None else config.maximum_step
    integration = solve_ivp(
        right_hand_side,
        t_span=(float(times[0]), float(times[-1])),
        y0=initial,
        method="BDF",
        t_eval=times,
        rtol=config.relative_tolerance,
        atol=config.absolute_tolerance,
        max_step=maximum_step,
        vectorized=False,
    )
    if not integration.success:
        raise RuntimeError(f"BDF integration failed: {integration.message}")
    if integration.t.shape != times.shape or not np.array_equal(integration.t, times):
        raise RuntimeError("BDF integration did not return the complete requested time grid")
    solution = np.asarray(integration.y.T, dtype=np.float64)
    if solution.shape != (times.size, config.n_modes):
        raise RuntimeError(
            f"Unexpected BDF state shape {solution.shape}; expected {(times.size, config.n_modes)}"
        )
    _require_finite("integrated solution", solution)
    return CDRReferenceSolution(
        x=grid,
        t=times.copy(),
        u=solution,
        function_evaluations=int(integration.nfev),
        jacobian_evaluations=int(integration.njev),
        lu_decompositions=int(integration.nlu),
        message=str(integration.message),
    )


def relative_l2_error(estimate: FloatArray, reference: FloatArray) -> float:
    """Return finite relative L2 error for equal-shape arrays.

    A zero reference norm raises because relative error would be undefined.
    """

    estimate_array = np.asarray(estimate, dtype=np.float64)
    reference_array = np.asarray(reference, dtype=np.float64)
    if estimate_array.shape != reference_array.shape or estimate_array.size == 0:
        raise ValueError("estimate and reference must have the same non-empty shape")
    _require_finite("error estimate", estimate_array)
    _require_finite("error reference", reference_array)
    denominator = float(np.linalg.norm(reference_array.ravel()))
    if denominator == 0.0:
        raise ValueError("Relative L2 error is undefined for a zero reference")
    error = float(np.linalg.norm((estimate_array - reference_array).ravel()) / denominator)
    if not isfinite(error):
        raise FloatingPointError("Relative L2 error is not finite")
    return error


def _validate_coefficients(advection: float, diffusion: float, reaction: float) -> None:
    for name, value in (
        ("advection", advection),
        ("diffusion", diffusion),
        ("reaction", reaction),
    ):
        if not isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and non-negative, got {value}")


def _require_finite(name: str, values: FloatArray) -> None:
    if not np.isfinite(values).all():
        raise FloatingPointError(f"{name} contains NaN or Inf")
