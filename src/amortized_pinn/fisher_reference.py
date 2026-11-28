"""Periodic reference solver for the coupled Fisher--KPP family.

The two nondimensional fields satisfy

``u_t = epsilon_u*u_xx - a_u*u_x + rho_u*u*(1-u) + kappa_uv*v``

``v_t = epsilon_v*v_xx - a_v*v_x + rho_v*v*(1-v) + kappa_vu*u``.

Space is discretized on an endpoint-excluded periodic Fourier grid. The coupled
semi-discrete state is integrated in float64 with SciPy's implicit BDF method.
No spectral dealiasing is applied; callers must establish spatial convergence for
their coefficient and initial-condition regime before treating a solution as a
reference."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import isfinite

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .families import FisherKPPCoefficients

FloatArray = NDArray[np.float64]
FisherInitialCondition = Callable[[FloatArray], ArrayLike]

_HASH_PATTERN = re.compile(r"[0-9a-f]{64}")
_HASH_SCHEMA = "amortized-pinn-fisher-reference-v1"


@dataclass(frozen=True, slots=True)
class FisherReferenceConfig:
    """Explicit numerical configuration for one reference solve.

    Parameters
    ----------
    n_modes:
        Number of periodic spatial grid points and Fourier modes.  The grid is
        ``[x_start, x_stop)`` and excludes the duplicated right endpoint.
    x_start, x_stop:
        Finite spatial-period bounds in the caller's nondimensional convention.
    t_start, t_stop:
        Finite integration bounds.  ``t_eval`` supplied to the solver must start
        and end at these values.
    relative_tolerance, absolute_tolerance:
        Positive dimensionless local-error tolerances passed to BDF.
    maximum_step:
        Positive maximum BDF step in time units, or ``None`` for no explicit cap.

    Notes
    -----
    Every field is required. The experiment configuration supplies the domain,
    grid resolution, integration interval, and solver tolerances.
    """

    n_modes: int
    x_start: float
    x_stop: float
    t_start: float
    t_stop: float
    relative_tolerance: float
    absolute_tolerance: float
    maximum_step: float | None

    def __post_init__(self) -> None:
        if isinstance(self.n_modes, bool) or not isinstance(self.n_modes, int):
            raise TypeError("n_modes must be an integer, not bool")
        if self.n_modes < 4:
            raise ValueError("n_modes must be at least four")
        _validate_ordered_bounds(self.x_start, self.x_stop, "x")
        _validate_ordered_bounds(self.t_start, self.t_stop, "t")
        for name, value in (
            ("relative_tolerance", self.relative_tolerance),
            ("absolute_tolerance", self.absolute_tolerance),
        ):
            if not isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self.maximum_step is not None and (
            not isfinite(self.maximum_step) or self.maximum_step <= 0.0
        ):
            raise ValueError("maximum_step must be finite and positive or None")

    @property
    def domain_length(self) -> float:
        """Return the spatial period in caller-supplied length units."""

        return self.x_stop - self.x_start


@dataclass(frozen=True, slots=True)
class FisherReferenceSolution:
    """Successful two-field reference solution and solver diagnostics.

    ``x`` has shape ``[n_x]``, ``t`` has shape ``[n_t]``, and ``fields`` has
    shape ``[n_t,n_x,2]`` with the final axis ordered as ``(u,v)``.  All arrays
    are finite float64 values.  ``solution_sha256`` hashes the numerical inputs,
    coefficients, and returned arrays using a stable little-endian byte format.
    """

    x: FloatArray
    t: FloatArray
    fields: FloatArray
    function_evaluations: int
    jacobian_evaluations: int
    lu_decompositions: int
    solver_status: int
    message: str
    solution_sha256: str

    def __post_init__(self) -> None:
        if self.x.ndim != 1 or self.x.size < 4:
            raise ValueError("x must be a vector with at least four points")
        if self.t.ndim != 1 or self.t.size < 2:
            raise ValueError("t must be a vector with at least two points")
        if self.fields.shape != (self.t.size, self.x.size, 2):
            raise ValueError("fields must have shape [n_t,n_x,2]")
        for name, array in (("x", self.x), ("t", self.t), ("fields", self.fields)):
            if array.dtype != np.float64:
                raise TypeError(f"{name} must have dtype float64")
            _require_finite_array(name, array)
        if np.any(np.diff(self.x) <= 0.0):
            raise ValueError("x must be strictly increasing")
        if np.any(np.diff(self.t) <= 0.0):
            raise ValueError("t must be strictly increasing")
        if not np.allclose(
            np.diff(self.x),
            self.x[1] - self.x[0],
            rtol=2.0e-13,
            atol=2.0e-15,
        ):
            raise ValueError("x must be a uniform periodic grid")
        for name, value in (
            ("function_evaluations", self.function_evaluations),
            ("jacobian_evaluations", self.jacobian_evaluations),
            ("lu_decompositions", self.lu_decompositions),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if isinstance(self.solver_status, bool) or not isinstance(self.solver_status, int):
            raise TypeError("solver_status must be an integer")
        if not isinstance(self.message, str) or not self.message:
            raise ValueError("message must be a non-empty string")
        if (
            not isinstance(self.solution_sha256, str)
            or _HASH_PATTERN.fullmatch(self.solution_sha256) is None
        ):
            raise ValueError("solution_sha256 must be a lowercase SHA-256 digest")


def fisher_periodic_grid(config: FisherReferenceConfig) -> FloatArray:
    """Return the endpoint-excluded uniform periodic grid ``[n_modes]``."""

    if not isinstance(config, FisherReferenceConfig):
        raise TypeError("config must be a FisherReferenceConfig")
    grid = np.linspace(
        config.x_start,
        config.x_stop,
        config.n_modes,
        endpoint=False,
        dtype=np.float64,
    )
    expected_spacing = config.domain_length / config.n_modes
    if grid.shape != (config.n_modes,) or not np.allclose(
        np.diff(grid),
        expected_spacing,
        rtol=0.0,
        atol=16.0 * np.finfo(np.float64).eps * max(1.0, abs(config.domain_length)),
    ):
        raise RuntimeError("Failed to construct a uniform periodic grid")
    if grid[-1] >= config.x_stop:
        raise RuntimeError("Periodic grid must exclude x_stop")
    return grid


def fisher_fourier_wavenumbers(config: FisherReferenceConfig) -> FloatArray:
    """Return angular Fourier wavenumbers ``[n_modes]`` in inverse-length units."""

    if not isinstance(config, FisherReferenceConfig):
        raise TypeError("config must be a FisherReferenceConfig")
    spacing = config.domain_length / config.n_modes
    values = 2.0 * np.pi * np.fft.fftfreq(config.n_modes, d=spacing)
    result = np.asarray(values, dtype=np.float64)
    _require_finite_array("Fourier wavenumbers", result)
    return result


def fisher_spectral_rhs(
    _time: float,
    flat_fields: ArrayLike,
    *,
    coefficients: FisherKPPCoefficients,
    wavenumbers: FloatArray,
) -> FloatArray:
    """Evaluate the Fourier semi-discrete two-field right-hand side.

    Parameters
    ----------
    flat_fields:
        Interleaved C-order state with shape ``[2*n_x]``.  Reshaping it to
        ``[n_x,2]`` yields columns ``(u,v)``.
    coefficients:
        Explicit nondimensional Fisher--KPP coefficients.  Diffusion, reaction,
        and active coupling coefficients must be non-negative.  Advection is a
        finite signed velocity.  ``None`` coupling values mean structural absence.
        Zero reaction and zero coupling are allowed for analytic validation.
    wavenumbers:
        Finite angular Fourier wavenumbers with shape ``[n_x]``.

    Returns
    -------
    numpy.ndarray
        Interleaved derivative vector with shape ``[2*n_x]`` and dtype float64.
    """

    values = np.asarray(flat_fields, dtype=np.float64)
    waves = np.asarray(wavenumbers, dtype=np.float64)
    if values.ndim != 1 or values.size < 8 or values.size % 2:
        raise ValueError("flat_fields must have even shape [2*n_x] with n_x >= 4")
    n_x = values.size // 2
    if waves.shape != (n_x,):
        raise ValueError("wavenumbers must have shape [n_x]")
    _require_finite_array("semi-discrete fields", values)
    _require_finite_array("Fourier wavenumbers", waves)
    eps_u, a_u, rho_u, eps_v, a_v, rho_v, kappa_uv, kappa_vu = _validated_coefficients(coefficients)

    fields = values.reshape(n_x, 2)
    spectrum = np.fft.fft(fields, axis=0)
    first = np.fft.ifft(1j * waves[:, None] * spectrum, axis=0).real
    second = np.fft.ifft(-(waves[:, None] ** 2) * spectrum, axis=0).real
    u = fields[:, 0]
    v = fields[:, 1]
    right_hand_side = np.empty_like(fields)
    right_hand_side[:, 0] = (
        eps_u * second[:, 0] - a_u * first[:, 0] + rho_u * u * (1.0 - u) + kappa_uv * v
    )
    right_hand_side[:, 1] = (
        eps_v * second[:, 1] - a_v * first[:, 1] + rho_v * v * (1.0 - v) + kappa_vu * u
    )
    result = np.asarray(right_hand_side.reshape(-1), dtype=np.float64)
    _require_finite_array("Fisher--KPP right-hand side", result)
    return result


def solve_fisher_reference(
    coefficients: FisherKPPCoefficients,
    initial_condition: FisherInitialCondition | ArrayLike,
    t_eval: Sequence[float] | FloatArray,
    *,
    config: FisherReferenceConfig,
) -> FisherReferenceSolution:
    """Integrate one explicit two-field Fisher--KPP instance with Fourier/BDF.

    Parameters
    ----------
    coefficients:
        Required nondimensional coefficients; no paper values are inferred.
    initial_condition:
        Callable receiving ``x[n_x]`` or an array-like value.  In either case it
        must produce finite fields with shape ``[n_x,2]`` in ``(u,v)`` order.
    t_eval:
        Strictly increasing finite output times.  The first and last values must
        equal ``config.t_start`` and ``config.t_stop`` within roundoff.
    config:
        Explicit domain, resolution, and BDF controls.

    Returns
    -------
    FisherReferenceSolution
        Float64 fields ``[n_t,n_x,2]``, solver diagnostics, and a deterministic
        content hash.

    Raises
    ------
    ImportError
        If SciPy is not installed.
    RuntimeError
        If BDF fails, returns incomplete output, or produces non-finite fields.
    """

    if not isinstance(config, FisherReferenceConfig):
        raise TypeError("config must be a FisherReferenceConfig")
    _validated_coefficients(coefficients)
    times = np.asarray(t_eval, dtype=np.float64)
    _validate_times(times, config)
    grid = fisher_periodic_grid(config)
    initial = _initial_fields(initial_condition, grid)
    wavenumbers = fisher_fourier_wavenumbers(config)

    try:
        from scipy.integrate import solve_ivp
    except ImportError as exc:  # pragma: no cover - depends on optional environment
        raise ImportError(
            "solve_fisher_reference requires SciPy; install the reference extra"
        ) from exc

    def right_hand_side(time: float, state: FloatArray) -> FloatArray:
        return fisher_spectral_rhs(
            time,
            state,
            coefficients=coefficients,
            wavenumbers=wavenumbers,
        )

    maximum_step = np.inf if config.maximum_step is None else config.maximum_step
    integration = solve_ivp(
        right_hand_side,
        t_span=(config.t_start, config.t_stop),
        y0=initial.reshape(-1),
        method="BDF",
        t_eval=times,
        rtol=config.relative_tolerance,
        atol=config.absolute_tolerance,
        max_step=maximum_step,
        vectorized=False,
    )
    if not bool(integration.success):
        raise RuntimeError(f"BDF integration failed: {integration.message}")
    returned_times = np.asarray(integration.t, dtype=np.float64)
    if returned_times.shape != times.shape or not np.array_equal(returned_times, times):
        raise RuntimeError("BDF integration did not return the complete requested time grid")
    raw_solution = np.asarray(integration.y, dtype=np.float64)
    expected_shape = (2 * config.n_modes, times.size)
    if raw_solution.shape != expected_shape:
        raise RuntimeError(
            f"Unexpected BDF state shape {raw_solution.shape}; expected {expected_shape}"
        )
    fields = np.asarray(
        raw_solution.T.reshape(times.size, config.n_modes, 2),
        dtype=np.float64,
    )
    _require_finite_array("integrated fields", fields)
    solution_hash = _solution_hash(config, coefficients, grid, times, fields)
    return FisherReferenceSolution(
        x=grid.copy(),
        t=times.copy(),
        fields=fields.copy(),
        function_evaluations=int(integration.nfev),
        jacobian_evaluations=int(integration.njev),
        lu_decompositions=int(integration.nlu),
        solver_status=int(integration.status),
        message=str(integration.message),
        solution_sha256=solution_hash,
    )


def _initial_fields(
    initial_condition: FisherInitialCondition | ArrayLike,
    grid: FloatArray,
) -> FloatArray:
    if callable(initial_condition):
        candidate = initial_condition(grid.copy())
    else:
        candidate = initial_condition
    fields = np.asarray(candidate, dtype=np.float64)
    expected_shape = (grid.size, 2)
    if fields.shape != expected_shape:
        raise ValueError(
            f"initial_condition must produce shape {expected_shape}, got {fields.shape}"
        )
    _require_finite_array("initial condition", fields)
    return np.ascontiguousarray(fields)


def _validated_coefficients(
    coefficients: FisherKPPCoefficients,
) -> tuple[float, float, float, float, float, float, float, float]:
    if not isinstance(coefficients, FisherKPPCoefficients):
        raise TypeError("coefficients must be a FisherKPPCoefficients")
    values = (
        float(coefficients.epsilon_u),
        float(coefficients.advection_u),
        float(coefficients.reaction_u),
        float(coefficients.epsilon_v),
        float(coefficients.advection_v),
        float(coefficients.reaction_v),
        0.0 if coefficients.coupling_v_to_u is None else float(coefficients.coupling_v_to_u),
        0.0 if coefficients.coupling_u_to_v is None else float(coefficients.coupling_u_to_v),
    )
    names = (
        "epsilon_u",
        "advection_u",
        "reaction_u",
        "epsilon_v",
        "advection_v",
        "reaction_v",
        "coupling_v_to_u",
        "coupling_u_to_v",
    )
    for name, value in zip(names, values, strict=True):
        if not isfinite(value):
            raise ValueError(f"{name} must be finite")
    for index in (0, 2, 3, 5, 6, 7):
        if values[index] < 0.0:
            raise ValueError(f"{names[index]} must be non-negative")
    return values


def _validate_times(times: FloatArray, config: FisherReferenceConfig) -> None:
    if times.ndim != 1 or times.size < 2:
        raise ValueError("t_eval must be a vector with at least two times")
    _require_finite_array("evaluation times", times)
    if np.any(np.diff(times) <= 0.0):
        raise ValueError("t_eval must be strictly increasing")
    scale = max(1.0, abs(config.t_start), abs(config.t_stop))
    tolerance = 16.0 * np.finfo(np.float64).eps * scale
    if not np.isclose(times[0], config.t_start, rtol=0.0, atol=tolerance):
        raise ValueError("t_eval must start at config.t_start")
    if not np.isclose(times[-1], config.t_stop, rtol=0.0, atol=tolerance):
        raise ValueError("t_eval must end at config.t_stop")


def _solution_hash(
    config: FisherReferenceConfig,
    coefficients: FisherKPPCoefficients,
    grid: FloatArray,
    times: FloatArray,
    fields: FloatArray,
) -> str:
    coefficient_record = {
        key: (None if value is None else float(value))
        for key, value in asdict(coefficients).items()
    }
    config_record = {
        key: (None if value is None else float(value) if isinstance(value, float) else value)
        for key, value in asdict(config).items()
    }
    metadata = json.dumps(
        {
            "schema": _HASH_SCHEMA,
            "config": config_record,
            "coefficients": coefficient_record,
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    digest = sha256(metadata)
    for name, array in (("x", grid), ("t", times), ("fields", fields)):
        canonical = np.ascontiguousarray(array, dtype="<f8")
        digest.update(name.encode("ascii"))
        digest.update(np.asarray(canonical.shape, dtype="<i8").tobytes())
        digest.update(canonical.tobytes(order="C"))
    return digest.hexdigest()


def _validate_ordered_bounds(start: float, stop: float, name: str) -> None:
    if not (isfinite(start) and isfinite(stop) and start < stop):
        raise ValueError(f"{name}_start and {name}_stop must be finite with start < stop")


def _require_finite_array(name: str, values: FloatArray) -> None:
    if not np.isfinite(values).all():
        raise FloatingPointError(f"{name} contains NaN or Inf")
