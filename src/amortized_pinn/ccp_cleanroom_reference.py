"""Deterministic finite-volume reference solver for CCP.

The dimensional solver uses a node-centred grid on ``x in [0,L]``. Poisson is
solved on the interior nodes, while density advances by backward Euler with
Scharfetter--Gummel face fluxes. Every time step performs exactly three Gummel
sweeps in ``Poisson -> continuity`` order. The returned fields have shape
``[n_tau,n_x,2]`` in ``(N,Phi)`` order, where ``N=n_e/n_io`` and
``Phi=phi/V0`` are nondimensional.

The full reference bank uses 200 cells (201 nodes), 2,000 time steps per RF
period, 40 periods, and 200 endpoint-excluded phase levels from the final
period. Smaller configurations support tests and smoke runs. Reference arrays
are generated internally in float64 and stored as float32."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from .ccp_cleanroom_protocols import (
    CCP_CLEANROOM_PROTOCOL_ID,
    CCP_PHYSICAL_CONSTANTS,
    CCP_PRIMARY_CELL_INDICES,
    CCPInstance,
    CCPPhysicalConstants,
    ccp_reference_cells,
    ccp_source_indicator_numpy,
)

Float64Array: TypeAlias = NDArray[np.float64]
Float32Array: TypeAlias = NDArray[np.float32]
Int64Array: TypeAlias = NDArray[np.int64]

_REFERENCE_SCHEMA = "amortized-pinn-ccp-reference-v1"
_BANK_SCHEMA = "amortized-pinn-ccp-reference-bank-v1"
_FLOAT32 = np.dtype(np.float32)
_FLOAT64 = np.dtype(np.float64)
_INT64 = np.dtype(np.int64)

CCP_REFERENCE_PERIODIC_RELATIVE_L2_TOLERANCE = 1.0e-10
"""Frozen per-field relative-L2 gate for final-vs-penultimate RF periods."""

CCP_REFERENCE_TIMESTEP_RELATIVE_L2_TOLERANCE = 2.0e-4
"""Frozen per-field relative-L2 gate for the base-vs-``dt/2`` solution."""


class CCPReferenceScreenError(RuntimeError):
    """Raised when a generated solution fails the recovered validity screen."""


@dataclass(frozen=True, slots=True)
class CCPReferenceConfig:
    """Explicit finite-volume resolution and iteration contract.

    Parameters are dimensionless counts except where the physical constants in
    :mod:`ccp_cleanroom_protocols` supply SI units.  ``saved_time_levels`` must
    divide ``steps_per_period`` so the stored phases are exactly nested under
    time-step refinement.  ``capture_previous_period`` retains a second
    ``[n_tau,n_x,2]`` float32 array for the periodic-convergence diagnostic.
    """

    n_cells: int = 200
    steps_per_period: int = 2_000
    gummel_sweeps: int = 3
    periods: int = 40
    saved_time_levels: int = 200
    capture_previous_period: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.capture_previous_period, bool):
            raise TypeError("capture_previous_period must be bool")
        for name in (
            "n_cells",
            "steps_per_period",
            "gummel_sweeps",
            "periods",
            "saved_time_levels",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.n_cells < 4:
            raise ValueError("n_cells must be at least four")
        if self.periods < 2 and self.capture_previous_period:
            raise ValueError("capturing a previous period requires periods >= 2")
        if self.saved_time_levels > self.steps_per_period:
            raise ValueError("saved_time_levels cannot exceed steps_per_period")
        if self.steps_per_period % self.saved_time_levels:
            raise ValueError("saved_time_levels must divide steps_per_period exactly")

    @classmethod
    def full_scale(cls, *, capture_previous_period: bool = False) -> CCPReferenceConfig:
        """Return the exact recovered 201-by-200, 40-period configuration."""

        return cls(
            n_cells=200,
            steps_per_period=2_000,
            gummel_sweeps=3,
            periods=40,
            saved_time_levels=200,
            capture_previous_period=capture_previous_period,
        )

    @property
    def n_nodes(self) -> int:
        """Return the node count, including both Dirichlet walls."""

        return self.n_cells + 1

    @property
    def save_stride(self) -> int:
        """Return the exact number of time steps between stored phases."""

        return self.steps_per_period // self.saved_time_levels

    @property
    def canonical_sha256(self) -> str:
        """Return a stable digest of every numerical count and capture flag."""

        return _canonical_hash(
            {
                "schema": _REFERENCE_SCHEMA,
                "protocol": CCP_CLEANROOM_PROTOCOL_ID,
                "config": asdict(self),
            }
        )

    def refined_time(self) -> CCPReferenceConfig:
        """Return a two-times-smaller time-step configuration on the same output grid."""

        return replace(
            self,
            steps_per_period=2 * self.steps_per_period,
            capture_previous_period=False,
        )


@dataclass(frozen=True, slots=True)
class CCPReferenceDiagnostics:
    """Recovered validity-screen quantities for one stored final period."""

    all_finite: bool
    bulk_mean_density: float
    minimum_density: float
    maximum_absolute_potential: float
    valid: bool
    failure_reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if not all(isinstance(value, bool) for value in (self.all_finite, self.valid)):
            raise TypeError("diagnostic flags must be bool")
        for name in (
            "bulk_mean_density",
            "minimum_density",
            "maximum_absolute_potential",
        ):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if any(not isinstance(reason, str) or not reason for reason in self.failure_reasons):
            raise ValueError("failure_reasons must contain non-empty strings")
        if self.valid != (self.all_finite and not self.failure_reasons):
            raise ValueError("valid flag disagrees with screen diagnostics")


@dataclass(frozen=True, slots=True)
class CCPReferenceSolution:
    """One screened dimensional solve stored in nondimensional field units.

    ``xi`` is float64 with shape ``[n_cells+1]`` and includes both walls.
    ``tau`` is float64 with shape ``[saved_time_levels]`` and contains phases
    ``0, 1/n_tau, ..., (n_tau-1)/n_tau``.  ``fields`` is finite float32 with
    shape ``[n_tau,n_x,2]`` in ``(N,Phi)`` order.  An optional
    ``previous_period_fields`` array has the same shape and dtype.  All stored
    arrays are made read-only after their content hash is verified.
    """

    instance: CCPInstance
    config: CCPReferenceConfig
    xi: Float64Array
    tau: Float64Array
    fields: Float32Array
    previous_period_fields: Float32Array | None
    diagnostics: CCPReferenceDiagnostics
    solution_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.instance, CCPInstance):
            raise TypeError("instance must be a CCPInstance")
        if not isinstance(self.config, CCPReferenceConfig):
            raise TypeError("config must be a CCPReferenceConfig")
        expected_shape = (
            self.config.saved_time_levels,
            self.config.n_nodes,
            2,
        )
        _require_array("xi", self.xi, _FLOAT64, (self.config.n_nodes,))
        _require_array("tau", self.tau, _FLOAT64, (self.config.saved_time_levels,))
        _require_array("fields", self.fields, _FLOAT32, expected_shape)
        if self.previous_period_fields is not None:
            _require_array(
                "previous_period_fields",
                self.previous_period_fields,
                _FLOAT32,
                expected_shape,
            )
        if self.config.capture_previous_period != (self.previous_period_fields is not None):
            raise ValueError("capture_previous_period disagrees with stored arrays")
        if not np.all(np.diff(self.xi) > 0.0) or not np.all(np.diff(self.tau) > 0.0):
            raise ValueError("xi and tau must be strictly increasing")
        if self.xi[0] != 0.0 or self.xi[-1] != 1.0:
            raise ValueError("xi must include both nondimensional walls 0 and 1")
        expected_tau = np.arange(self.config.saved_time_levels, dtype=np.float64)
        expected_tau /= self.config.saved_time_levels
        if not np.array_equal(self.tau, expected_tau):
            raise ValueError("tau must be the endpoint-excluded uniform RF phase grid")
        _validate_nondimensional_boundaries(self.fields, self.tau)
        if not isinstance(self.diagnostics, CCPReferenceDiagnostics):
            raise TypeError("diagnostics must be a CCPReferenceDiagnostics")
        if self.diagnostics != ccp_reference_diagnostics(self.fields):
            raise ValueError("diagnostics do not match the stored fields")
        if not _is_sha256(self.solution_sha256):
            raise ValueError("solution_sha256 must be a lowercase SHA-256 digest")
        expected_hash = ccp_reference_solution_sha256(
            self.instance,
            self.config,
            self.xi,
            self.tau,
            self.fields,
            self.previous_period_fields,
        )
        if self.solution_sha256 != expected_hash:
            raise ValueError("solution_sha256 does not bind the task, config, and arrays")
        for values in (self.xi, self.tau, self.fields, self.previous_period_fields):
            if values is not None:
                values.flags.writeable = False

    @property
    def density(self) -> Float32Array:
        """Return a read-only view ``[n_tau,n_x]`` of nondimensional ``N``."""

        view = self.fields[:, :, 0].view()
        view.flags.writeable = False
        return view

    @property
    def potential(self) -> Float32Array:
        """Return a read-only view ``[n_tau,n_x]`` of nondimensional ``Phi``."""

        view = self.fields[:, :, 1].view()
        view.flags.writeable = False
        return view


@dataclass(frozen=True, slots=True)
class CCPReferenceValidation:
    """Periodic-cycle and time-step-refinement errors for one task."""

    instance: CCPInstance
    periodic_field_relative_l2: tuple[float, float]
    timestep_field_relative_l2: tuple[float, float]
    periodic_tolerance: float
    timestep_tolerance: float
    passed: bool

    def __post_init__(self) -> None:
        if not isinstance(self.instance, CCPInstance):
            raise TypeError("instance must be a CCPInstance")
        for name, values in (
            ("periodic_field_relative_l2", self.periodic_field_relative_l2),
            ("timestep_field_relative_l2", self.timestep_field_relative_l2),
        ):
            if len(values) != 2 or any(not math.isfinite(value) or value < 0.0 for value in values):
                raise ValueError(f"{name} must contain two finite non-negative errors")
        for name, value in (
            ("periodic_tolerance", self.periodic_tolerance),
            ("timestep_tolerance", self.timestep_tolerance),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        expected = (
            max(self.periodic_field_relative_l2) <= self.periodic_tolerance
            and max(self.timestep_field_relative_l2) <= self.timestep_tolerance
        )
        if self.passed != expected:
            raise ValueError("passed flag disagrees with validation errors")


@dataclass(frozen=True, slots=True)
class CCPReferenceBank:
    """A deterministic collection of retained reference cells.

    ``cell_indices`` has shape ``[n_cells]``; ``controls`` and ``fields`` have
    shapes ``[n_cells,2]`` and ``[n_cells,n_tau,n_x,2]``.  Controls are ordered
    ``(V0,R0)``.  ``omitted_cell_indices`` records validity-screen exclusions.
    All bank arrays are read-only after their content hash is verified.
    """

    config: CCPReferenceConfig
    cell_indices: Int64Array
    controls: Float64Array
    beta: Float64Array
    xi: Float64Array
    tau: Float64Array
    fields: Float32Array
    solution_sha256: tuple[str, ...]
    omitted_cell_indices: tuple[int, ...]
    bank_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.config, CCPReferenceConfig):
            raise TypeError("config must be a CCPReferenceConfig")
        if not isinstance(self.cell_indices, np.ndarray) or self.cell_indices.ndim != 1:
            raise TypeError("cell_indices must be a one-dimensional numpy array")
        n_retained = self.cell_indices.size
        _require_array("cell_indices", self.cell_indices, _INT64, (n_retained,))
        _require_array("controls", self.controls, _FLOAT64, (n_retained, 2))
        _require_array("beta", self.beta, _FLOAT64, (n_retained,))
        _require_array("xi", self.xi, _FLOAT64, (self.config.n_nodes,))
        _require_array("tau", self.tau, _FLOAT64, (self.config.saved_time_levels,))
        _require_array(
            "fields",
            self.fields,
            _FLOAT32,
            (n_retained, self.config.saved_time_levels, self.config.n_nodes, 2),
        )
        if n_retained == 0 or len(self.solution_sha256) != n_retained:
            raise ValueError("bank must contain at least one hash-bound solution")
        if any(not _is_sha256(value) for value in self.solution_sha256):
            raise ValueError("solution_sha256 contains an invalid digest")
        retained = tuple(int(value) for value in self.cell_indices)
        if len(set(retained)) != n_retained or retained != tuple(sorted(retained)):
            raise ValueError("cell_indices must be unique and increasing")
        if set(retained) & set(self.omitted_cell_indices):
            raise ValueError("retained and omitted cell indices overlap")
        if not _is_sha256(self.bank_sha256):
            raise ValueError("bank_sha256 must be a lowercase SHA-256 digest")
        expected = ccp_reference_bank_sha256(
            self.config,
            self.cell_indices,
            self.controls,
            self.beta,
            self.xi,
            self.tau,
            self.fields,
            self.solution_sha256,
            self.omitted_cell_indices,
        )
        if self.bank_sha256 != expected:
            raise ValueError("bank_sha256 does not bind all bank metadata and arrays")
        for values in (
            self.cell_indices,
            self.controls,
            self.beta,
            self.xi,
            self.tau,
            self.fields,
        ):
            values.flags.writeable = False

    def solution_for_cell(self, cell_index: int) -> Float32Array:
        """Return a read-only ``[n_tau,n_x,2]`` view for one retained cell."""

        matches = np.flatnonzero(self.cell_indices == cell_index)
        if matches.size != 1:
            raise KeyError(f"reference cell {cell_index} is not retained")
        view = self.fields[int(matches[0])].view()
        view.flags.writeable = False
        return view


ReferenceSolver: TypeAlias = Callable[..., CCPReferenceSolution]


def solve_ccp_reference(
    instance: CCPInstance,
    *,
    config: CCPReferenceConfig | None = None,
    constants: CCPPhysicalConstants = CCP_PHYSICAL_CONSTANTS,
    apply_validity_screen: bool = True,
) -> CCPReferenceSolution:
    """Generate one CCP reference with the recovered finite-volume algorithm.

    The dimensional density starts at ``n_io`` in the interior and zero at both
    walls; potential starts at zero.  The returned phase grid excludes the
    duplicated endpoint.  When ``apply_validity_screen`` is true, a non-finite
    solution, mid-domain bulk mean below 0.7, or ``max(abs(Phi)) > 3`` raises
    :class:`CCPReferenceScreenError`.
    """

    if not isinstance(instance, CCPInstance):
        raise TypeError("instance must be a CCPInstance")
    resolved_config = CCPReferenceConfig.full_scale() if config is None else config
    if not isinstance(resolved_config, CCPReferenceConfig):
        raise TypeError("config must be a CCPReferenceConfig")
    if not isinstance(constants, CCPPhysicalConstants):
        raise TypeError("constants must be a CCPPhysicalConstants")
    if constants != CCP_PHYSICAL_CONSTANTS:
        raise ValueError("the clean-room reference requires the frozen recovered constants")
    if not isinstance(apply_validity_screen, bool):
        raise TypeError("apply_validity_screen must be bool")

    try:
        from scipy.linalg import solve_banded
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("solve_ccp_reference requires SciPy's reference extra") from exc

    n_cells = resolved_config.n_cells
    n_nodes = resolved_config.n_nodes
    n_interior = n_nodes - 2
    length = constants.domain_length_m
    spacing = length / n_cells
    time_step = constants.period_s / resolved_config.steps_per_period
    xi = np.linspace(0.0, 1.0, n_nodes, dtype=np.float64)
    tau = np.arange(resolved_config.saved_time_levels, dtype=np.float64)
    tau /= resolved_config.saved_time_levels

    reference_density = instance.reference_density_m3
    density = np.full(n_nodes, reference_density, dtype=np.float64)
    density[0] = density[-1] = 0.0
    potential = np.zeros(n_nodes, dtype=np.float64)
    source = instance.source_rate_m3_s * ccp_source_indicator_numpy(xi)

    final_fields = np.empty(
        (resolved_config.saved_time_levels, n_nodes, 2),
        dtype=np.float64,
    )
    previous_fields = (
        np.empty_like(final_fields) if resolved_config.capture_previous_period else None
    )

    poisson_banded = np.zeros((3, n_interior), dtype=np.float64)
    poisson_banded[0, 1:] = 1.0
    poisson_banded[1, :] = -2.0
    poisson_banded[2, :-1] = 1.0
    diffusion_over_h = constants.diffusivity_m2_s / spacing
    transient = spacing / time_step

    def save_state(target: Float64Array, index: int) -> None:
        target[index, :, 0] = density / reference_density
        target[index, :, 1] = potential / instance.voltage_v

    total_steps = resolved_config.periods * resolved_config.steps_per_period
    for global_step in range(total_steps):
        period_index, within_period = divmod(
            global_step,
            resolved_config.steps_per_period,
        )
        if within_period % resolved_config.save_stride == 0:
            save_index = within_period // resolved_config.save_stride
            if period_index == resolved_config.periods - 1:
                save_state(final_fields, save_index)
            elif previous_fields is not None and period_index == resolved_config.periods - 2:
                save_state(previous_fields, save_index)

        new_time = (global_step + 1) * time_step
        right_potential = instance.voltage_v * math.sin(
            2.0 * math.pi * constants.drive_frequency_hz * new_time
        )
        density_iterate = density.copy()
        for _ in range(resolved_config.gummel_sweeps):
            poisson_rhs = (
                spacing**2
                * constants.elementary_charge_c
                / constants.vacuum_permittivity_f_m
                * (density_iterate[1:-1] - reference_density)
            )
            poisson_rhs = np.asarray(poisson_rhs, dtype=np.float64)
            poisson_rhs[-1] -= right_potential
            potential_interior = solve_banded(
                (1, 1),
                poisson_banded,
                poisson_rhs,
                overwrite_ab=False,
                overwrite_b=False,
                check_finite=False,
            )
            potential[0] = 0.0
            potential[1:-1] = potential_interior
            potential[-1] = right_potential
            _require_finite("dimensional potential", potential)

            face_argument = np.diff(potential) / constants.electron_temperature_ev
            bernoulli_positive = ccp_bernoulli(face_argument)
            bernoulli_negative = ccp_bernoulli(-face_argument)
            continuity_banded = np.zeros((3, n_interior), dtype=np.float64)
            continuity_banded[0, 1:] = -diffusion_over_h * bernoulli_positive[1 : n_cells - 1]
            continuity_banded[1, :] = transient + diffusion_over_h * (
                bernoulli_negative[1:n_cells] + bernoulli_positive[: n_cells - 1]
            )
            continuity_banded[2, :-1] = -diffusion_over_h * bernoulli_negative[1 : n_cells - 1]
            continuity_rhs = transient * density[1:-1] + spacing * source[1:-1]
            next_interior = solve_banded(
                (1, 1),
                continuity_banded,
                continuity_rhs,
                overwrite_ab=False,
                overwrite_b=False,
                check_finite=False,
            )
            density_iterate[0] = 0.0
            density_iterate[1:-1] = next_interior
            density_iterate[-1] = 0.0
            _require_finite("dimensional density", density_iterate)
        density = density_iterate

    stored_fields = np.asarray(final_fields, dtype=np.float32)
    stored_previous = (
        None if previous_fields is None else np.asarray(previous_fields, dtype=np.float32)
    )
    diagnostics = ccp_reference_diagnostics(stored_fields)
    solution_hash = ccp_reference_solution_sha256(
        instance,
        resolved_config,
        xi,
        tau,
        stored_fields,
        stored_previous,
    )
    solution = CCPReferenceSolution(
        instance=instance,
        config=resolved_config,
        xi=xi,
        tau=tau,
        fields=stored_fields,
        previous_period_fields=stored_previous,
        diagnostics=diagnostics,
        solution_sha256=solution_hash,
    )
    if apply_validity_screen and not diagnostics.valid:
        reasons = "; ".join(diagnostics.failure_reasons)
        raise CCPReferenceScreenError(
            f"CCP reference cell {instance.cell_index} failed validity screen: {reasons}"
        )
    return solution


def ccp_bernoulli(argument: NDArray[np.floating] | Sequence[float]) -> Float64Array:
    """Evaluate ``B(z)=z/expm1(z)`` with a stable small-argument series."""

    values = np.asarray(argument, dtype=np.float64)
    if values.size == 0:
        raise ValueError("argument must be non-empty")
    _require_finite("Bernoulli argument", values)
    result = np.empty_like(values)
    small = np.abs(values) < 1.0e-10
    z = values[small]
    result[small] = 1.0 - z / 2.0 + z**2 / 12.0 - z**4 / 720.0
    regular = ~small
    result[regular] = values[regular] / np.expm1(values[regular])
    _require_finite("Bernoulli values", result)
    return result


def ccp_reference_diagnostics(fields: Float32Array) -> CCPReferenceDiagnostics:
    """Apply the recovered bank screen to ``fields[n_tau,n_x,2]``."""

    values = np.asarray(fields)
    if values.ndim != 3 or values.shape[0] == 0 or values.shape[1] < 3 or values.shape[2] != 2:
        raise ValueError("fields must have shape [n_tau,n_x,2] with n_x >= 3")
    all_finite = bool(np.isfinite(values).all())
    if not all_finite:
        # Finite placeholders allow the immutable diagnostic record to remain
        # serializable while the failure reason carries the authoritative state.
        bulk_mean = 0.0
        minimum_density = 0.0
        maximum_potential = math.inf
        reasons = ("non-finite fields",)
        return CCPReferenceDiagnostics(
            all_finite=False,
            bulk_mean_density=bulk_mean,
            minimum_density=minimum_density,
            maximum_absolute_potential=0.0,
            valid=False,
            failure_reasons=reasons,
        )
    density = values[:, :, 0].astype(np.float64, copy=False)
    potential = values[:, :, 1].astype(np.float64, copy=False)
    bulk_mean = float(np.mean(density[:, density.shape[1] // 2]))
    minimum_density = float(np.min(density))
    maximum_potential = float(np.max(np.abs(potential)))
    failures: list[str] = []
    if bulk_mean < 0.7:
        failures.append("bulk mean density below 0.7")
    if maximum_potential > 3.0:
        failures.append("maximum absolute potential exceeds 3.0")
    return CCPReferenceDiagnostics(
        all_finite=True,
        bulk_mean_density=bulk_mean,
        minimum_density=minimum_density,
        maximum_absolute_potential=maximum_potential,
        valid=not failures,
        failure_reasons=tuple(failures),
    )


def ccp_reference_solution_sha256(
    instance: CCPInstance,
    config: CCPReferenceConfig,
    xi: Float64Array,
    tau: Float64Array,
    fields: Float32Array,
    previous_period_fields: Float32Array | None,
) -> str:
    """Hash one reference task, numerical configuration, and exact arrays."""

    metadata = {
        "schema": _REFERENCE_SCHEMA,
        "protocol": CCP_CLEANROOM_PROTOCOL_ID,
        "physical_constants": _physical_constants_record(),
        "instance": _instance_record(instance),
        "config": asdict(config),
    }
    digest = sha256(_canonical_json(metadata))
    _update_array_hash(digest, "xi", xi, "<f8")
    _update_array_hash(digest, "tau", tau, "<f8")
    _update_array_hash(digest, "fields", fields, "<f4")
    if previous_period_fields is None:
        digest.update(b"previous_period_fields:none")
    else:
        _update_array_hash(digest, "previous_period_fields", previous_period_fields, "<f4")
    return digest.hexdigest()


def ccp_reference_cache_key(instance: CCPInstance, config: CCPReferenceConfig) -> str:
    """Return the content-addressed cache key for one task/config request."""

    if not isinstance(instance, CCPInstance) or not isinstance(config, CCPReferenceConfig):
        raise TypeError("instance and config must use CCP clean-room dataclasses")
    return _canonical_hash(
        {
            "schema": _REFERENCE_SCHEMA,
            "protocol": CCP_CLEANROOM_PROTOCOL_ID,
            "physical_constants": _physical_constants_record(),
            "instance": _instance_record(instance),
            "config": asdict(config),
        }
    )


def write_ccp_reference_cache(
    solution: CCPReferenceSolution,
    cache_directory: Path | str,
) -> Path:
    """Atomically create an immutable content-addressed NPZ cache entry.

    An existing valid entry with the same solution hash is reused without a
    write.  An existing corrupt or conflicting entry raises and is never
    replaced.
    """

    if not isinstance(solution, CCPReferenceSolution):
        raise TypeError("solution must be a CCPReferenceSolution")
    directory = Path(cache_directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{ccp_reference_cache_key(solution.instance, solution.config)}.npz"
    if target.exists():
        existing = load_ccp_reference_cache(
            target,
            expected_instance=solution.instance,
            expected_config=solution.config,
        )
        if existing.solution_sha256 != solution.solution_sha256:
            raise FileExistsError(f"refusing to overwrite conflicting cache entry {target}")
        return target

    temporary = target.with_name(f".{target.name}.tmp-{os.getpid()}-{id(solution)}")
    metadata = {
        "schema": _REFERENCE_SCHEMA,
        "instance": _instance_record(solution.instance),
        "config": asdict(solution.config),
        "diagnostics": asdict(solution.diagnostics),
        "solution_sha256": solution.solution_sha256,
    }
    previous = (
        np.empty((0,), dtype=np.float32)
        if solution.previous_period_fields is None
        else solution.previous_period_fields
    )
    try:
        with temporary.open("xb") as stream:
            np.savez_compressed(
                stream,
                metadata_json=np.asarray(_canonical_json(metadata).decode("ascii")),
                xi=solution.xi,
                tau=solution.tau,
                fields=solution.fields,
                previous_period_fields=previous,
            )
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, target)
        except FileExistsError:
            existing = load_ccp_reference_cache(
                target,
                expected_instance=solution.instance,
                expected_config=solution.config,
            )
            if existing.solution_sha256 != solution.solution_sha256:
                raise FileExistsError(
                    f"refusing to overwrite conflicting cache entry {target}"
                ) from None
        _fsync_directory(directory)
    finally:
        if temporary.exists():
            temporary.unlink()
    return target


def load_ccp_reference_cache(
    path: Path | str,
    *,
    expected_instance: CCPInstance | None = None,
    expected_config: CCPReferenceConfig | None = None,
) -> CCPReferenceSolution:
    """Load and fully revalidate one immutable NPZ cache entry."""

    source = Path(path)
    try:
        with np.load(source, allow_pickle=False) as stored:
            metadata = json.loads(str(stored["metadata_json"].item()))
            xi = np.asarray(stored["xi"], dtype=np.float64)
            tau = np.asarray(stored["tau"], dtype=np.float64)
            fields = np.asarray(stored["fields"], dtype=np.float32)
            raw_previous = np.asarray(stored["previous_period_fields"], dtype=np.float32)
    except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid CCP reference cache {source}") from exc
    if metadata.get("schema") != _REFERENCE_SCHEMA:
        raise ValueError("CCP reference cache schema mismatch")
    instance = _instance_from_record(metadata.get("instance"))
    try:
        config = CCPReferenceConfig(**metadata["config"])
        diagnostics_record = dict(metadata["diagnostics"])
        diagnostics_record["failure_reasons"] = tuple(diagnostics_record["failure_reasons"])
        diagnostics = CCPReferenceDiagnostics(**diagnostics_record)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("CCP reference cache metadata is malformed") from exc
    previous = None if raw_previous.size == 0 else raw_previous
    solution = CCPReferenceSolution(
        instance=instance,
        config=config,
        xi=xi,
        tau=tau,
        fields=fields,
        previous_period_fields=previous,
        diagnostics=diagnostics,
        solution_sha256=str(metadata.get("solution_sha256", "")),
    )
    if expected_instance is not None and instance != expected_instance:
        raise ValueError("cached CCP task does not match the requested instance")
    if expected_config is not None and config != expected_config:
        raise ValueError("cached CCP config does not match the requested configuration")
    expected_name = f"{ccp_reference_cache_key(instance, config)}.npz"
    if source.name != expected_name:
        raise ValueError("CCP cache filename is not its canonical content key")
    return solution


def solve_or_load_ccp_reference(
    instance: CCPInstance,
    *,
    config: CCPReferenceConfig,
    cache_directory: Path | str,
    apply_validity_screen: bool = True,
    solver: ReferenceSolver = solve_ccp_reference,
) -> tuple[CCPReferenceSolution, Path, bool]:
    """Return ``(solution,path,cache_hit)`` without overwriting any cache entry."""

    if not callable(solver):
        raise TypeError("solver must be callable")
    directory = Path(cache_directory)
    path = directory / f"{ccp_reference_cache_key(instance, config)}.npz"
    if path.exists():
        solution = load_ccp_reference_cache(
            path,
            expected_instance=instance,
            expected_config=config,
        )
        if apply_validity_screen and not solution.diagnostics.valid:
            raise CCPReferenceScreenError("cached CCP solution fails the validity screen")
        return solution, path, True
    solution = solver(
        instance,
        config=config,
        apply_validity_screen=apply_validity_screen,
    )
    written = write_ccp_reference_cache(solution, directory)
    return solution, written, False


def build_ccp_reference_bank(
    instances: Sequence[CCPInstance] | None = None,
    *,
    config: CCPReferenceConfig | None = None,
    cache_directory: Path | str | None = None,
    apply_validity_screen: bool = True,
    require_primary_cells: bool = True,
    solver: ReferenceSolver = solve_ccp_reference,
) -> CCPReferenceBank:
    """Build a hash-bound bank, optionally reusing immutable per-cell caches."""

    resolved_instances = ccp_reference_cells() if instances is None else tuple(instances)
    if not resolved_instances or any(
        not isinstance(value, CCPInstance) for value in resolved_instances
    ):
        raise ValueError("instances must contain at least one CCPInstance")
    indices = [value.cell_index for value in resolved_instances]
    if any(index is None for index in indices):
        raise ValueError("reference-bank instances must have explicit cell indices")
    if len(set(indices)) != len(indices):
        raise ValueError("reference-bank cell indices must be unique")
    resolved_config = CCPReferenceConfig.full_scale() if config is None else config
    if not isinstance(resolved_config, CCPReferenceConfig):
        raise TypeError("config must be a CCPReferenceConfig")
    if resolved_config.capture_previous_period:
        raise ValueError("bank configs must not retain previous-period diagnostic arrays")
    if not isinstance(apply_validity_screen, bool) or not isinstance(require_primary_cells, bool):
        raise TypeError("screen and primary-cell flags must be bool")
    if not callable(solver):
        raise TypeError("solver must be callable")

    retained: list[CCPReferenceSolution] = []
    omitted: list[int] = []
    for instance in sorted(resolved_instances, key=lambda value: int(value.cell_index)):
        if cache_directory is None:
            solution = solver(
                instance,
                config=resolved_config,
                apply_validity_screen=False,
            )
        else:
            solution, _, _ = solve_or_load_ccp_reference(
                instance,
                config=resolved_config,
                cache_directory=cache_directory,
                apply_validity_screen=False,
                solver=solver,
            )
        if solution.instance != instance or solution.config != resolved_config:
            raise ValueError("reference solver returned the wrong task or configuration")
        if apply_validity_screen and not solution.diagnostics.valid:
            omitted.append(int(instance.cell_index))
        else:
            retained.append(solution)
    if not retained:
        raise CCPReferenceScreenError("all requested CCP reference cells were omitted")
    retained_indices = tuple(int(solution.instance.cell_index) for solution in retained)
    if require_primary_cells and not set(CCP_PRIMARY_CELL_INDICES).issubset(retained_indices):
        raise CCPReferenceScreenError("one or both primary CCP cells failed the reference gate")

    first = retained[0]
    if any(
        not np.array_equal(solution.xi, first.xi) or not np.array_equal(solution.tau, first.tau)
        for solution in retained[1:]
    ):
        raise ValueError("reference solutions do not share one xi/tau grid")
    cell_array = np.asarray(retained_indices, dtype=np.int64)
    controls = np.asarray(
        [
            (solution.instance.voltage_v, solution.instance.source_rate_m3_s)
            for solution in retained
        ],
        dtype=np.float64,
    )
    beta = np.asarray(
        [solution.instance.coefficients.poisson_coupling for solution in retained],
        dtype=np.float64,
    )
    fields = np.stack([solution.fields for solution in retained], axis=0).astype(
        np.float32,
        copy=False,
    )
    hashes = tuple(solution.solution_sha256 for solution in retained)
    omitted_tuple = tuple(sorted(omitted))
    bank_hash = ccp_reference_bank_sha256(
        resolved_config,
        cell_array,
        controls,
        beta,
        first.xi,
        first.tau,
        fields,
        hashes,
        omitted_tuple,
    )
    return CCPReferenceBank(
        config=resolved_config,
        cell_indices=cell_array,
        controls=controls,
        beta=beta,
        xi=first.xi.copy(),
        tau=first.tau.copy(),
        fields=fields,
        solution_sha256=hashes,
        omitted_cell_indices=omitted_tuple,
        bank_sha256=bank_hash,
    )


def ccp_reference_bank_sha256(
    config: CCPReferenceConfig,
    cell_indices: Int64Array,
    controls: Float64Array,
    beta: Float64Array,
    xi: Float64Array,
    tau: Float64Array,
    fields: Float32Array,
    solution_hashes: Sequence[str],
    omitted_cell_indices: Sequence[int],
) -> str:
    """Hash all bank metadata, task hashes, coordinates, and field bytes."""

    metadata = {
        "schema": _BANK_SCHEMA,
        "protocol": CCP_CLEANROOM_PROTOCOL_ID,
        "physical_constants": _physical_constants_record(),
        "config": asdict(config),
        "solution_sha256": list(solution_hashes),
        "omitted_cell_indices": list(omitted_cell_indices),
    }
    digest = sha256(_canonical_json(metadata))
    _update_array_hash(digest, "cell_indices", cell_indices, "<i8")
    _update_array_hash(digest, "controls", controls, "<f8")
    _update_array_hash(digest, "beta", beta, "<f8")
    _update_array_hash(digest, "xi", xi, "<f8")
    _update_array_hash(digest, "tau", tau, "<f8")
    _update_array_hash(digest, "fields", fields, "<f4")
    return digest.hexdigest()


def validate_ccp_reference(
    instance: CCPInstance,
    *,
    config: CCPReferenceConfig | None = None,
    periodic_tolerance: float = CCP_REFERENCE_PERIODIC_RELATIVE_L2_TOLERANCE,
    timestep_tolerance: float = CCP_REFERENCE_TIMESTEP_RELATIVE_L2_TOLERANCE,
    solver: ReferenceSolver = solve_ccp_reference,
) -> CCPReferenceValidation:
    """Run the previous-cycle and ``dt/2`` validation for one cell.

    The base solve captures the penultimate and final RF periods.  A second
    solve doubles ``steps_per_period`` while preserving the exact stored phase
    grid.  The defaults are the frozen prospective gates: ``1e-10`` for
    periodic convergence and ``2e-4`` for ``dt/2`` agreement.  Validation never
    silently changes the bank: callers separately build the frozen
    base-resolution solution after accepting the recorded errors.
    """

    for name, value in (
        ("periodic_tolerance", periodic_tolerance),
        ("timestep_tolerance", timestep_tolerance),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
            or value <= 0.0
        ):
            raise ValueError(f"{name} must be finite and positive")
    if not callable(solver):
        raise TypeError("solver must be callable")
    base = CCPReferenceConfig.full_scale() if config is None else config
    if not isinstance(base, CCPReferenceConfig):
        raise TypeError("config must be a CCPReferenceConfig")
    if base.periods < 2:
        raise ValueError("periodic validation requires at least two periods")
    base_with_previous = replace(base, capture_previous_period=True)
    baseline = solver(
        instance,
        config=base_with_previous,
        apply_validity_screen=False,
    )
    if baseline.previous_period_fields is None:
        raise RuntimeError("reference solver omitted the requested previous period")
    refined = solver(
        instance,
        config=base.refined_time(),
        apply_validity_screen=False,
    )
    if baseline.instance != instance or baseline.config != base_with_previous:
        raise RuntimeError("reference solver returned the wrong baseline task or config")
    if refined.instance != instance or refined.config != base.refined_time():
        raise RuntimeError("reference solver returned the wrong refined task or config")
    if not np.array_equal(baseline.xi, refined.xi) or not np.array_equal(
        baseline.tau,
        refined.tau,
    ):
        raise RuntimeError("baseline and refined CCP references are not grid-aligned")
    periodic_errors = ccp_field_relative_l2(
        baseline.fields,
        baseline.previous_period_fields,
    )
    timestep_errors = ccp_field_relative_l2(baseline.fields, refined.fields)
    passed = (
        max(periodic_errors) <= periodic_tolerance and max(timestep_errors) <= timestep_tolerance
    )
    return CCPReferenceValidation(
        instance=instance,
        periodic_field_relative_l2=periodic_errors,
        timestep_field_relative_l2=timestep_errors,
        periodic_tolerance=periodic_tolerance,
        timestep_tolerance=timestep_tolerance,
        passed=passed,
    )


def ccp_field_relative_l2(
    estimate: NDArray[np.floating],
    reference: NDArray[np.floating],
) -> tuple[float, float]:
    """Return separate unweighted relative-L2 errors for ``N`` and ``Phi``."""

    left = np.asarray(estimate, dtype=np.float64)
    right = np.asarray(reference, dtype=np.float64)
    if left.shape != right.shape or left.ndim != 3 or left.shape[-1] != 2:
        raise ValueError("estimate and reference must share shape [n_tau,n_x,2]")
    _require_finite("estimate", left)
    _require_finite("reference", right)
    errors: list[float] = []
    for field_index in range(2):
        denominator = float(np.linalg.norm(right[:, :, field_index].reshape(-1)))
        numerator = float(
            np.linalg.norm((left[:, :, field_index] - right[:, :, field_index]).reshape(-1))
        )
        if denominator <= 0.0:
            raise ValueError("reference field has zero norm")
        errors.append(numerator / denominator)
    return errors[0], errors[1]


def _validate_nondimensional_boundaries(fields: Float32Array, tau: Float64Array) -> None:
    density = fields[:, :, 0]
    potential = fields[:, :, 1]
    tolerance = 8.0 * np.finfo(np.float32).eps
    if not np.allclose(density[:, 0], 0.0, rtol=0.0, atol=tolerance) or not np.allclose(
        density[:, -1],
        0.0,
        rtol=0.0,
        atol=tolerance,
    ):
        raise ValueError("density does not satisfy both zero Dirichlet walls")
    if not np.allclose(potential[:, 0], 0.0, rtol=0.0, atol=tolerance):
        raise ValueError("potential does not satisfy the grounded wall")
    expected_right = np.sin(2.0 * np.pi * tau).astype(np.float32)
    if not np.allclose(potential[:, -1], expected_right, rtol=0.0, atol=4.0e-6):
        raise ValueError("potential does not satisfy the powered sinusoidal wall")


def _instance_record(instance: CCPInstance) -> dict[str, object]:
    if not isinstance(instance, CCPInstance):
        raise TypeError("instance must be a CCPInstance")
    return {
        "cell_index": instance.cell_index,
        "voltage_v": float(instance.voltage_v).hex(),
        "source_rate_m3_s": float(instance.source_rate_m3_s).hex(),
    }


def _physical_constants_record() -> dict[str, str]:
    """Return exact hexadecimal values for every frozen dimensional constant."""

    return {name: float(value).hex() for name, value in asdict(CCP_PHYSICAL_CONSTANTS).items()}


def _instance_from_record(value: object) -> CCPInstance:
    if not isinstance(value, Mapping):
        raise ValueError("CCP instance record must be a mapping")
    try:
        cell_index = value["cell_index"]
        voltage = float.fromhex(str(value["voltage_v"]))
        source_rate = float.fromhex(str(value["source_rate_m3_s"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("CCP instance record is malformed") from exc
    return CCPInstance(voltage, source_rate, cell_index=cell_index)


def _canonical_hash(payload: Mapping[str, object]) -> str:
    return sha256(_canonical_json(payload)).hexdigest()


def _canonical_json(payload: Mapping[str, object]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _update_array_hash(
    digest: object,
    name: str,
    values: NDArray[np.generic],
    dtype: str,
) -> None:
    canonical = np.ascontiguousarray(values, dtype=np.dtype(dtype))
    digest.update(name.encode("ascii"))
    digest.update(np.asarray(canonical.shape, dtype="<i8").tobytes())
    digest.update(canonical.tobytes(order="C"))


def _require_array(
    name: str,
    values: NDArray[np.generic],
    dtype: np.dtype[np.generic],
    shape: tuple[int, ...],
) -> None:
    if not isinstance(values, np.ndarray) or values.dtype != dtype or values.shape != shape:
        raise TypeError(f"{name} must have shape {shape} and dtype {dtype}")
    _require_finite(name, values)


def _require_finite(name: str, values: NDArray[np.floating]) -> None:
    if not np.isfinite(values).all():
        raise FloatingPointError(f"{name} contains NaN or Inf")


def _is_sha256(value: str) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _fsync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
