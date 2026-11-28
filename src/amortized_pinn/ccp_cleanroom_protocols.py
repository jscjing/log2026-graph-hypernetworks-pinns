"""Fixed protocol for the capacitively coupled plasma (CCP) experiments.

Raw coordinates have shape ``[n, 2]`` in ``(xi, tau)`` order, where both
coordinates are nondimensional and lie in ``[0, 1]``. The two fields are ordered
``(N, Phi)``. Physical source rates use SI units ``m^-3 s^-1`` and voltages use
volts. Nondimensionalization gives ``beta proportional to R0 / V0`` and a
source amplitude independent of ``R0``."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Literal, TypeAlias

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray
from torch import Tensor

from .families import CCPDescriptorCoefficients
from .sampling import sample_box

CCP_EXPERIMENT_ID = "ccp_fixed_structure_graph_ablation_v1"
CCP_CLEANROOM_PROTOCOL_ID = CCP_EXPERIMENT_ID
CCP_PROFILE = "prospective_scaled"

CCP_XI_BOUNDS = (0.0, 1.0)
CCP_TAU_BOUNDS = (0.0, 1.0)
CCP_FIELD_NAMES = ("N", "Phi")
CCP_RESIDUAL_NAMES = ("R_N", "R_Phi")
CCP_SOURCE_ZONES = ((0.2, 0.4), (0.6, 0.8))

CCP_VOLTAGE_GRID_V = (130.0, 200.0, 270.0)
CCP_SOURCE_RATE_GRID_M3_S = (1.0e20, 2.0e20, 3.5e20, 5.0e20)
CCP_PRIMARY_CELL_INDICES = (5, 6)
CCP_ALL_CELL_INDICES = tuple(range(12))

CCP_ARMS = ("scratch", "vector", "set", "graph_m0", "graph_m2")
CCP_TRAINING_SEEDS = (0, 1, 2, 3, 4)

CCPStreamName = Literal[
    "model",
    "task",
    "meta_collocation",
    "deploy_initialization",
    "deploy_collocation",
]
CCPArmName = Literal["scratch", "vector", "set", "graph_m0", "graph_m2"]
CCPFloatArray: TypeAlias = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class CCPPhysicalConstants:
    """Recovered dimensional constants used by every CCP task.

    Values use SI units except ``electron_temperature_ev`` and
    ``ion_mass_atomic_units``.  The formulas intentionally use the rounded
    constants present in the recovered experiment, not newer CODATA values.
    """

    elementary_charge_c: float = 1.6e-19
    electron_mass_kg: float = 9.109e-31
    vacuum_permittivity_f_m: float = 8.854e-12
    atomic_mass_unit_kg: float = 1.67e-27
    domain_length_m: float = 0.025
    drive_frequency_hz: float = 13.56e6
    electron_temperature_ev: float = 3.0
    momentum_collision_frequency_hz: float = 1.0e8
    ion_mass_atomic_units: float = 40.0
    source_inner_edge_m: float = 0.005
    source_outer_edge_m: float = 0.010

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if not self.source_inner_edge_m < self.source_outer_edge_m < self.domain_length_m / 2:
            raise ValueError("source edges must satisfy 0 < inner < outer < L/2")

    @property
    def period_s(self) -> float:
        """Return one radio-frequency period in seconds."""

        return 1.0 / self.drive_frequency_hz

    @property
    def ion_mass_kg(self) -> float:
        """Return the ion mass in kilograms."""

        return self.ion_mass_atomic_units * self.atomic_mass_unit_kg

    @property
    def mobility_m2_v_s(self) -> float:
        """Return electron mobility ``e/(m_e nu_m)`` in ``m^2/(V s)``."""

        return self.elementary_charge_c / (
            self.electron_mass_kg * self.momentum_collision_frequency_hz
        )

    @property
    def diffusivity_m2_s(self) -> float:
        """Return ``D = mu T_e`` in ``m^2/s`` under the recovered eV convention."""

        return self.mobility_m2_v_s * self.electron_temperature_ev

    @property
    def bohm_speed_m_s(self) -> float:
        """Return ``sqrt(e T_e / m_i)`` in metres per second."""

        return math.sqrt(self.elementary_charge_c * self.electron_temperature_ev / self.ion_mass_kg)


CCP_PHYSICAL_CONSTANTS = CCPPhysicalConstants()
"""Immutable constants for the recovered CCP nondimensionalization."""


@dataclass(frozen=True, slots=True)
class CCPProspectiveSpec:
    """Frozen runtime contract for the new five-arm fixed-structure cohort."""

    experiment_id: str = CCP_EXPERIMENT_ID
    profile: str = CCP_PROFILE
    arms: tuple[str, ...] = CCP_ARMS
    training_seeds: tuple[int, ...] = CCP_TRAINING_SEEDS
    primary_cell_indices: tuple[int, ...] = CCP_PRIMARY_CELL_INDICES
    zero_shot_cell_indices: tuple[int, ...] = CCP_ALL_CELL_INDICES
    device: str = "cpu"
    dtype: str = "float32"
    backbone_width: int = 96
    coded_layers: int = 3
    activation: str = "tanh"
    basis_initialization: str = "orthogonal"
    meta_steps: int = 3_000
    deployment_steps: int = 3_000
    n_interior: int = 1_024
    learning_rate: float = 2.5e-4
    report_every: int = 100
    curriculum_hold_steps: int = 750
    curriculum_full_step: int = 2_250
    maximum_processes: int = 4
    torch_threads_per_process: int = 4

    def __post_init__(self) -> None:
        if self.experiment_id != CCP_EXPERIMENT_ID or self.profile != CCP_PROFILE:
            raise ValueError("experiment_id and profile are frozen")
        if self.arms != CCP_ARMS or self.training_seeds != CCP_TRAINING_SEEDS:
            raise ValueError("arm order and training seeds are frozen")
        if self.primary_cell_indices != CCP_PRIMARY_CELL_INDICES:
            raise ValueError("primary CCP cells are frozen at indices 5 and 6")
        if self.zero_shot_cell_indices != CCP_ALL_CELL_INDICES:
            raise ValueError("zero-shot evaluation must cover all twelve cells")
        if self.device != "cpu" or self.dtype != "float32":
            raise ValueError("the prospective runtime is frozen to CPU float32")
        if self.activation != "tanh" or self.basis_initialization != "orthogonal":
            raise ValueError("activation and basis initialization are frozen")
        integer_fields = (
            self.backbone_width,
            self.coded_layers,
            self.meta_steps,
            self.deployment_steps,
            self.n_interior,
            self.report_every,
            self.maximum_processes,
            self.torch_threads_per_process,
        )
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in integer_fields
        ):
            raise ValueError("positive runtime counts must be integers")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be finite and positive")
        if not (0 <= self.curriculum_hold_steps < self.curriculum_full_step < self.meta_steps):
            raise ValueError("curriculum steps must satisfy 0 <= hold < full < meta")

    @property
    def canonical_sha256(self) -> str:
        """Return a stable digest of the complete frozen runtime contract."""

        return _canonical_payload_sha256({"spec": _jsonable_dataclass(self)})


CCP_PROSPECTIVE_SPEC = CCPProspectiveSpec()
"""Singleton prospective experiment contract imported by runners and summaries."""


@dataclass(frozen=True, slots=True)
class CCPInstance:
    """One physical CCP task.

    Parameters
    ----------
    voltage_v:
        Applied sinusoidal voltage amplitude in volts.
    source_rate_m3_s:
        Dimensional two-zone source rate in ``m^-3 s^-1``.
    cell_index:
        Row-major reference-bank index, or ``None`` for a continuous
        meta-training draw.  Indexed instances are checked against the frozen
        3-by-4 grid.
    """

    voltage_v: float
    source_rate_m3_s: float
    cell_index: int | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("voltage_v", self.voltage_v),
            ("source_rate_m3_s", self.source_rate_m3_s),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self.cell_index is not None:
            if (
                isinstance(self.cell_index, bool)
                or not isinstance(self.cell_index, int)
                or self.cell_index not in CCP_ALL_CELL_INDICES
            ):
                raise ValueError("cell_index must be None or an integer from 0 through 11")
            expected_voltage, expected_rate = _cell_controls(self.cell_index)
            if self.voltage_v != expected_voltage or self.source_rate_m3_s != expected_rate:
                raise ValueError("indexed instance controls disagree with the frozen grid")

    @property
    def coefficients(self) -> CCPDescriptorCoefficients:
        """Return recovered nondimensional coefficients ``(a_D,a_mu,beta,S)``."""

        return ccp_nondimensional_coefficients(self.voltage_v, self.source_rate_m3_s)

    @property
    def reference_density_m3(self) -> float:
        """Return ``n_io = R0 (x2-x1) / c_s`` in ``m^-3``."""

        constants = CCP_PHYSICAL_CONSTANTS
        return (
            self.source_rate_m3_s
            * (constants.source_outer_edge_m - constants.source_inner_edge_m)
            / constants.bohm_speed_m_s
        )

    @property
    def task_id(self) -> str:
        """Return a stable identifier derived from both physical controls."""

        prefix = "sampled" if self.cell_index is None else f"cell-{self.cell_index:02d}"
        return f"{CCP_CLEANROOM_PROTOCOL_ID}::{prefix}::{ccp_task_tape_sha256((self,))[:16]}"


@dataclass(frozen=True, slots=True)
class CCPRandomTapeSeeds:
    """Independent deterministic CPU RNG seeds for one training replication."""

    training_seed: int
    model: int
    task: int
    meta_collocation: int

    def __post_init__(self) -> None:
        _validate_seed(self.training_seed, "training_seed")
        for name in ("model", "task", "meta_collocation"):
            _validate_seed(getattr(self, name), name)


def ccp_nondimensional_coefficients(
    voltage_v: float,
    source_rate_m3_s: float,
    *,
    constants: CCPPhysicalConstants = CCP_PHYSICAL_CONSTANTS,
) -> CCPDescriptorCoefficients:
    """Map physical controls to recovered nondimensional equation coefficients.

    Returns ``diffusion=a_D``, ``mobility=a_mu``,
    ``poisson_coupling=beta``, and ``source_rate=S``.  All values are positive
    dimensionless floats.  ``S`` is constant over the source-rate grid because
    the recovered reference density is itself proportional to ``R0``.
    """

    if not isinstance(constants, CCPPhysicalConstants):
        raise TypeError("constants must be a CCPPhysicalConstants")
    for name, value in (("voltage_v", voltage_v), ("source_rate_m3_s", source_rate_m3_s)):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    length = constants.domain_length_m
    period = constants.period_s
    source_width = constants.source_outer_edge_m - constants.source_inner_edge_m
    reference_density = source_rate_m3_s * source_width / constants.bohm_speed_m_s
    diffusion = constants.diffusivity_m2_s * period / length**2
    mobility = constants.mobility_m2_v_s * voltage_v * period / length**2
    poisson_coupling = (
        constants.elementary_charge_c
        / constants.vacuum_permittivity_f_m
        * reference_density
        * length**2
        / voltage_v
    )
    source_rate = source_rate_m3_s * period / reference_density
    values = (diffusion, mobility, poisson_coupling, source_rate)
    if not all(math.isfinite(value) and value > 0.0 for value in values):
        raise FloatingPointError("nondimensional CCP coefficients must be finite and positive")
    return CCPDescriptorCoefficients(*values)


def ccp_reference_cells() -> tuple[CCPInstance, ...]:
    """Return all twelve bank cells in row-major ``V0``-outer order."""

    return tuple(
        CCPInstance(voltage, source_rate, cell_index=index)
        for index, (voltage, source_rate) in enumerate(
            (voltage, source_rate)
            for voltage in CCP_VOLTAGE_GRID_V
            for source_rate in CCP_SOURCE_RATE_GRID_M3_S
        )
    )


def ccp_primary_instances() -> tuple[CCPInstance, CCPInstance]:
    """Return the two primary interior cells, indices 5 and 6, in order."""

    cells = ccp_reference_cells()
    return cells[5], cells[6]


def ccp_curriculum_radius(
    meta_step: int,
    *,
    spec: CCPProspectiveSpec = CCP_PROSPECTIVE_SPEC,
) -> float:
    """Return the centre-out sampling radius for zero-based ``meta_step``.

    The radius is zero through step 750, increases linearly, and reaches one at
    step 2250.  Steps must lie in ``[0, meta_steps)``.
    """

    if not isinstance(spec, CCPProspectiveSpec):
        raise TypeError("spec must be a CCPProspectiveSpec")
    if isinstance(meta_step, bool) or not isinstance(meta_step, int):
        raise TypeError("meta_step must be an integer")
    if meta_step < 0 or meta_step >= spec.meta_steps:
        raise ValueError("meta_step must lie in [0, meta_steps)")
    if meta_step <= spec.curriculum_hold_steps:
        return 0.0
    if meta_step >= spec.curriculum_full_step:
        return 1.0
    return (meta_step - spec.curriculum_hold_steps) / (
        spec.curriculum_full_step - spec.curriculum_hold_steps
    )


def sample_ccp_instance(meta_step: int, *, generator: torch.Generator) -> CCPInstance:
    """Sample one continuous-box task from an explicit CPU RNG tape.

    Draw order is voltage then base-10 log source rate.  The same task generator
    must be used for every arm at a given training seed to obtain common random
    numbers.
    """

    if not isinstance(generator, torch.Generator) or generator.device.type != "cpu":
        raise TypeError("generator must be an explicit CPU torch.Generator")
    radius = ccp_curriculum_radius(meta_step)
    voltage_unit = float(torch.rand((), generator=generator, dtype=torch.float64).item())
    source_unit = float(torch.rand((), generator=generator, dtype=torch.float64).item())
    voltage = 200.0 + radius * (-70.0 + 140.0 * voltage_unit)
    log_low = math.log10(CCP_SOURCE_RATE_GRID_M3_S[0])
    log_high = math.log10(CCP_SOURCE_RATE_GRID_M3_S[-1])
    log_center = 0.5 * (log_low + log_high)
    log_half_width = 0.5 * (log_high - log_low)
    log_source = log_center + radius * (-log_half_width + 2.0 * log_half_width * source_unit)
    voltage = min(max(voltage, CCP_VOLTAGE_GRID_V[0]), CCP_VOLTAGE_GRID_V[-1])
    source_rate = min(
        max(10.0**log_source, CCP_SOURCE_RATE_GRID_M3_S[0]),
        CCP_SOURCE_RATE_GRID_M3_S[-1],
    )
    return CCPInstance(voltage, source_rate)


def sample_ccp_collocation(
    n_interior: int,
    *,
    generator: torch.Generator,
    dtype: torch.dtype,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Sample fresh raw ``(xi,tau)`` points with shape ``[n_interior,2]``."""

    if isinstance(n_interior, bool) or not isinstance(n_interior, int) or n_interior <= 0:
        raise ValueError("n_interior must be a positive integer")
    if not isinstance(generator, torch.Generator) or generator.device.type != "cpu":
        raise TypeError("generator must be an explicit CPU torch.Generator")
    if dtype not in {torch.float32, torch.float64}:
        raise TypeError("dtype must be torch.float32 or torch.float64")
    return sample_box(
        n_interior,
        (CCP_XI_BOUNDS, CCP_TAU_BOUNDS),
        generator=generator,
        dtype=dtype,
        device=device,
    )


def ccp_source_indicator_numpy(xi: ArrayLike) -> CCPFloatArray:
    """Return the inclusive two-zone source mask, preserving input shape."""

    spatial = np.asarray(xi, dtype=np.float64)
    if spatial.size == 0:
        raise ValueError("xi must contain at least one coordinate")
    if not np.isfinite(spatial).all():
        raise FloatingPointError("xi contains NaN or Inf")
    active = ((spatial >= 0.2) & (spatial <= 0.4)) | ((spatial >= 0.6) & (spatial <= 0.8))
    return active.astype(np.float64, copy=False)


def ccp_source_numpy(xi: ArrayLike, coefficients: CCPDescriptorCoefficients) -> CCPFloatArray:
    """Return nondimensional source values ``S * indicator(xi)``."""

    _validate_coefficients(coefficients)
    return coefficients.source_rate * ccp_source_indicator_numpy(xi)


def ccp_source_indicator_torch(xi: Tensor) -> Tensor:
    """Return the inclusive two-zone mask with ``xi`` shape, dtype, and device."""

    if not isinstance(xi, Tensor) or not xi.is_floating_point() or xi.numel() == 0:
        raise TypeError("xi must be a non-empty floating torch.Tensor")
    if not torch.isfinite(xi).all().item():
        raise FloatingPointError("xi contains NaN or Inf")
    active = ((xi >= 0.2) & (xi <= 0.4)) | ((xi >= 0.6) & (xi <= 0.8))
    return active.to(dtype=xi.dtype)


def ccp_source_torch(xi: Tensor, coefficients: CCPDescriptorCoefficients) -> Tensor:
    """Return nondimensional source values with ``xi`` shape, dtype, and device."""

    _validate_coefficients(coefficients)
    return ccp_source_indicator_torch(xi) * coefficients.source_rate


def ccp_random_tape_seeds(training_seed: int) -> CCPRandomTapeSeeds:
    """Derive arm-independent model, task, and collocation seeds."""

    _validate_seed(training_seed, "training_seed")
    return CCPRandomTapeSeeds(
        training_seed=training_seed,
        model=ccp_derived_seed(training_seed, "model"),
        task=ccp_derived_seed(training_seed, "task"),
        meta_collocation=ccp_derived_seed(training_seed, "meta_collocation"),
    )


def ccp_derived_seed(
    training_seed: int,
    stream: CCPStreamName,
    *,
    cell_index: int | None = None,
) -> int:
    """Derive one stable non-negative 63-bit seed for an independent RNG stream."""

    _validate_seed(training_seed, "training_seed")
    allowed = {
        "model",
        "task",
        "meta_collocation",
        "deploy_initialization",
        "deploy_collocation",
    }
    if stream not in allowed:
        raise ValueError(f"unknown CCP RNG stream {stream!r}")
    if cell_index is not None and cell_index not in CCP_ALL_CELL_INDICES:
        raise ValueError("cell_index must be between 0 and 11")
    payload = {
        "protocol": CCP_CLEANROOM_PROTOCOL_ID,
        "training_seed": training_seed,
        "stream": stream,
        "cell_index": cell_index,
    }
    digest = hashlib.sha256(_canonical_json(payload)).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) % (2**63 - 1)


def make_ccp_cpu_generator(
    training_seed: int,
    stream: CCPStreamName,
    *,
    cell_index: int | None = None,
) -> torch.Generator:
    """Return an explicit CPU generator for one arm-independent stream."""

    generator = torch.Generator(device="cpu")
    generator.manual_seed(ccp_derived_seed(training_seed, stream, cell_index=cell_index))
    return generator


def ccp_task_tape_sha256(instances: Sequence[CCPInstance]) -> str:
    """Hash an ordered task tape using exact hexadecimal floating-point values."""

    if isinstance(instances, str | bytes) or not isinstance(instances, Sequence):
        raise TypeError("instances must be a sequence of CCPInstance values")
    values = tuple(instances)
    if not values or any(not isinstance(value, CCPInstance) for value in values):
        raise ValueError("instances must contain at least one CCPInstance")
    payload = {
        "protocol": CCP_CLEANROOM_PROTOCOL_ID,
        "instances": [
            {
                "cell_index": value.cell_index,
                "voltage_v": float(value.voltage_v).hex(),
                "source_rate_m3_s": float(value.source_rate_m3_s).hex(),
            }
            for value in values
        ],
    }
    return hashlib.sha256(_canonical_json(payload)).hexdigest()


def ccp_collocation_tape_sha256(coordinates: Tensor) -> str:
    """Hash one raw ``(xi,tau)`` tensor including shape, dtype, and exact bytes."""

    if not isinstance(coordinates, Tensor) or coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError("coordinates must be a torch.Tensor with shape [n,2]")
    if coordinates.dtype not in {torch.float32, torch.float64}:
        raise TypeError("coordinates must have float32 or float64 dtype")
    if coordinates.shape[0] == 0 or not torch.isfinite(coordinates).all().item():
        raise FloatingPointError("coordinates must be non-empty and finite")
    cpu = coordinates.detach().to(device="cpu").contiguous()
    header = {
        "protocol": CCP_CLEANROOM_PROTOCOL_ID,
        "shape": list(cpu.shape),
        "dtype": str(cpu.dtype),
        "axes": ["xi", "tau"],
    }
    digest = hashlib.sha256(_canonical_json(header))
    digest.update(cpu.numpy().tobytes(order="C"))
    return digest.hexdigest()


def ccp_residual_contract(instance: CCPInstance) -> Mapping[str, object]:
    """Return immutable metadata for the conservative two-residual contract.

    The drift entry is deliberately represented as ``d_xi(N*d_xi(Phi))`` and
    must not be replaced by an independently differentiated descriptor
    approximation in the training residual.
    """

    if not isinstance(instance, CCPInstance):
        raise TypeError("instance must be a CCPInstance")
    coefficients = instance.coefficients
    return MappingProxyType(
        {
            "coordinate_order": ("xi", "tau"),
            "field_order": CCP_FIELD_NAMES,
            "residual_order": CCP_RESIDUAL_NAMES,
            "continuity": "N_tau - a_D*N_xixi + a_mu*d_xi(N*Phi_xi) - S(xi)",
            "poisson": "Phi_xixi - beta*(N-1)",
            "source_zones": CCP_SOURCE_ZONES,
            "coefficients": MappingProxyType(
                {
                    "a_D": coefficients.diffusion,
                    "a_mu": coefficients.mobility,
                    "beta": coefficients.poisson_coupling,
                    "S": coefficients.source_rate,
                }
            ),
        }
    )


def _cell_controls(index: int) -> tuple[float, float]:
    source_count = len(CCP_SOURCE_RATE_GRID_M3_S)
    voltage = CCP_VOLTAGE_GRID_V[index // source_count]
    source_rate = CCP_SOURCE_RATE_GRID_M3_S[index % source_count]
    return voltage, source_rate


def _validate_coefficients(coefficients: CCPDescriptorCoefficients) -> None:
    if not isinstance(coefficients, CCPDescriptorCoefficients):
        raise TypeError("coefficients must be a CCPDescriptorCoefficients")
    for name in ("diffusion", "mobility", "poisson_coupling", "source_rate"):
        value = getattr(coefficients, name)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")


def _validate_seed(seed: int, name: str) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _jsonable_dataclass(value: object) -> dict[str, object]:
    raw = asdict(value)
    return {
        key: (
            float(item).hex()
            if isinstance(item, float)
            else list(item)
            if isinstance(item, tuple)
            else item
        )
        for key, item in raw.items()
    }


def _canonical_json(payload: Mapping[str, object]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _canonical_payload_sha256(payload: Mapping[str, object]) -> str:
    return hashlib.sha256(_canonical_json(payload)).hexdigest()
