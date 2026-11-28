"""Fixed protocol for the two-field Fisher--KPP experiments.

Coordinates use nondimensional ``(x, t)`` order with ``x in [0, 1)`` periodic and
``t in [0, 1]``. Field arrays use ``[..., 2]`` order ``(u, v)``. A grouped
meta-training draw samples one set of six local coefficients, two one-way coupling
magnitudes, and one interior collocation tape. The uncoupled and both one-way
tasks reuse the local coefficients and the exact same collocation batch."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from types import MappingProxyType
from typing import Literal, TypeAlias

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray
from torch import Tensor

from .descriptors import (
    CoefficientLayout,
    CoefficientSlot,
    GraphFeatureSchema,
    OperatorGraphData,
    ScalarStatistics,
    TermSetData,
    coefficient_vector,
    operator_graph_data,
    owned_term_set_data,
    term_set_data,
)
from .families import FisherKPPCoefficients, build_fisher_kpp_spec
from .ir import PDESpec
from .physics import PhysicsBatch, PredictionTransform, hard_initial_condition_transform
from .sampling import sample_xt_physics_batch
from .training import PhysicsTask

CLEAN_ROOM_FISHER_PROTOCOL_ID = "fisher-kpp-clean-room-v1-not-paper"
"""Stable label required in every task and tape hash produced by this module."""

FISHER_X_BOUNDS = (0.0, 1.0)
FISHER_T_BOUNDS = (0.0, 1.0)
FISHER_PERIODIC_AXES = (0,)
FISHER_FIELD_NAMES = ("u", "v")

FISHER_EPSILON_BOUNDS = (0.005, 0.02)
FISHER_ADVECTION_BOUNDS = (0.2, 0.8)
FISHER_REACTION_BOUNDS = (0.8, 1.6)
FISHER_KAPPA_BOUNDS = (0.1, 0.4)

FisherCoefficientTuple: TypeAlias = tuple[
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
]
FisherDescriptorName = Literal[
    "vector_nomask", "vector_mask", "term_set", "term_set_owned", "graph"
]
FisherDescriptor: TypeAlias = Tensor | TermSetData | OperatorGraphData


class FisherStructure(StrEnum):
    """Structural coupling state in the clean-room Fisher--KPP family."""

    UNCOUPLED = "uncoupled"
    V_TO_U = "v_to_u"
    U_TO_V = "u_to_v"
    TWO_WAY = "two_way"


FISHER_META_STRUCTURES = (
    FisherStructure.UNCOUPLED,
    FisherStructure.V_TO_U,
    FisherStructure.U_TO_V,
)

_FISHER_VECTOR_SLOTS = (
    CoefficientSlot("epsilon_u", "log10"),
    CoefficientSlot("a_u", "identity"),
    CoefficientSlot("rho_u", "identity"),
    CoefficientSlot("kappa_uv", "identity"),
    CoefficientSlot("epsilon_v", "log10"),
    CoefficientSlot("a_v", "identity"),
    CoefficientSlot("rho_v", "identity"),
    CoefficientSlot("kappa_vu", "identity"),
)

FISHER_COEFFICIENT_LAYOUT_NO_MASK = CoefficientLayout(_FISHER_VECTOR_SLOTS)
"""Eight-slot clean-room layout in ``u, coupling, v, coupling`` order."""

FISHER_COEFFICIENT_LAYOUT_WITH_MASK = CoefficientLayout(
    _FISHER_VECTOR_SLOTS,
    include_presence_mask=True,
)
"""Diagnostic 16-value layout: eight standardized values then eight masks."""

FISHER_GRAPH_SCHEMA = GraphFeatureSchema(max_fields=2, n_coordinates=2)
"""Fixed node-feature schema for two fields and coordinates ``(x, t)``."""

FISHER_FACTOR_VOCABULARY = tuple(
    (field, orders) for field in FISHER_FIELD_NAMES for orders in ((0, 0), (1, 0), (2, 0), (0, 1))
)
"""Factor-count columns: u, u_x, u_xx, u_t, v, v_x, v_xx, v_t."""


def _uniform_statistics(bounds: tuple[float, float]) -> ScalarStatistics:
    low, high = bounds
    return ScalarStatistics(
        mean=(low + high) / 2.0,
        standard_deviation=(high - low) / math.sqrt(12.0),
    )


def _log10_uniform_statistics(bounds: tuple[float, float]) -> ScalarStatistics:
    low, high = (math.log10(value) for value in bounds)
    return _uniform_statistics((low, high))


FISHER_ACTIVE_VALUE_STATISTICS: Mapping[str, ScalarStatistics] = MappingProxyType(
    {
        "epsilon_u": _log10_uniform_statistics(FISHER_EPSILON_BOUNDS),
        "a_u": _uniform_statistics(FISHER_ADVECTION_BOUNDS),
        "rho_u": _uniform_statistics(FISHER_REACTION_BOUNDS),
        "kappa_uv": _uniform_statistics(FISHER_KAPPA_BOUNDS),
        "epsilon_v": _log10_uniform_statistics(FISHER_EPSILON_BOUNDS),
        "a_v": _uniform_statistics(FISHER_ADVECTION_BOUNDS),
        "rho_v": _uniform_statistics(FISHER_REACTION_BOUNDS),
        "kappa_vu": _uniform_statistics(FISHER_KAPPA_BOUNDS),
    }
)
"""Population moments after each slot's declared transform over active values."""


FISHER_HELD_TWO_WAY_TUPLES: tuple[FisherCoefficientTuple, ...] = (
    (0.008, 0.25, 0.90, 0.15, 0.018, 0.65, 1.50, 0.35),
    (0.015, 0.55, 1.40, 0.32, 0.006, 0.30, 1.00, 0.18),
    (0.010, 0.75, 1.20, 0.25, 0.012, 0.45, 1.30, 0.40),
    (0.017, 0.40, 1.55, 0.38, 0.009, 0.70, 0.85, 0.22),
)
"""Four locked held tuples ordered ``eps_u,a_u,rho_u,k_uv,eps_v,a_v,rho_v,k_vu``."""


def _structure_from_coefficients(coefficients: FisherKPPCoefficients) -> FisherStructure:
    has_v_to_u = coefficients.coupling_v_to_u is not None
    has_u_to_v = coefficients.coupling_u_to_v is not None
    if has_v_to_u and has_u_to_v:
        return FisherStructure.TWO_WAY
    if has_v_to_u:
        return FisherStructure.V_TO_U
    if has_u_to_v:
        return FisherStructure.U_TO_V
    return FisherStructure.UNCOUPLED


@dataclass(frozen=True, slots=True)
class FisherInstance:
    """One validated clean-room task with explicit coupling structure.

    Coefficients are nondimensional.  ``task_id`` is derived from the complete
    coefficient payload and therefore changes when any coefficient changes.
    """

    structure: FisherStructure
    coefficients: FisherKPPCoefficients

    def __post_init__(self) -> None:
        if not isinstance(self.structure, FisherStructure):
            raise TypeError("structure must be a FisherStructure")
        if not isinstance(self.coefficients, FisherKPPCoefficients):
            raise TypeError("coefficients must be FisherKPPCoefficients")
        inferred = _structure_from_coefficients(self.coefficients)
        if inferred is not self.structure:
            raise ValueError(
                f"Declared structure {self.structure.value!r} disagrees with "
                f"coupling presence {inferred.value!r}"
            )
        # The family builder performs finite/positivity validation for every
        # active coefficient and catches a malformed instance immediately.
        build_fisher_kpp_spec(self.coefficients)

    @property
    def task_id(self) -> str:
        """Return a stable ID containing structure and a coefficient digest."""

        digest = fisher_task_tape_sha256((self,))[:16]
        return f"{CLEAN_ROOM_FISHER_PROTOCOL_ID}::{self.structure.value}::{digest}"

    def specification(self) -> PDESpec:
        """Build the shared descriptor/residual IR with clean-room metadata."""

        spec = build_fisher_kpp_spec(self.coefficients)
        metadata = dict(spec.metadata)
        metadata.update(
            {
                "domain": "clean-room x in [0,1) periodic; t in [0,1]",
                "coefficient_box": "clean-room distributions in fisher_protocols.py",
                "condition_enforcement": "periodic x encoding and hard initial transform",
                "protocol": CLEAN_ROOM_FISHER_PROTOCOL_ID,
            }
        )
        return replace(spec, metadata=metadata)


@dataclass(frozen=True, slots=True)
class FisherGroupedDraw:
    """One coefficient/collocation tape shared by the three meta structures.

    ``instances`` is ordered as ``uncoupled, v_to_u, u_to_v``.  ``collocation``
    contains one interior-only ``(x,t)`` batch.  Initial conditions and spatial
    periodicity are imposed hard, so this protocol does not sample redundant
    condition points.
    """

    instances: tuple[FisherInstance, ...]
    collocation: PhysicsBatch

    def __post_init__(self) -> None:
        structures = tuple(instance.structure for instance in self.instances)
        if structures != FISHER_META_STRUCTURES:
            raise ValueError("instances must be ordered uncoupled, v_to_u, u_to_v exactly")
        if not isinstance(self.collocation, PhysicsBatch):
            raise TypeError("collocation must be a PhysicsBatch")
        if self.collocation.interior.shape[1] != 2:
            raise ValueError("Fisher collocation coordinates must have shape [n,2]")
        if any(
            value is not None
            for value in (
                self.collocation.initial,
                self.collocation.periodic_left,
                self.collocation.periodic_right,
            )
        ):
            raise ValueError("Hard-condition Fisher tapes must contain interior points only")
        local = tuple(_local_coefficients(instance.coefficients) for instance in self.instances)
        if len(set(local)) != 1:
            raise ValueError("All grouped structures must share the six local coefficients")

    @property
    def task_tape_sha256(self) -> str:
        """Return the canonical coefficient/structure tape digest."""

        return fisher_task_tape_sha256(self.instances)

    @property
    def collocation_tape_sha256(self) -> str:
        """Return the exact tensor tape digest."""

        return fisher_collocation_tape_sha256(self.collocation)


def fisher_coefficients_from_ordered_tuple(values: Sequence[float]) -> FisherKPPCoefficients:
    """Convert the locked public eight-slot order into the family dataclass.

    The input order is ``eps_u, a_u, rho_u, kappa_uv, eps_v, a_v, rho_v,
    kappa_vu``.  This differs from the internal dataclass field order, so explicit
    named construction prevents a silent coupling permutation.
    """

    if isinstance(values, str | bytes) or len(values) != 8:
        raise ValueError("Fisher coefficient tuple must contain exactly eight values")
    converted = tuple(float(value) for value in values)
    if not all(math.isfinite(value) for value in converted):
        raise ValueError("Fisher coefficient tuple must be finite")
    coefficients = FisherKPPCoefficients(
        epsilon_u=converted[0],
        advection_u=converted[1],
        reaction_u=converted[2],
        coupling_v_to_u=converted[3],
        epsilon_v=converted[4],
        advection_v=converted[5],
        reaction_v=converted[6],
        coupling_u_to_v=converted[7],
    )
    build_fisher_kpp_spec(coefficients)
    return coefficients


def held_two_way_fisher_instances() -> tuple[FisherInstance, ...]:
    """Return the four immutable held tasks in their declared tuple order."""

    return tuple(
        FisherInstance(
            FisherStructure.TWO_WAY,
            fisher_coefficients_from_ordered_tuple(values),
        )
        for values in FISHER_HELD_TWO_WAY_TUPLES
    )


def fisher_initial_condition_numpy(x: ArrayLike) -> NDArray[np.float64]:
    """Evaluate both locked initial fields at spatial points ``x[n]``.

    Returns a finite float64 array ``[n,2]`` ordered ``(u,v)``.  The formula is
    one-periodic, so evaluating both 0 and 1 produces identical rows.
    """

    spatial = np.asarray(x, dtype=np.float64)
    if spatial.ndim == 2 and spatial.shape[1] == 1:
        spatial = spatial[:, 0]
    if spatial.ndim != 1 or spatial.size == 0:
        raise ValueError("x must have shape [n] or [n,1] with n > 0")
    if not np.isfinite(spatial).all():
        raise FloatingPointError("x contains NaN or Inf")
    u = 0.35 + 0.20 * np.sin(2.0 * np.pi * spatial)
    u += 0.08 * np.cos(4.0 * np.pi * spatial + 0.3)
    v = 0.30 + 0.18 * np.cos(2.0 * np.pi * spatial + 0.4)
    v -= 0.06 * np.sin(6.0 * np.pi * spatial)
    result = np.stack((u, v), axis=1).astype(np.float64, copy=False)
    if not np.isfinite(result).all():
        raise FloatingPointError("Fisher initial condition contains NaN or Inf")
    return result


def fisher_initial_condition_torch(x: Tensor) -> Tensor:
    """Evaluate both initial fields, preserving floating dtype and device.

    ``x`` must have shape ``[n]`` or ``[n,1]``.  The result has shape ``[n,2]``
    and follows field order ``(u,v)``.
    """

    if not isinstance(x, Tensor) or not x.is_floating_point():
        raise TypeError("x must be a floating torch.Tensor")
    spatial = x
    if spatial.ndim == 2 and spatial.shape[1] == 1:
        spatial = spatial[:, 0]
    if spatial.ndim != 1 or spatial.numel() == 0:
        raise ValueError("x must have shape [n] or [n,1] with n > 0")
    if not torch.isfinite(spatial).all().item():
        raise FloatingPointError("x contains NaN or Inf")
    u = 0.35 + 0.20 * torch.sin(2.0 * torch.pi * spatial)
    u = u + 0.08 * torch.cos(4.0 * torch.pi * spatial + 0.3)
    v = 0.30 + 0.18 * torch.cos(2.0 * torch.pi * spatial + 0.4)
    v = v - 0.06 * torch.sin(6.0 * torch.pi * spatial)
    result = torch.stack((u, v), dim=1)
    if not torch.isfinite(result).all().item():
        raise FloatingPointError("Fisher initial condition contains NaN or Inf")
    return result


def fisher_initial_target_torch(coordinates: Tensor) -> Tensor:
    """Return hard-IC targets ``[n,2]`` from coordinates ``[n,2]`` in ``(x,t)`` order."""

    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError("coordinates must have shape [n,2] in (x,t) order")
    return fisher_initial_condition_torch(coordinates[:, 0])


def make_fisher_hard_initial_transform() -> PredictionTransform:
    """Return the locked transform ``field = field0(x) + t * raw(x,t)``."""

    return hard_initial_condition_transform(
        fisher_initial_target_torch,
        time_axis=1,
        initial_time=FISHER_T_BOUNDS[0],
    )


def make_fisher_descriptor(
    spec: PDESpec,
    descriptor_name: FisherDescriptorName,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> FisherDescriptor:
    """Construct one of the four locked descriptors from the shared Fisher IR.

    Vector outputs have shape ``[8]`` without a mask and ``[16]`` with a mask.
    Plain term-set output has width six; ownership-aware tokens have width
    sixteen. Graph nodes have feature width twelve.
    """

    if not isinstance(spec, PDESpec):
        raise TypeError("spec must be a PDESpec")
    if spec.fields != FISHER_FIELD_NAMES or spec.coordinate_names != ("x", "t"):
        raise ValueError("Fisher descriptors require fields (u,v) and coordinates (x,t)")
    if not isinstance(dtype, torch.dtype) or not torch.empty((), dtype=dtype).is_floating_point():
        raise TypeError("dtype must be a floating torch dtype")
    if descriptor_name == "vector_nomask":
        return coefficient_vector(
            spec,
            FISHER_COEFFICIENT_LAYOUT_NO_MASK,
            FISHER_ACTIVE_VALUE_STATISTICS,
            dtype=dtype,
            device=device,
        )
    if descriptor_name == "vector_mask":
        return coefficient_vector(
            spec,
            FISHER_COEFFICIENT_LAYOUT_WITH_MASK,
            FISHER_ACTIVE_VALUE_STATISTICS,
            dtype=dtype,
            device=device,
        )
    if descriptor_name == "term_set":
        return term_set_data(spec, dtype=dtype, device=device)
    if descriptor_name == "term_set_owned":
        return owned_term_set_data(spec, FISHER_FACTOR_VOCABULARY, dtype=dtype, device=device)
    if descriptor_name == "graph":
        return operator_graph_data(spec, FISHER_GRAPH_SCHEMA, dtype=dtype, device=device)
    raise ValueError(f"Unknown Fisher descriptor {descriptor_name!r}")


def sample_grouped_fisher_draw(
    *,
    n_interior: int,
    generator: torch.Generator,
    dtype: torch.dtype,
    device: torch.device | str,
) -> FisherGroupedDraw:
    """Sample one matched three-structure coefficient and collocation tape.

    Local coefficients are shared exactly.  The two active one-way couplings are
    independent uniform draws.  Collocation coordinates have shape
    ``[n_interior,2]`` and are sampled once, after all coefficient draws.
    """

    if isinstance(n_interior, bool) or not isinstance(n_interior, int) or n_interior <= 0:
        raise ValueError("n_interior must be a positive integer")
    if not isinstance(generator, torch.Generator) or generator.device.type != "cpu":
        raise TypeError("generator must be an explicit CPU torch.Generator")
    if dtype not in {torch.float32, torch.float64}:
        raise TypeError("dtype must be torch.float32 or torch.float64")

    epsilon_u = _sample_log_uniform(FISHER_EPSILON_BOUNDS, generator)
    advection_u = _sample_uniform(FISHER_ADVECTION_BOUNDS, generator)
    reaction_u = _sample_uniform(FISHER_REACTION_BOUNDS, generator)
    epsilon_v = _sample_log_uniform(FISHER_EPSILON_BOUNDS, generator)
    advection_v = _sample_uniform(FISHER_ADVECTION_BOUNDS, generator)
    reaction_v = _sample_uniform(FISHER_REACTION_BOUNDS, generator)
    kappa_uv = _sample_uniform(FISHER_KAPPA_BOUNDS, generator)
    kappa_vu = _sample_uniform(FISHER_KAPPA_BOUNDS, generator)

    def coefficients(
        coupling_v_to_u: float | None,
        coupling_u_to_v: float | None,
    ) -> FisherKPPCoefficients:
        return FisherKPPCoefficients(
            epsilon_u=epsilon_u,
            advection_u=advection_u,
            reaction_u=reaction_u,
            epsilon_v=epsilon_v,
            advection_v=advection_v,
            reaction_v=reaction_v,
            coupling_v_to_u=coupling_v_to_u,
            coupling_u_to_v=coupling_u_to_v,
        )

    instances = (
        FisherInstance(FisherStructure.UNCOUPLED, coefficients(None, None)),
        FisherInstance(FisherStructure.V_TO_U, coefficients(kappa_uv, None)),
        FisherInstance(FisherStructure.U_TO_V, coefficients(None, kappa_vu)),
    )
    collocation = sample_xt_physics_batch(
        n_interior=n_interior,
        n_initial=0,
        n_periodic=0,
        x_bounds=FISHER_X_BOUNDS,
        t_bounds=FISHER_T_BOUNDS,
        generator=generator,
        dtype=dtype,
        device=device,
    )
    return FisherGroupedDraw(instances, collocation)


def make_fisher_task(
    instance: FisherInstance,
    descriptor_name: FisherDescriptorName,
    collocation: PhysicsBatch,
    *,
    dtype: torch.dtype,
    device: torch.device | str,
) -> PhysicsTask:
    """Create one descriptor-aligned hard-IC task over a fixed collocation tape."""

    if not isinstance(instance, FisherInstance):
        raise TypeError("instance must be a FisherInstance")
    if not isinstance(collocation, PhysicsBatch):
        raise TypeError("collocation must be a PhysicsBatch")
    if collocation.interior.shape[1] != 2:
        raise ValueError("Fisher collocation coordinates must have shape [n,2]")
    spec = instance.specification()
    descriptor = make_fisher_descriptor(
        spec,
        descriptor_name,
        dtype=dtype,
        device=device,
    )

    def fixed_batch(_generator: torch.Generator) -> PhysicsBatch:
        return collocation

    return PhysicsTask(
        name=instance.task_id,
        spec=spec,
        descriptor=descriptor,
        sample_batch=fixed_batch,
        initial_target=fisher_initial_target_torch,
        prediction_transform=make_fisher_hard_initial_transform(),
    )


def make_grouped_fisher_tasks(
    draw: FisherGroupedDraw,
    descriptor_name: FisherDescriptorName,
    *,
    dtype: torch.dtype,
    device: torch.device | str,
) -> Mapping[str, PhysicsTask]:
    """Return the three tasks keyed by stable group name and sharing one batch."""

    if not isinstance(draw, FisherGroupedDraw):
        raise TypeError("draw must be a FisherGroupedDraw")
    return {
        instance.structure.value: make_fisher_task(
            instance,
            descriptor_name,
            draw.collocation,
            dtype=dtype,
            device=device,
        )
        for instance in draw.instances
    }


def fisher_task_tape_sha256(instances: Sequence[FisherInstance]) -> str:
    """Hash an ordered clean-room task tape using exact hexadecimal floats."""

    if isinstance(instances, str | bytes) or not isinstance(instances, Sequence):
        raise TypeError("instances must be a sequence of FisherInstance values")
    materialized = tuple(instances)
    if not materialized or any(not isinstance(value, FisherInstance) for value in materialized):
        raise ValueError("instances must contain at least one FisherInstance")
    payload = {
        "protocol": CLEAN_ROOM_FISHER_PROTOCOL_ID,
        "instances": [
            {
                "structure": instance.structure.value,
                "coefficients": _coefficient_payload(instance.coefficients),
            }
            for instance in materialized
        ],
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def fisher_collocation_tape_sha256(batch: PhysicsBatch) -> str:
    """Hash shapes, dtypes, and exact bytes of a Fisher ``PhysicsBatch`` tape."""

    if not isinstance(batch, PhysicsBatch):
        raise TypeError("batch must be a PhysicsBatch")
    digest = hashlib.sha256()
    digest.update(CLEAN_ROOM_FISHER_PROTOCOL_ID.encode("ascii"))
    for name, tensor in (
        ("interior", batch.interior),
        ("initial", batch.initial),
        ("periodic_left", batch.periodic_left),
        ("periodic_right", batch.periodic_right),
    ):
        digest.update(name.encode("ascii"))
        if tensor is None:
            digest.update(b"none")
            continue
        if tensor.dtype not in {torch.float32, torch.float64}:
            raise TypeError("Collocation tape tensors must be float32 or float64")
        cpu = tensor.detach().to(device="cpu").contiguous()
        header = {
            "dtype": str(cpu.dtype),
            "shape": list(cpu.shape),
        }
        digest.update(json.dumps(header, sort_keys=True, separators=(",", ":")).encode("ascii"))
        digest.update(cpu.numpy().tobytes(order="C"))
    return digest.hexdigest()


def _local_coefficients(coefficients: FisherKPPCoefficients) -> tuple[float, ...]:
    return (
        coefficients.epsilon_u,
        coefficients.advection_u,
        coefficients.reaction_u,
        coefficients.epsilon_v,
        coefficients.advection_v,
        coefficients.reaction_v,
    )


def _coefficient_payload(coefficients: FisherKPPCoefficients) -> Mapping[str, str | None]:
    return {
        "epsilon_u": float(coefficients.epsilon_u).hex(),
        "a_u": float(coefficients.advection_u).hex(),
        "rho_u": float(coefficients.reaction_u).hex(),
        "kappa_uv": (
            None
            if coefficients.coupling_v_to_u is None
            else float(coefficients.coupling_v_to_u).hex()
        ),
        "epsilon_v": float(coefficients.epsilon_v).hex(),
        "a_v": float(coefficients.advection_v).hex(),
        "rho_v": float(coefficients.reaction_v).hex(),
        "kappa_vu": (
            None
            if coefficients.coupling_u_to_v is None
            else float(coefficients.coupling_u_to_v).hex()
        ),
    }


def _sample_uniform(bounds: tuple[float, float], generator: torch.Generator) -> float:
    low, high = bounds
    unit = float(torch.rand((), generator=generator, dtype=torch.float64).item())
    return low + (high - low) * unit


def _sample_log_uniform(bounds: tuple[float, float], generator: torch.Generator) -> float:
    low, high = (math.log10(value) for value in bounds)
    return 10.0 ** _sample_uniform((low, high), generator)
