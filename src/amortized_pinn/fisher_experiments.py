"""Fisher--KPP training, adaptation, and evaluation.

The experiment settings are defined in :mod:`amortized_pinn.fisher_protocols`
and the Fisher JSON configurations under ``configs/``. Space and
time are nondimensional, coordinates have shape ``[n, 2]`` in ``(x, t)`` order,
and field arrays have shape ``[..., 2]`` in ``(u, v)`` order.

The public JSON parser requires every accepted key and rejects unknown keys.
The evidence profile checks the fixed model, optimization, seed, task-count,
and reference settings. Raw output is one atomically written JSON file per
arm and independent training seed."""

from __future__ import annotations

import hashlib
import hmac
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch
from torch import Tensor

from .backbone import CoordinateEncoding, SharedFactorizedPINN
from .fisher_protocols import (
    CLEAN_ROOM_FISHER_PROTOCOL_ID,
    FISHER_GRAPH_SCHEMA,
    FISHER_META_STRUCTURES,
    FisherDescriptorName,
    FisherInstance,
    fisher_collocation_tape_sha256,
    fisher_initial_condition_numpy,
    held_two_way_fisher_instances,
    make_fisher_hard_initial_transform,
    make_fisher_task,
    make_grouped_fisher_tasks,
    sample_grouped_fisher_draw,
)
from .fisher_reference import (
    FisherReferenceConfig,
    FisherReferenceSolution,
    fisher_periodic_grid,
    solve_fisher_reference,
)
from .metrics import fieldwise_relative_l2, oracle_trajectory_metrics
from .model_factory import ArmConfig, DescriptorArmModel, build_model_arm, count_parameters
from .physics import LossWeights, PhysicsBatch
from .replication import derive_seed
from .sampling import sample_xt_physics_batch
from .training import (
    PhysicsTask,
    TrainingHistory,
    deploy,
    encode_descriptor,
    meta_train_grouped,
)

FisherArm = Literal[
    "vector_nomask",
    "vector_mask",
    "term_set",
    "term_set_owned",
    "graph_m0",
    "graph_m2",
    "scratch",
]
DTypeName = Literal["float32", "float64"]
ProfileName = Literal["smoke", "evidence", "replication", "ownership"]
ReferenceCallback = Callable[
    [FisherInstance, FisherReferenceConfig, np.ndarray], FisherReferenceSolution
]

FISHER_ARMS: tuple[FisherArm, ...] = (
    "vector_nomask",
    "vector_mask",
    "term_set",
    "graph_m0",
    "graph_m2",
    "scratch",
)
FISHER_EVIDENCE_SEEDS = (101, 202, 303, 404, 505)
FISHER_SUPPORTED_ARMS: tuple[FisherArm, ...] = (*FISHER_ARMS, "term_set_owned")
FISHER_REPLICATION_SEEDS = tuple(range(10))
_REFERENCE_HASH_SCHEMA = "amortized-pinn-fisher-reference-v1"
_FISHER_CODE_MODULE_FILENAMES = (
    "backbone.py",
    "descriptors.py",
    "encoders.py",
    "families.py",
    "fisher_experiments.py",
    "fisher_protocols.py",
    "fisher_reference.py",
    "ir.py",
    "metrics.py",
    "model_factory.py",
    "physics.py",
    "replication.py",
    "sampling.py",
    "training.py",
)
_TOP_LEVEL_KEYS = {
    "schema_version",
    "experiment_name",
    "profile",
    "protocol_id",
    "arms",
    "training_seeds",
    "model",
    "meta_training",
    "deployment",
    "reference",
    "dtype",
    "device",
    "evaluation_batch_size",
    "deterministic",
    "torch_num_threads",
}


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _nonnegative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _finite_float(value: object, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a real scalar")
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0.0):
        qualifier = "finite and positive" if positive else "finite"
        raise ValueError(f"{name} must be {qualifier}")
    return result


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise TypeError(f"{name} must be a JSON object with string keys")
    return cast(Mapping[str, object], value)


def _exact_keys(value: Mapping[str, object], expected: set[str], name: str) -> None:
    missing = sorted(expected - set(value))
    extra = sorted(set(value) - expected)
    if missing or extra:
        raise ValueError(f"{name} keys differ: missing={missing}, unknown={extra}")


def _string(value: Mapping[str, object], key: str) -> str:
    candidate = value[key]
    if not isinstance(candidate, str) or not candidate:
        raise ValueError(f"{key} must be a non-empty string")
    return candidate


def _sequence(value: object, name: str) -> Sequence[object]:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a JSON array")
    return value


@dataclass(frozen=True, slots=True)
class FisherModelConfig:
    """Explicit descriptor/backbone architecture for the clean-room family."""

    backbone_width: int
    hidden_layers: int
    graph_encoder_width: int
    encoder_width_bounds: tuple[int, int]
    max_parameter_relative_mismatch: float
    periodic_axes: tuple[int, ...]
    coordinate_frequencies: tuple[float, ...]
    activation: Literal["tanh", "gelu"]
    basis_initialization: Literal["orthogonal", "uniform_scaled"]
    scratch_code_initial_value: float

    def __post_init__(self) -> None:
        for name in ("backbone_width", "hidden_layers", "graph_encoder_width"):
            _positive_int(getattr(self, name), f"model.{name}")
        if (
            len(self.encoder_width_bounds) != 2
            or self.encoder_width_bounds[0] <= 0
            or self.encoder_width_bounds[0] > self.encoder_width_bounds[1]
        ):
            raise ValueError("model.encoder_width_bounds must be increasing positive integers")
        mismatch = _finite_float(
            self.max_parameter_relative_mismatch,
            "model.max_parameter_relative_mismatch",
            positive=True,
        )
        if mismatch > 0.01:
            raise ValueError("Descriptor parameter mismatch may not exceed 1%")
        if self.periodic_axes != (0,):
            raise ValueError("Fisher clean-room model requires periodic_axes=[0]")
        if not self.coordinate_frequencies or any(
            not math.isfinite(value) or value <= 0.0 for value in self.coordinate_frequencies
        ):
            raise ValueError("model.coordinate_frequencies must be finite and positive")
        if self.activation not in {"tanh", "gelu"}:
            raise ValueError("model.activation must be tanh or gelu")
        if self.basis_initialization not in {"orthogonal", "uniform_scaled"}:
            raise ValueError("Unsupported model.basis_initialization")
        _finite_float(self.scratch_code_initial_value, "model.scratch_code_initial_value")

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> FisherModelConfig:
        """Parse an exact model object without filling omitted values."""

        keys = {
            "backbone_width",
            "hidden_layers",
            "graph_encoder_width",
            "encoder_width_bounds",
            "max_parameter_relative_mismatch",
            "periodic_axes",
            "coordinate_frequencies",
            "activation",
            "basis_initialization",
            "scratch_code_initial_value",
        }
        _exact_keys(value, keys, "model")
        bounds = _sequence(value["encoder_width_bounds"], "model.encoder_width_bounds")
        axes = _sequence(value["periodic_axes"], "model.periodic_axes")
        frequencies = _sequence(value["coordinate_frequencies"], "model.coordinate_frequencies")
        if len(bounds) != 2:
            raise ValueError("model.encoder_width_bounds must contain two integers")
        return cls(
            backbone_width=_positive_int(value["backbone_width"], "model.backbone_width"),
            hidden_layers=_positive_int(value["hidden_layers"], "model.hidden_layers"),
            graph_encoder_width=_positive_int(
                value["graph_encoder_width"], "model.graph_encoder_width"
            ),
            encoder_width_bounds=(
                _positive_int(bounds[0], "model.encoder_width_bounds[0]"),
                _positive_int(bounds[1], "model.encoder_width_bounds[1]"),
            ),
            max_parameter_relative_mismatch=_finite_float(
                value["max_parameter_relative_mismatch"],
                "model.max_parameter_relative_mismatch",
                positive=True,
            ),
            periodic_axes=tuple(
                _nonnegative_int(item, f"model.periodic_axes[{index}]")
                for index, item in enumerate(axes)
            ),
            coordinate_frequencies=tuple(
                _finite_float(
                    item,
                    f"model.coordinate_frequencies[{index}]",
                    positive=True,
                )
                for index, item in enumerate(frequencies)
            ),
            activation=cast(Literal["tanh", "gelu"], _string(value, "activation")),
            basis_initialization=cast(
                Literal["orthogonal", "uniform_scaled"],
                _string(value, "basis_initialization"),
            ),
            scratch_code_initial_value=_finite_float(
                value["scratch_code_initial_value"],
                "model.scratch_code_initial_value",
            ),
        )

    def as_dict(self) -> dict[str, object]:
        """Return a canonical JSON-compatible model object."""

        return {
            "backbone_width": self.backbone_width,
            "hidden_layers": self.hidden_layers,
            "graph_encoder_width": self.graph_encoder_width,
            "encoder_width_bounds": list(self.encoder_width_bounds),
            "max_parameter_relative_mismatch": self.max_parameter_relative_mismatch,
            "periodic_axes": list(self.periodic_axes),
            "coordinate_frequencies": list(self.coordinate_frequencies),
            "activation": self.activation,
            "basis_initialization": self.basis_initialization,
            "scratch_code_initial_value": self.scratch_code_initial_value,
        }


@dataclass(frozen=True, slots=True)
class FisherOptimizationConfig:
    """Explicit Adam, sampling, and reporting controls.

    Recovery is an auditable same-seed full retry, not optimizer-state resume,
    so this public configuration intentionally exposes no checkpoint interval.
    """

    steps: int
    learning_rate: float
    n_interior: int
    report_every: int
    gradient_clip_norm: float
    orthogonality_weight: float

    def __post_init__(self) -> None:
        for name in ("steps", "n_interior", "report_every"):
            _positive_int(getattr(self, name), name)
        _finite_float(self.learning_rate, "learning_rate", positive=True)
        _finite_float(self.gradient_clip_norm, "gradient_clip_norm", positive=True)
        value = _finite_float(self.orthogonality_weight, "orthogonality_weight")
        if value < 0.0:
            raise ValueError("orthogonality_weight must be non-negative")

    @classmethod
    def from_mapping(cls, value: Mapping[str, object], name: str) -> FisherOptimizationConfig:
        """Parse one exact optimization object."""

        keys = {
            "steps",
            "learning_rate",
            "n_interior",
            "report_every",
            "gradient_clip_norm",
            "orthogonality_weight",
        }
        _exact_keys(value, keys, name)
        return cls(
            steps=_positive_int(value["steps"], f"{name}.steps"),
            learning_rate=_finite_float(
                value["learning_rate"], f"{name}.learning_rate", positive=True
            ),
            n_interior=_positive_int(value["n_interior"], f"{name}.n_interior"),
            report_every=_positive_int(value["report_every"], f"{name}.report_every"),
            gradient_clip_norm=_finite_float(
                value["gradient_clip_norm"],
                f"{name}.gradient_clip_norm",
                positive=True,
            ),
            orthogonality_weight=_finite_float(
                value["orthogonality_weight"], f"{name}.orthogonality_weight"
            ),
        )

    def as_dict(self) -> dict[str, object]:
        """Return a canonical JSON-compatible optimization object."""

        return asdict(self)


@dataclass(frozen=True, slots=True)
class FisherReferenceSettings:
    """Locked fine/coarse Fourier-BDF reference-bank settings."""

    n_modes: int
    n_times: int
    refinement_n_modes: int
    relative_tolerance: float
    absolute_tolerance: float
    maximum_step: float
    refinement_metric_tolerance: float

    def __post_init__(self) -> None:
        for name in ("n_modes", "n_times", "refinement_n_modes"):
            _positive_int(getattr(self, name), f"reference.{name}")
        if self.n_modes % self.refinement_n_modes != 0:
            raise ValueError("reference.n_modes must be divisible by refinement_n_modes")
        for name in (
            "relative_tolerance",
            "absolute_tolerance",
            "maximum_step",
            "refinement_metric_tolerance",
        ):
            _finite_float(getattr(self, name), f"reference.{name}", positive=True)

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> FisherReferenceSettings:
        """Parse exact reference settings without numerical defaults."""

        keys = {
            "n_modes",
            "n_times",
            "refinement_n_modes",
            "relative_tolerance",
            "absolute_tolerance",
            "maximum_step",
            "refinement_metric_tolerance",
        }
        _exact_keys(value, keys, "reference")
        return cls(
            n_modes=_positive_int(value["n_modes"], "reference.n_modes"),
            n_times=_positive_int(value["n_times"], "reference.n_times"),
            refinement_n_modes=_positive_int(
                value["refinement_n_modes"], "reference.refinement_n_modes"
            ),
            relative_tolerance=_finite_float(
                value["relative_tolerance"],
                "reference.relative_tolerance",
                positive=True,
            ),
            absolute_tolerance=_finite_float(
                value["absolute_tolerance"],
                "reference.absolute_tolerance",
                positive=True,
            ),
            maximum_step=_finite_float(
                value["maximum_step"], "reference.maximum_step", positive=True
            ),
            refinement_metric_tolerance=_finite_float(
                value["refinement_metric_tolerance"],
                "reference.refinement_metric_tolerance",
                positive=True,
            ),
        )

    def as_dict(self) -> dict[str, object]:
        """Return a canonical JSON-compatible reference object."""

        return asdict(self)

    def solver_config(self, n_modes: int) -> FisherReferenceConfig:
        """Build the explicit unit-domain Fourier/BDF solver configuration."""

        return FisherReferenceConfig(
            n_modes=n_modes,
            x_start=0.0,
            x_stop=1.0,
            t_start=0.0,
            t_stop=1.0,
            relative_tolerance=self.relative_tolerance,
            absolute_tolerance=self.absolute_tolerance,
            maximum_step=self.maximum_step,
        )


@dataclass(frozen=True, slots=True)
class FisherExperimentConfig:
    """Complete strict configuration for one Fisher clean-room sweep."""

    schema_version: int
    experiment_name: str
    profile: ProfileName
    protocol_id: str
    arms: tuple[FisherArm, ...]
    training_seeds: tuple[int, ...]
    model: FisherModelConfig
    meta_training: FisherOptimizationConfig
    deployment: FisherOptimizationConfig
    reference: FisherReferenceSettings
    threshold: float
    dtype: DTypeName
    device: str
    evaluation_batch_size: int
    deterministic: bool
    torch_num_threads: int

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("Only Fisher config schema_version=1 is supported")
        if not self.experiment_name:
            raise ValueError("experiment_name must be non-empty")
        if self.profile not in {"smoke", "evidence", "replication", "ownership"}:
            raise ValueError("profile must be smoke, evidence, replication, or ownership")
        if self.protocol_id != CLEAN_ROOM_FISHER_PROTOCOL_ID:
            raise ValueError("protocol_id does not match the clean-room protocol")
        if not self.arms or len(set(self.arms)) != len(self.arms):
            raise ValueError("arms must be non-empty and unique")
        if any(arm not in FISHER_SUPPORTED_ARMS for arm in self.arms):
            raise ValueError(f"arms must be drawn from {FISHER_SUPPORTED_ARMS}")
        if not self.training_seeds or len(set(self.training_seeds)) != len(self.training_seeds):
            raise ValueError("training_seeds must be non-empty and unique")
        for seed in self.training_seeds:
            _nonnegative_int(seed, "training_seed")
        _finite_float(self.threshold, "deployment.threshold", positive=True)
        if self.dtype not in {"float32", "float64"}:
            raise ValueError("dtype must be float32 or float64")
        if self.device != "cpu":
            raise ValueError("Clean-room Fisher execution is CPU-only")
        _positive_int(self.evaluation_batch_size, "evaluation_batch_size")
        if not isinstance(self.deterministic, bool):
            raise TypeError("deterministic must be bool")
        _positive_int(self.torch_num_threads, "torch_num_threads")
        if self.profile in {"evidence", "replication"}:
            self._validate_locked_profile()

    def _validate_locked_profile(self) -> None:
        """Validate either immutable full-scale Fisher cohort.

        The original five-seed evidence profile and the later independent
        ten-seed replication share every scientific setting.  They differ only
        in their exact declared seed tuple and remain distinct through the
        embedded profile, experiment name, and canonical config hash.
        """

        profile_label = "Evidence" if self.profile == "evidence" else "Replication"
        expected_model = {
            "backbone_width": 96,
            "hidden_layers": 3,
            "graph_encoder_width": 96,
            "periodic_axes": (0,),
            "coordinate_frequencies": (1.0, 2.0, 3.0, 4.0),
            "activation": "tanh",
            "basis_initialization": "orthogonal",
        }
        for name, expected in expected_model.items():
            if getattr(self.model, name) != expected:
                raise ValueError(f"{profile_label} profile requires model.{name}={expected!r}")
        if self.model.encoder_width_bounds != (1, 2048):
            raise ValueError(
                f"{profile_label} profile requires model.encoder_width_bounds=(1, 2048)"
            )
        if self.model.max_parameter_relative_mismatch != 0.01:
            raise ValueError(
                f"{profile_label} profile requires " "model.max_parameter_relative_mismatch=0.01"
            )
        if self.model.scratch_code_initial_value != 1.0:
            raise ValueError(
                f"{profile_label} profile requires model.scratch_code_initial_value=1.0"
            )
        if self.arms != FISHER_ARMS:
            raise ValueError(f"{profile_label} profile requires all six arms in protocol order")
        expected_seeds = (
            FISHER_EVIDENCE_SEEDS if self.profile == "evidence" else FISHER_REPLICATION_SEEDS
        )
        if self.training_seeds != expected_seeds:
            raise ValueError(f"{profile_label} profile requires seeds {expected_seeds}")
        locked_optimization = (
            (self.meta_training, 3000, 5.0e-4, 1024),
            (self.deployment, 3000, 2.0e-4, 1024),
        )
        for settings, steps, learning_rate, points in locked_optimization:
            if (settings.steps, settings.learning_rate, settings.n_interior) != (
                steps,
                learning_rate,
                points,
            ):
                raise ValueError(f"{profile_label} optimization differs from the locked protocol")
            if settings.gradient_clip_norm != 10.0:
                raise ValueError(f"{profile_label} gradient clipping must equal 10")
            if settings.report_every != 100:
                raise ValueError(f"{profile_label} reporting intervals must equal 100")
            if settings.orthogonality_weight != 0.0:
                raise ValueError(f"{profile_label} orthogonality weights must equal zero")
        if self.threshold != 0.1:
            raise ValueError(f"{profile_label} deployment threshold must equal 0.1")
        reference_values = (
            self.reference.n_modes,
            self.reference.n_times,
            self.reference.refinement_n_modes,
            self.reference.relative_tolerance,
            self.reference.absolute_tolerance,
            self.reference.maximum_step,
            self.reference.refinement_metric_tolerance,
        )
        if reference_values != (256, 101, 128, 1e-9, 1e-11, 0.02, 1e-4):
            raise ValueError(f"{profile_label} reference settings differ from the locked protocol")
        if self.torch_num_threads != 4:
            raise ValueError(f"{profile_label} profile requires torch_num_threads=4")
        if self.dtype != "float32" or not self.deterministic:
            raise ValueError(f"{profile_label} profile requires float32 deterministic training")
        if self.evaluation_batch_size != 32768:
            raise ValueError(f"{profile_label} profile requires evaluation_batch_size=32768")

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> FisherExperimentConfig:
        """Parse a complete JSON object, rejecting unknown and missing keys."""

        _exact_keys(value, _TOP_LEVEL_KEYS, "config")
        deployment = _mapping(value["deployment"], "deployment")
        deployment_keys = {
            "steps",
            "learning_rate",
            "n_interior",
            "report_every",
            "gradient_clip_norm",
            "orthogonality_weight",
            "threshold",
        }
        _exact_keys(deployment, deployment_keys, "deployment")
        optimization_deployment = {key: deployment[key] for key in deployment_keys - {"threshold"}}
        arms_raw = _sequence(value["arms"], "arms")
        seeds_raw = _sequence(value["training_seeds"], "training_seeds")
        arms: list[FisherArm] = []
        for index, arm in enumerate(arms_raw):
            if not isinstance(arm, str) or arm not in FISHER_SUPPORTED_ARMS:
                raise ValueError(f"arms[{index}] is not a supported Fisher arm")
            arms.append(cast(FisherArm, arm))
        dtype = _string(value, "dtype")
        profile = _string(value, "profile")
        deterministic = value["deterministic"]
        if not isinstance(deterministic, bool):
            raise TypeError("deterministic must be bool")
        return cls(
            schema_version=_positive_int(value["schema_version"], "schema_version"),
            experiment_name=_string(value, "experiment_name"),
            profile=cast(ProfileName, profile),
            protocol_id=_string(value, "protocol_id"),
            arms=tuple(arms),
            training_seeds=tuple(
                _nonnegative_int(seed, f"training_seeds[{index}]")
                for index, seed in enumerate(seeds_raw)
            ),
            model=FisherModelConfig.from_mapping(_mapping(value["model"], "model")),
            meta_training=FisherOptimizationConfig.from_mapping(
                _mapping(value["meta_training"], "meta_training"), "meta_training"
            ),
            deployment=FisherOptimizationConfig.from_mapping(optimization_deployment, "deployment"),
            reference=FisherReferenceSettings.from_mapping(
                _mapping(value["reference"], "reference")
            ),
            threshold=_finite_float(deployment["threshold"], "deployment.threshold", positive=True),
            dtype=cast(DTypeName, dtype),
            device=_string(value, "device"),
            evaluation_batch_size=_positive_int(
                value["evaluation_batch_size"], "evaluation_batch_size"
            ),
            deterministic=deterministic,
            torch_num_threads=_positive_int(value["torch_num_threads"], "torch_num_threads"),
        )

    def as_dict(self) -> dict[str, object]:
        """Return the canonical configuration used for hashes and raw results."""

        deployment = self.deployment.as_dict()
        deployment["threshold"] = self.threshold
        return {
            "schema_version": self.schema_version,
            "experiment_name": self.experiment_name,
            "profile": self.profile,
            "protocol_id": self.protocol_id,
            "arms": list(self.arms),
            "training_seeds": list(self.training_seeds),
            "model": self.model.as_dict(),
            "meta_training": self.meta_training.as_dict(),
            "deployment": deployment,
            "reference": self.reference.as_dict(),
            "dtype": self.dtype,
            "device": self.device,
            "evaluation_batch_size": self.evaluation_batch_size,
            "deterministic": self.deterministic,
            "torch_num_threads": self.torch_num_threads,
        }


@dataclass(frozen=True, slots=True)
class FisherRunUnit:
    """One independent arm/seed output unit in a filtered run plan."""

    arm: FisherArm
    training_seed: int

    @property
    def output_name(self) -> str:
        """Return a filesystem-safe deterministic raw-result filename."""

        return f"{self.arm}--seed-{self.training_seed}.json"


@dataclass(slots=True)
class FisherModelBundle:
    """Fresh descriptor model or scratch backbone plus its audit metadata."""

    arm: FisherArm
    model_seed: int
    backbone: SharedFactorizedPINN
    descriptor_model: DescriptorArmModel | None
    parameter_report: dict[str, object]


@dataclass(frozen=True, slots=True)
class PreparedFisherReference:
    """One admitted float64 fine reference and its coarse refinement diagnostic."""

    task: FisherInstance
    solution: FisherReferenceSolution
    refinement_per_field: tuple[float, float]
    cache_sha256: str


def load_fisher_config(path: Path) -> FisherExperimentConfig:
    """Load and strictly validate one UTF-8 Fisher JSON configuration."""

    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    return FisherExperimentConfig.from_mapping(_mapping(value, "config"))


def build_fisher_run_plan(
    config: FisherExperimentConfig,
    arms: Sequence[str] | None = None,
    training_seeds: Sequence[int] | None = None,
) -> tuple[FisherRunUnit, ...]:
    """Return the deterministic arm-major filtered plan without executing it."""

    selected_arms = config.arms if arms is None else tuple(arms)
    selected_seeds = config.training_seeds if training_seeds is None else tuple(training_seeds)
    if not selected_arms or any(arm not in config.arms for arm in selected_arms):
        raise ValueError("Arm filter must be a non-empty subset of configured arms")
    if len(set(selected_arms)) != len(selected_arms):
        raise ValueError("Arm filter must be unique")
    if not selected_seeds or any(seed not in config.training_seeds for seed in selected_seeds):
        raise ValueError("Seed filter must be a non-empty subset of configured seeds")
    if len(set(selected_seeds)) != len(selected_seeds):
        raise ValueError("Seed filter must be unique")
    return tuple(
        FisherRunUnit(cast(FisherArm, arm), seed)
        for arm in selected_arms
        for seed in selected_seeds
    )


def _descriptor_kind(arm: FisherArm) -> FisherDescriptorName:
    kinds: dict[str, FisherDescriptorName] = {
        "vector_nomask": "vector_nomask",
        "vector_mask": "vector_mask",
        "term_set": "term_set",
        "term_set_owned": "term_set_owned",
        "graph_m0": "graph",
        "graph_m2": "graph",
    }
    return kinds[arm]


def _arm_factory_name(arm: FisherArm) -> Literal["vector", "set", "graph"]:
    if arm.startswith("vector"):
        return "vector"
    if arm in {"term_set", "term_set_owned"}:
        return "set"
    if arm.startswith("graph"):
        return "graph"
    raise ValueError("scratch has no descriptor encoder")


def _arm_feature_width(arm: FisherArm) -> int:
    return {
        "vector_nomask": 8,
        "vector_mask": 16,
        "term_set": 6,
        "term_set_owned": 16,
        "graph_m0": FISHER_GRAPH_SCHEMA.node_feature_dimension,
        "graph_m2": FISHER_GRAPH_SCHEMA.node_feature_dimension,
    }[arm]


def _model_seed(training_seed: int, arm: FisherArm) -> int:
    family = "graph_paired" if arm in {"graph_m0", "graph_m2"} else arm
    if arm == "term_set_owned":
        family = "term_set"
    return derive_seed(training_seed, "fisher-clean-room", "model", family)


def _arm_config(
    config: FisherExperimentConfig,
    arm: FisherArm,
    training_seed: int,
    *,
    target_total: int | None,
) -> ArmConfig:
    factory_arm = _arm_factory_name(arm)
    common: dict[str, object] = {
        "arm": factory_arm,
        "seed": _model_seed(training_seed, arm),
        "descriptor_feature_width": _arm_feature_width(arm),
        "max_fields": 2,
        "n_coordinates": 2,
        "backbone_width": config.model.backbone_width,
        "hidden_layers": config.model.hidden_layers,
        "periodic_axes": config.model.periodic_axes,
        "coordinate_frequencies": config.model.coordinate_frequencies,
        "activation": config.model.activation,
        "basis_initialization": config.model.basis_initialization,
        "message_passing_steps": 0 if arm == "graph_m0" else 2,
    }
    if arm in {"graph_m0", "graph_m2"}:
        common["encoder_hidden_width"] = config.model.graph_encoder_width
    else:
        if target_total is None:
            raise RuntimeError("Vector/set construction requires the graph parameter target")
        common["target_total_parameters"] = target_total
        common["max_parameter_error"] = math.floor(
            target_total * config.model.max_parameter_relative_mismatch
        )
        common["encoder_width_bounds"] = config.model.encoder_width_bounds
    return ArmConfig(**cast(Any, common))


def _parameter_dict(model: DescriptorArmModel, target: int) -> dict[str, object]:
    report = model.parameter_report
    mismatch = abs(report.total_parameters - target) / target
    if mismatch > 0.01 + 1.0e-15:
        raise ValueError(f"Descriptor arm parameter mismatch {mismatch:.3%} exceeds 1%")
    return {
        "encoder_hidden_width": report.encoder_hidden_width,
        "backbone_parameters": report.backbone_parameters,
        "encoder_parameters": report.encoder_parameters,
        "total_parameters": report.total_parameters,
        "target_graph_parameters": target,
        "relative_mismatch": mismatch,
    }


def _build_graph_target(
    config: FisherExperimentConfig,
    training_seed: int,
    *,
    dtype: torch.dtype,
    device: torch.device | str,
) -> DescriptorArmModel:
    return build_model_arm(
        _arm_config(config, "graph_m2", training_seed, target_total=None),
        dtype=dtype,
        device=device,
    )


def build_fisher_model(
    config: FisherExperimentConfig,
    arm: FisherArm,
    training_seed: int,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> FisherModelBundle:
    """Construct a fresh parameter-matched arm with paired graph initialization."""

    if arm not in FISHER_SUPPORTED_ARMS:
        raise ValueError(f"Unknown Fisher arm {arm!r}")
    if training_seed not in config.training_seeds:
        raise ValueError("training_seed is not selected by the configuration")
    if arm == "scratch":
        model_seed = _model_seed(training_seed, arm)
        torch.manual_seed(model_seed)
        backbone = SharedFactorizedPINN(
            CoordinateEncoding(
                2,
                periodic_axes=config.model.periodic_axes,
                frequencies=config.model.coordinate_frequencies,
            ),
            max_fields=2,
            width=config.model.backbone_width,
            hidden_layers=config.model.hidden_layers,
            activation=config.model.activation,
            basis_initialization=config.model.basis_initialization,
        ).to(device=device, dtype=dtype)
        count = count_parameters(backbone)
        return FisherModelBundle(
            arm=arm,
            model_seed=model_seed,
            backbone=backbone,
            descriptor_model=None,
            parameter_report={
                "backbone_parameters": count,
                "encoder_parameters": 0,
                "total_parameters": count,
                "target_graph_parameters": None,
                "relative_mismatch": None,
            },
        )
    graph_target_model = _build_graph_target(config, training_seed, dtype=dtype, device=device)
    target = graph_target_model.parameter_report.total_parameters
    if arm == "graph_m2":
        model = graph_target_model
    else:
        model = build_model_arm(
            _arm_config(config, arm, training_seed, target_total=target),
            dtype=dtype,
            device=device,
        )
    return FisherModelBundle(
        arm=arm,
        model_seed=model.config.seed,
        backbone=model.backbone,
        descriptor_model=model,
        parameter_report=_parameter_dict(model, target),
    )


def graph_pair_initialization_identical(
    config: FisherExperimentConfig,
    training_seed: int,
    *,
    dtype: torch.dtype = torch.float32,
) -> bool:
    """Return whether graph-0 and graph-2 have exactly equal initial state tensors."""

    graph_zero = build_fisher_model(config, "graph_m0", training_seed, dtype=dtype)
    graph_two = build_fisher_model(config, "graph_m2", training_seed, dtype=dtype)
    if graph_zero.descriptor_model is None or graph_two.descriptor_model is None:
        raise RuntimeError("Graph construction unexpectedly omitted an encoder")
    left = graph_zero.descriptor_model.state_dict()
    right = graph_two.descriptor_model.state_dict()
    return left.keys() == right.keys() and all(
        torch.equal(left[name], right[name]) for name in left
    )


def _canonical_json(value: object) -> bytes:
    """Encode one finite JSON-compatible object deterministically."""

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _canonical_hash(value: object) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def fisher_reference_solution_sha256(
    task: FisherInstance,
    solver_config: FisherReferenceConfig,
    x: np.ndarray,
    t: np.ndarray,
    fields: np.ndarray,
) -> str:
    """Recompute the reference solver's task/config/array content digest.

    Parameters
    ----------
    task:
        Exact clean-room PDE instance whose coefficients enter the hash.
    solver_config:
        Exact Fourier/BDF configuration, including the spatial resolution.
    x, t, fields:
        Float64 arrays shaped ``[n_x]``, ``[n_t]``, and ``[n_t,n_x,2]``.
        Arrays are serialized in canonical little-endian C order, matching
        :func:`solve_fisher_reference`.

    Returns
    -------
    str
        Lowercase SHA-256 digest binding coefficients, numerical configuration,
        grid, times, and both solution fields.
    """

    if not isinstance(task, FisherInstance):
        raise TypeError("task must be a FisherInstance")
    if not isinstance(solver_config, FisherReferenceConfig):
        raise TypeError("solver_config must be a FisherReferenceConfig")
    arrays = {
        "x": np.asarray(x),
        "t": np.asarray(t),
        "fields": np.asarray(fields),
    }
    expected_shapes = {
        "x": (solver_config.n_modes,),
        "t": (arrays["t"].size,),
        "fields": (arrays["t"].size, solver_config.n_modes, 2),
    }
    if arrays["t"].ndim != 1 or arrays["t"].size < 2:
        raise ValueError("t must have shape [n_t] with n_t >= 2")
    for name, array in arrays.items():
        if array.shape != expected_shapes[name]:
            raise ValueError(f"{name} has shape {array.shape}, expected {expected_shapes[name]}")
        if array.dtype != np.float64:
            raise TypeError(f"{name} must have dtype float64")
        if not np.isfinite(array).all():
            raise FloatingPointError(f"{name} contains NaN or Inf")

    coefficients = {
        key: (None if value is None else float(value))
        for key, value in asdict(task.coefficients).items()
    }
    numerical_config = {
        key: (None if value is None else float(value) if isinstance(value, float) else value)
        for key, value in asdict(solver_config).items()
    }
    metadata = json.dumps(
        {
            "schema": _REFERENCE_HASH_SCHEMA,
            "config": numerical_config,
            "coefficients": coefficients,
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    digest = hashlib.sha256(metadata)
    for name in ("x", "t", "fields"):
        canonical = np.ascontiguousarray(arrays[name], dtype="<f8")
        digest.update(name.encode("ascii"))
        digest.update(np.asarray(canonical.shape, dtype="<i8").tobytes())
        digest.update(canonical.tobytes(order="C"))
    return digest.hexdigest()


def _validate_reference_solution(
    solution: FisherReferenceSolution,
    task: FisherInstance,
    solver_config: FisherReferenceConfig,
    requested_times: np.ndarray,
) -> None:
    """Bind one callback/cache solution to its requested task and exact grids."""

    if not isinstance(solution, FisherReferenceSolution):
        raise TypeError("reference_callback/cache must contain FisherReferenceSolution")
    if solution.solver_status != 0:
        raise RuntimeError(
            "Reference solver status does not indicate successful interval completion: "
            f"{solution.solver_status}"
        )
    requested_x = fisher_periodic_grid(solver_config)
    if not np.array_equal(solution.x, requested_x):
        raise ValueError("Reference x does not equal the requested endpoint-excluded grid")
    requested_t = np.asarray(requested_times, dtype=np.float64)
    if not np.array_equal(solution.t, requested_t):
        raise ValueError("Reference t does not equal the requested uniform output times")
    expected_shape = (requested_t.size, solver_config.n_modes, 2)
    if solution.fields.shape != expected_shape or solution.fields.dtype != np.float64:
        raise ValueError(f"Reference fields must have shape {expected_shape} and dtype float64")
    expected_hash = fisher_reference_solution_sha256(
        task,
        solver_config,
        solution.x,
        solution.t,
        solution.fields,
    )
    if not hmac.compare_digest(solution.solution_sha256, expected_hash):
        raise ValueError(
            "Reference solution_sha256 is not bound to the requested task, "
            "solver configuration, and arrays"
        )


def _default_reference_callback(
    instance: FisherInstance,
    solver_config: FisherReferenceConfig,
    times: np.ndarray,
) -> FisherReferenceSolution:
    """Solve one explicit clean-room instance using the Fourier/BDF solver."""

    return solve_fisher_reference(
        instance.coefficients,
        fisher_initial_condition_numpy,
        times,
        config=solver_config,
    )


def _reference_cache_key(
    config: FisherExperimentConfig,
    task: FisherInstance,
    n_modes: int,
) -> str:
    return _canonical_hash(
        {
            "protocol": config.protocol_id,
            "task_id": task.task_id,
            "n_modes": n_modes,
            "settings": config.reference.as_dict(),
        }
    )


def _write_reference_cache(path: Path, solution: FisherReferenceSolution) -> None:
    """Atomically create or replace an internal content-addressed NPZ cache."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                x=solution.x,
                t=solution.t,
                fields=solution.fields,
                function_evaluations=np.asarray(solution.function_evaluations, dtype=np.int64),
                jacobian_evaluations=np.asarray(solution.jacobian_evaluations, dtype=np.int64),
                lu_decompositions=np.asarray(solution.lu_decompositions, dtype=np.int64),
                solver_status=np.asarray(solution.solver_status, dtype=np.int64),
                message=np.asarray(solution.message),
                solution_sha256=np.asarray(solution.solution_sha256),
            )
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _load_reference_cache(path: Path) -> FisherReferenceSolution:
    """Load and revalidate a trusted local numeric reference cache."""

    with np.load(path, allow_pickle=False) as value:
        return FisherReferenceSolution(
            x=np.asarray(value["x"], dtype=np.float64),
            t=np.asarray(value["t"], dtype=np.float64),
            fields=np.asarray(value["fields"], dtype=np.float64),
            function_evaluations=int(value["function_evaluations"]),
            jacobian_evaluations=int(value["jacobian_evaluations"]),
            lu_decompositions=int(value["lu_decompositions"]),
            solver_status=int(value["solver_status"]),
            message=str(value["message"]),
            solution_sha256=str(value["solution_sha256"]),
        )


def _solve_or_load_reference(
    config: FisherExperimentConfig,
    task: FisherInstance,
    n_modes: int,
    cache_directory: Path,
    callback: ReferenceCallback,
) -> FisherReferenceSolution:
    key = _reference_cache_key(config, task, n_modes)
    path = cache_directory / f"{key}.npz"
    times = np.linspace(0.0, 1.0, config.reference.n_times, dtype=np.float64)
    solver_config = config.reference.solver_config(n_modes)
    if path.exists():
        solution = _load_reference_cache(path)
    else:
        solution = callback(task, solver_config, times.copy())
        _validate_reference_solution(solution, task, solver_config, times)
        _write_reference_cache(path, solution)
    _validate_reference_solution(solution, task, solver_config, times)
    return solution


def prepare_fisher_references(
    config: FisherExperimentConfig,
    cache_directory: Path,
    *,
    reference_callback: ReferenceCallback = _default_reference_callback,
) -> tuple[PreparedFisherReference, ...]:
    """Load or solve all four references and enforce the frozen refinement gate.

    Fine arrays have shape ``[n_times,n_modes,2]`` and dtype float64.  The coarse
    solution is compared on the nested fine-grid points; the maximum of the two
    fieldwise relative-L2 values must be strictly below the configured tolerance.
    """

    if not callable(reference_callback):
        raise TypeError("reference_callback must be callable")
    cache_directory = cache_directory.resolve()
    prepared: list[PreparedFisherReference] = []
    ratio = config.reference.n_modes // config.reference.refinement_n_modes
    for task in held_two_way_fisher_instances():
        fine = _solve_or_load_reference(
            config,
            task,
            config.reference.n_modes,
            cache_directory,
            reference_callback,
        )
        coarse = _solve_or_load_reference(
            config,
            task,
            config.reference.refinement_n_modes,
            cache_directory,
            reference_callback,
        )
        if not np.array_equal(fine.t, coarse.t):
            raise RuntimeError("Fine and coarse references use different output times")
        if not np.array_equal(fine.x[::ratio], coarse.x):
            raise RuntimeError("Fine and coarse periodic grids are not exactly nested")
        nested_fine = fine.fields[:, ::ratio, :]
        if nested_fine.shape != coarse.fields.shape:
            raise RuntimeError("Fine/coarse periodic grids are not nested as configured")
        refinement = fieldwise_relative_l2(
            coarse.fields,
            nested_fine,
            field_axis=-1,
        )
        if max(refinement.per_field) >= config.reference.refinement_metric_tolerance:
            raise RuntimeError(
                "Reference refinement gate failed: "
                f"task={task.task_id}, per_field={refinement.per_field}, "
                f"tolerance={config.reference.refinement_metric_tolerance}"
            )
        cache_hash = _canonical_hash(
            {
                "protocol_id": config.protocol_id,
                "task_id": task.task_id,
                "fine": {
                    "solver_config": asdict(
                        config.reference.solver_config(config.reference.n_modes)
                    ),
                    "solution_sha256": fine.solution_sha256,
                },
                "coarse": {
                    "solver_config": asdict(
                        config.reference.solver_config(config.reference.refinement_n_modes)
                    ),
                    "solution_sha256": coarse.solution_sha256,
                },
                "refinement_per_field": list(refinement.per_field),
            }
        )
        prepared.append(
            PreparedFisherReference(
                task=task,
                solution=fine,
                refinement_per_field=cast(tuple[float, float], refinement.per_field),
                cache_sha256=cache_hash,
            )
        )
    if len(prepared) != 4:
        raise RuntimeError("The locked Fisher protocol must contain exactly four held tasks")
    return tuple(prepared)


def _torch_dtype(name: DTypeName) -> torch.dtype:
    return {"float32": torch.float32, "float64": torch.float64}[name]


@contextmanager
def _torch_runtime(config: FisherExperimentConfig) -> Any:
    """Temporarily apply deterministic CPU/thread state and restore prior state."""

    previous_threads = torch.get_num_threads()
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    previous_rng = torch.get_rng_state().clone()
    torch.set_num_threads(config.torch_num_threads)
    torch.use_deterministic_algorithms(config.deterministic)
    try:
        yield
    finally:
        torch.set_rng_state(previous_rng)
        torch.use_deterministic_algorithms(previous_determinism)
        torch.set_num_threads(previous_threads)


def _optimization(
    settings: FisherOptimizationConfig,
    *,
    seed: int,
) -> Any:
    from .training import OptimizationConfig

    return OptimizationConfig(
        steps=settings.steps,
        learning_rate=settings.learning_rate,
        seed=seed,
        loss_weights=LossWeights(
            residual=1.0,
            initial=0.0,
            periodic=0.0,
            orthogonality=settings.orthogonality_weight,
            residual_equations=None,
        ),
        gradient_clip_norm=settings.gradient_clip_norm,
        patience=None,
        min_delta=0.0,
        report_every=settings.report_every,
    )


def _history_dict(history: TrainingHistory) -> dict[str, object]:
    """Serialize every physics loss and named evaluation without downsampling."""

    return {
        "total_loss": history.total,
        "residual_loss": history.residual,
        "initial_loss": history.initial,
        "periodic_loss": history.periodic,
        "orthogonality_loss": history.orthogonality,
        "task_names": history.task_names,
        "task_groups": [list(group) for group in history.task_groups],
        "evaluations": history.evaluations,
        "steps_completed": history.steps_completed,
        "termination": history.termination,
    }


def _reference_evaluator(
    prepared: PreparedFisherReference,
    config: FisherExperimentConfig,
    *,
    dtype: torch.dtype,
) -> Callable[[SharedFactorizedPINN, Tensor], Mapping[str, float]]:
    reference = prepared.solution
    space = np.tile(reference.x, reference.t.size)
    times = np.repeat(reference.t, reference.x.size)
    coordinates = torch.as_tensor(
        np.stack((space, times), axis=1),
        dtype=dtype,
        device="cpu",
    )
    transform = make_fisher_hard_initial_transform()

    def evaluate(backbone: SharedFactorizedPINN, codes: Tensor) -> Mapping[str, float]:
        chunks: list[np.ndarray] = []
        was_training = backbone.training
        backbone.eval()
        with torch.no_grad():
            for start in range(0, coordinates.shape[0], config.evaluation_batch_size):
                batch = coordinates[start : start + config.evaluation_batch_size]
                prediction = transform(backbone(batch, codes), batch)
                if prediction.shape[1] != 2 or not torch.isfinite(prediction).all().item():
                    raise FloatingPointError("Reference-grid prediction is malformed or non-finite")
                chunks.append(prediction.detach().cpu().double().numpy())
        backbone.train(was_training)
        estimate = np.concatenate(chunks, axis=0).reshape(reference.fields.shape)
        metric = fieldwise_relative_l2(estimate, reference.fields, field_axis=-1)
        return {
            "relative_l2": metric.mean,
            "u_relative_l2": metric.per_field[0],
            "v_relative_l2": metric.per_field[1],
        }

    return evaluate


def _dynamic_held_task(
    instance: FisherInstance,
    descriptor_name: FisherDescriptorName,
    n_interior: int,
    *,
    dtype: torch.dtype,
    tape_hashes: list[str],
) -> PhysicsTask:
    """Build a held task whose interior collocation batch is resampled per update."""

    placeholder = sample_xt_physics_batch(
        n_interior=1,
        n_initial=0,
        n_periodic=0,
        x_bounds=(0.0, 1.0),
        t_bounds=(0.0, 1.0),
        generator=torch.Generator(device="cpu").manual_seed(0),
        dtype=dtype,
        device="cpu",
    )
    base = make_fisher_task(
        instance,
        descriptor_name,
        placeholder,
        dtype=dtype,
        device="cpu",
    )

    def sample(generator: torch.Generator) -> PhysicsBatch:
        batch = sample_xt_physics_batch(
            n_interior=n_interior,
            n_initial=0,
            n_periodic=0,
            x_bounds=(0.0, 1.0),
            t_bounds=(0.0, 1.0),
            generator=generator,
            dtype=dtype,
            device="cpu",
        )
        tape_hashes.append(fisher_collocation_tape_sha256(batch))
        return batch

    return replace(base, sample_batch=sample)


def _meta_train_bundle(
    bundle: FisherModelBundle,
    config: FisherExperimentConfig,
    training_seed: int,
    *,
    dtype: torch.dtype,
) -> tuple[TrainingHistory, dict[str, object]]:
    if bundle.descriptor_model is None:
        return TrainingHistory(termination="not_applicable"), {
            "sampler_seed": None,
            "task_tape_sha256": None,
            "collocation_tape_sha256": None,
            "steps_hashed": 0,
        }
    task_hashes: list[str] = []
    collocation_hashes: list[str] = []
    descriptor_name = _descriptor_kind(bundle.arm)

    def sample_group(
        _step: int,
        generator: torch.Generator,
    ) -> Mapping[str, PhysicsTask]:
        draw = sample_grouped_fisher_draw(
            n_interior=config.meta_training.n_interior,
            generator=generator,
            dtype=dtype,
            device="cpu",
        )
        task_hashes.append(draw.task_tape_sha256)
        collocation_hashes.append(draw.collocation_tape_sha256)
        return make_grouped_fisher_tasks(
            draw,
            descriptor_name,
            dtype=dtype,
            device="cpu",
        )

    sampler_seed = derive_seed(training_seed, "fisher-clean-room", "meta-stream")
    history = meta_train_grouped(
        bundle.backbone,
        bundle.descriptor_model.encoder,
        tuple(structure.value for structure in FISHER_META_STRUCTURES),
        sample_group,
        _optimization(config.meta_training, seed=sampler_seed),
    )
    return history, {
        "sampler_seed": sampler_seed,
        "task_tape_sha256": _canonical_hash(task_hashes),
        "collocation_tape_sha256": _canonical_hash(collocation_hashes),
        "steps_hashed": len(task_hashes),
    }


def _trajectory_metrics(
    history: TrainingHistory,
    threshold: float,
) -> dict[str, object]:
    if not history.evaluations:
        raise RuntimeError("Deployment history contains no reference evaluations")
    steps = [int(row["step"]) for row in history.evaluations]
    means = [float(row["relative_l2"]) for row in history.evaluations]
    u_values = [float(row["u_relative_l2"]) for row in history.evaluations]
    v_values = [float(row["v_relative_l2"]) for row in history.evaluations]
    overall = oracle_trajectory_metrics(means, threshold=threshold, steps=steps)
    u_metric = oracle_trajectory_metrics(u_values, threshold=threshold, steps=steps)
    v_metric = oracle_trajectory_metrics(v_values, threshold=threshold, steps=steps)
    return {
        "init": overall.init,
        "final": means[-1],
        "oracle_best": overall.best,
        "best_step": overall.best_step,
        "n_tau": overall.n_tau,
        "hit": overall.hit,
        "threshold": overall.threshold,
        "per_field": {
            "u": {
                "init": u_metric.init,
                "final": u_values[-1],
                "oracle_best": u_metric.best,
                "best_step": u_metric.best_step,
                "n_tau": u_metric.n_tau,
                "hit": u_metric.hit,
            },
            "v": {
                "init": v_metric.init,
                "final": v_values[-1],
                "oracle_best": v_metric.best,
                "best_step": v_metric.best_step,
                "n_tau": v_metric.n_tau,
                "hit": v_metric.hit,
            },
        },
        "trajectory": [
            {
                "step": step,
                "relative_l2": mean,
                "u_relative_l2": u_value,
                "v_relative_l2": v_value,
            }
            for step, mean, u_value, v_value in zip(steps, means, u_values, v_values, strict=True)
        ],
    }


def _deploy_one(
    config: FisherExperimentConfig,
    bundle: FisherModelBundle,
    prepared: PreparedFisherReference,
    training_seed: int,
    *,
    dtype: torch.dtype,
) -> dict[str, object]:
    tape_hashes: list[str] = []
    if bundle.arm == "scratch":
        # Every held task receives a freshly constructed backbone.  The task ID
        # enters only the deployment stream, so task starts remain comparable.
        task_bundle = build_fisher_model(
            config,
            "scratch",
            training_seed,
            dtype=dtype,
            device="cpu",
        )
        backbone = task_bundle.backbone
        initial_codes = torch.full(
            (2, config.model.hidden_layers, config.model.backbone_width),
            config.model.scratch_code_initial_value,
            dtype=dtype,
            device="cpu",
        )
        descriptor_name: FisherDescriptorName = "graph"
    else:
        if bundle.descriptor_model is None:
            raise RuntimeError("Descriptor arm is missing its encoder")
        backbone = bundle.backbone
        descriptor_name = _descriptor_kind(bundle.arm)
        static_task = make_fisher_task(
            prepared.task,
            descriptor_name,
            sample_xt_physics_batch(
                n_interior=1,
                n_initial=0,
                n_periodic=0,
                x_bounds=(0.0, 1.0),
                t_bounds=(0.0, 1.0),
                generator=torch.Generator(device="cpu").manual_seed(0),
                dtype=dtype,
                device="cpu",
            ),
            dtype=dtype,
            device="cpu",
        )
        with torch.no_grad():
            initial_codes = encode_descriptor(bundle.descriptor_model.encoder, static_task)
    physics_task = _dynamic_held_task(
        prepared.task,
        descriptor_name,
        config.deployment.n_interior,
        dtype=dtype,
        tape_hashes=tape_hashes,
    )
    sampler_seed = derive_seed(
        training_seed,
        "fisher-clean-room",
        "deployment-stream",
        prepared.task.task_id,
    )
    result = deploy(
        backbone,
        initial_codes,
        physics_task,
        _optimization(config.deployment, seed=sampler_seed),
        mode="full",
        evaluator=_reference_evaluator(prepared, config, dtype=dtype),
    )
    if len(tape_hashes) != result.history.steps_completed:
        raise RuntimeError("Deployment collocation-tape count differs from optimizer updates")
    return {
        "task_id": prepared.task.task_id,
        "task_index": held_two_way_fisher_instances().index(prepared.task) + 1,
        "deployment_seed": sampler_seed,
        "deployment_mode": "full",
        "collocation_tape_sha256": _canonical_hash(tape_hashes),
        "collocation_batches_hashed": len(tape_hashes),
        "reference": {
            "solution_sha256": prepared.solution.solution_sha256,
            "cache_sha256": prepared.cache_sha256,
            "refinement_per_field": list(prepared.refinement_per_field),
        },
        "metrics": _trajectory_metrics(result.history, config.threshold),
        "history": _history_dict(result.history),
    }


def _git_commit(directory: Path) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=directory,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    value = completed.stdout.strip()
    return value or None


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _environment_record(config: FisherExperimentConfig) -> dict[str, object]:
    record: dict[str, object] = {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": _package_version("scipy"),
        "device": "cpu",
        "deterministic_algorithms": config.deterministic,
        "torch_num_threads": config.torch_num_threads,
    }
    record["sha256"] = _canonical_hash(record)
    return record


def _code_record() -> dict[str, object]:
    module_path = Path(__file__).resolve()
    paths = tuple(module_path.with_name(name) for name in _FISHER_CODE_MODULE_FILENAMES)
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Fisher provenance modules are missing: {missing}")
    files = {path.name: _file_sha256(path) for path in paths}
    return {
        "git_commit": _git_commit(module_path.parent),
        "files": files,
        "sha256": _canonical_hash(files),
    }


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _atomic_json_create(path: Path, value: Mapping[str, object]) -> None:
    """Create one JSON artifact atomically and refuse an existing target."""

    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            raise FileExistsError(f"Refusing to overwrite existing result: {path}") from None
        temporary.unlink()
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_json_replace(path: Path, value: Mapping[str, object]) -> None:
    """Atomically replace a previously identity-validated Fisher run record."""

    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _fisher_run_identity(config_sha256: str, arm: FisherArm, training_seed: int) -> str:
    """Return the stable scientific identity shared by all retry attempts."""

    return _canonical_hash(
        {
            "kind": "fisher_clean_room_arm_seed",
            "config_sha256": config_sha256,
            "arm": arm,
            "training_seed": training_seed,
        }
    )


def _load_fisher_run_record(
    path: Path,
    *,
    config_sha256: str,
    run_identity: str,
    arm: FisherArm,
    training_seed: int,
    code_sha256: str,
) -> dict[str, Any]:
    """Load a retry record only after config, code, and run-identity checks."""

    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ValueError("Unsupported or malformed Fisher run record")
    expected = {
        "kind": "fisher_clean_room_arm_seed",
        "config_sha256": config_sha256,
        "run_identity": run_identity,
        "arm": arm,
        "training_seed": training_seed,
    }
    for name, expected_value in expected.items():
        if value.get(name) != expected_value:
            raise ValueError(f"Fisher retry {name} does not match the requested run")
    code = value.get("code")
    if not isinstance(code, dict) or code.get("sha256") != code_sha256:
        raise ValueError("Fisher retry code hash does not match the existing run")
    attempts = value.get("attempts")
    if not isinstance(attempts, list) or not attempts:
        raise ValueError("Fisher run record has no auditable attempts")
    if value.get("status") not in {"running", "paused", "complete", "failed"}:
        raise ValueError("Fisher run record has an invalid status")
    if value.get("status") == "complete":
        recorded_hash = value.get("result_sha256")
        if not isinstance(recorded_hash, str):
            raise ValueError("Completed Fisher result is missing result_sha256")
        unhashed = dict(value)
        unhashed.pop("result_sha256")
        if _canonical_hash(unhashed) != recorded_hash:
            raise ValueError("Completed Fisher result hash does not match its payload")
    return cast(dict[str, Any], value)


def _begin_attempt(record: dict[str, Any], *, resumed: bool) -> None:
    """Append one explicit full-retry attempt without erasing prior outcomes."""

    now = _utc_now()
    attempts = cast(list[dict[str, Any]], record["attempts"])
    if attempts and attempts[-1].get("status") == "running":
        attempts[-1].update(
            {
                "status": "paused",
                "finished_at_utc": now,
                "updated_at_utc": now,
                "pause_reason": "superseded_by_explicit_resume",
            }
        )
    attempt_number = len(attempts) + 1
    attempt: dict[str, Any] = {
        "attempt": attempt_number,
        "status": "running",
        "stage": "initializing",
        "started_at_utc": now,
        "updated_at_utc": now,
        "strategy": ("deterministic_same_seed_full_retry" if resumed else "fresh_same_seed_run"),
    }
    if attempts:
        attempt["retry_of_attempt"] = int(attempts[-1]["attempt"])
    attempts.append(attempt)
    record["status"] = "running"
    record["updated_at_utc"] = now
    record.pop("failure", None)


def _persist_run_stage(record: dict[str, Any], path: Path, stage: str) -> None:
    """Persist the current stage so an abrupt stop remains externally visible."""

    now = _utc_now()
    attempts = cast(list[dict[str, Any]], record["attempts"])
    attempts[-1]["stage"] = stage
    attempts[-1]["updated_at_utc"] = now
    record["updated_at_utc"] = now
    _atomic_json_replace(path, record)


def _persist_attempt_exception(
    record: dict[str, Any],
    path: Path,
    exception: BaseException,
    *,
    paused: bool,
) -> None:
    """Atomically retain one interruption or failure with its exact stage."""

    now = _utc_now()
    status = "paused" if paused else "failed"
    attempts = cast(list[dict[str, Any]], record["attempts"])
    failure = {
        "stage": attempts[-1]["stage"],
        "exception_module": type(exception).__module__,
        "exception_class": type(exception).__name__,
        "message": str(exception),
    }
    attempts[-1].update(
        {
            "status": status,
            "updated_at_utc": now,
            "finished_at_utc": now,
            "failure": failure,
        }
    )
    record.update(
        {
            "status": status,
            "updated_at_utc": now,
            "failure": failure,
        }
    )
    _atomic_json_replace(path, record)


def run_one_arm_seed(
    config: FisherExperimentConfig,
    arm: FisherArm,
    training_seed: int,
    output_path: Path,
    *,
    resume: bool = False,
    reference_callback: ReferenceCallback = _default_reference_callback,
) -> dict[str, object]:
    """Run one arm/seed and retain every attempt in one atomic JSON record.

    ``resume=True`` is deliberately a deterministic full retry with the same
    model and sampling seeds; it is not optimizer-state continuation.  Previous
    failed, paused, or abruptly interrupted attempts remain in ``attempts``.
    A completed compatible output is returned idempotently.  Config, code, arm,
    and seed identity must match before an existing record can be updated.
    """

    if not isinstance(config, FisherExperimentConfig):
        raise TypeError("config must be FisherExperimentConfig")
    if arm not in config.arms or training_seed not in config.training_seeds:
        raise ValueError("arm/training_seed is outside the configured run plan")
    if not callable(reference_callback):
        raise TypeError("reference_callback must be callable")
    output_path = output_path.resolve()
    if output_path.exists() and not resume:
        raise FileExistsError(f"Refusing to overwrite existing result: {output_path}")

    config_dict = config.as_dict()
    config_hash = _canonical_hash(config_dict)
    run_identity = _fisher_run_identity(config_hash, arm, training_seed)
    code = _code_record()
    code_sha256 = cast(str, code["sha256"])
    if output_path.exists():
        record = _load_fisher_run_record(
            output_path,
            config_sha256=config_hash,
            run_identity=run_identity,
            arm=arm,
            training_seed=training_seed,
            code_sha256=code_sha256,
        )
        if record["status"] == "complete":
            return cast(dict[str, object], record)
        _begin_attempt(record, resumed=True)
        _atomic_json_replace(output_path, record)
    else:
        created = _utc_now()
        record = {
            "schema_version": 1,
            "kind": "fisher_clean_room_arm_seed",
            "status": "running",
            "created_at_utc": created,
            "updated_at_utc": created,
            "protocol_id": config.protocol_id,
            "config": config_dict,
            "config_sha256": config_hash,
            "run_identity": run_identity,
            "arm": arm,
            "training_seed": training_seed,
            "retry_contract": "deterministic_same_seed_full_retry_no_checkpoint",
            "attempts": [],
            "code": code,
            "environment": _environment_record(config),
        }
        _begin_attempt(record, resumed=False)
        _atomic_json_create(output_path, record)

    dtype = _torch_dtype(config.dtype)
    cache_directory = output_path.parent / ".fisher_reference_cache"
    try:
        with _torch_runtime(config):
            _persist_run_stage(record, output_path, "reference_preparation")
            references = prepare_fisher_references(
                config,
                cache_directory,
                reference_callback=reference_callback,
            )
            _persist_run_stage(record, output_path, "model_initialization")
            bundle = build_fisher_model(
                config,
                arm,
                training_seed,
                dtype=dtype,
                device="cpu",
            )
            if arm in {"graph_m0", "graph_m2"} and not graph_pair_initialization_identical(
                config, training_seed, dtype=dtype
            ):
                raise RuntimeError("Paired graph initial states are not exactly identical")
            _persist_run_stage(record, output_path, "meta_training")
            meta_history, meta_tapes = _meta_train_bundle(
                bundle,
                config,
                training_seed,
                dtype=dtype,
            )
            deployments: list[dict[str, object]] = []
            for index, prepared in enumerate(references, start=1):
                _persist_run_stage(record, output_path, f"deployment_h{index}")
                deployments.append(
                    _deploy_one(
                        config,
                        bundle,
                        prepared,
                        training_seed,
                        dtype=dtype,
                    )
                )
            _persist_run_stage(record, output_path, "finalizing")
            reference_hash = _canonical_hash(
                [deployment["reference"] for deployment in deployments]
            )
            record.update(
                {
                    "model_seed": bundle.model_seed,
                    "parameter_report": bundle.parameter_report,
                    "graph_pair_initialization_identical": (
                        True if arm in {"graph_m0", "graph_m2"} else None
                    ),
                    "meta_training": {
                        "status": "not_applicable" if arm == "scratch" else "complete",
                        "history": _history_dict(meta_history),
                        "streams": meta_tapes,
                    },
                    "deployments": deployments,
                    "reference_bank_sha256": reference_hash,
                }
            )
    except KeyboardInterrupt as exc:
        _persist_attempt_exception(record, output_path, exc, paused=True)
        raise
    except Exception as exc:
        _persist_attempt_exception(record, output_path, exc, paused=False)
        raise

    completed = _utc_now()
    attempts = cast(list[dict[str, Any]], record["attempts"])
    attempts[-1].update(
        {
            "status": "complete",
            "stage": "complete",
            "updated_at_utc": completed,
            "finished_at_utc": completed,
        }
    )
    record.update(
        {
            "status": "complete",
            "updated_at_utc": completed,
            "completed_at_utc": completed,
        }
    )
    record.pop("failure", None)
    record["result_sha256"] = _canonical_hash(record)
    _atomic_json_replace(output_path, record)
    return cast(dict[str, object], record)


def _require_sha256(value: object, name: str) -> str:
    """Return one validated lowercase hexadecimal SHA-256 digest."""

    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be a lowercase 64-character SHA-256 digest")
    return value


def _validate_evidence_record_integrity(
    record: Mapping[str, object],
    config: FisherExperimentConfig,
    expected_task_ids: tuple[str, ...],
) -> str:
    """Validate all self-authenticating fields of one evidence arm/seed record.

    The function validates hashes against the serialized content available in
    the record.  It does not claim that an opaque reference solution digest was
    produced by a particular external machine; the bank digest instead binds
    the four ordered reference metadata objects used by this run.
    """

    if record.get("protocol_id") != CLEAN_ROOM_FISHER_PROTOCOL_ID:
        raise ValueError("Evidence record protocol_id differs from the locked protocol")
    raw_config = _mapping(record.get("config"), "record.config")
    if dict(raw_config) != config.as_dict():
        raise ValueError("Evidence records do not contain the same canonical config")
    config_digest = _require_sha256(record.get("config_sha256"), "config_sha256")
    if config_digest != _canonical_hash(config.as_dict()):
        raise ValueError("Evidence config_sha256 does not match the embedded config")

    deployments = _sequence(record.get("deployments"), "deployments")
    if len(deployments) != 4:
        raise ValueError("Evidence records require exactly four held deployments")
    task_ids: list[str] = []
    references: list[Mapping[str, object]] = []
    for index, deployment_value in enumerate(deployments, start=1):
        deployment = _mapping(deployment_value, "deployment")
        task_id = deployment.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise TypeError("deployment.task_id must be a non-empty string")
        task_ids.append(task_id)
        if deployment.get("task_index") != index:
            raise ValueError("Evidence deployment.task_index differs from H1--H4 order")
        reference = _mapping(deployment.get("reference"), "deployment.reference")
        _require_sha256(reference.get("solution_sha256"), "reference.solution_sha256")
        _require_sha256(reference.get("cache_sha256"), "reference.cache_sha256")
        references.append(reference)
    if tuple(task_ids) != expected_task_ids or len(set(task_ids)) != 4:
        raise ValueError("Evidence deployments must contain unique ordered H1--H4 task IDs")
    reference_digest = _require_sha256(record.get("reference_bank_sha256"), "reference_bank_sha256")
    if reference_digest != _canonical_hash(references):
        raise ValueError("reference_bank_sha256 does not match ordered reference metadata")

    code = _mapping(record.get("code"), "record.code")
    files = _mapping(code.get("files"), "record.code.files")
    if not files:
        raise ValueError("record.code.files must not be empty")
    for filename, digest in files.items():
        if not filename:
            raise ValueError("record.code.files contains an empty filename")
        _require_sha256(digest, f"record.code.files[{filename!r}]")
    code_digest = _require_sha256(code.get("sha256"), "record.code.sha256")
    if code_digest != _canonical_hash(dict(files)):
        raise ValueError("record.code.sha256 does not match record.code.files")

    result_digest = _require_sha256(record.get("result_sha256"), "result_sha256")
    unhashed_record = dict(record)
    unhashed_record.pop("result_sha256")
    if result_digest != _canonical_hash(unhashed_record):
        raise ValueError("result_sha256 does not match the raw evidence record")

    arm = record.get("arm")
    graph_pair_flag = record.get("graph_pair_initialization_identical")
    if arm in {"graph_m0", "graph_m2"} and graph_pair_flag is not True:
        raise ValueError("Graph evidence record does not certify paired initialization")
    if arm not in {"graph_m0", "graph_m2"} and graph_pair_flag is not None:
        raise ValueError("Non-graph evidence record has a graph-pair initialization flag")
    report = _mapping(record.get("parameter_report"), "parameter_report")
    if arm != "scratch":
        total = _positive_int(report.get("total_parameters"), "total_parameters")
        target = _positive_int(report.get("target_graph_parameters"), "target_graph_parameters")
        mismatch = _finite_float(report.get("relative_mismatch"), "relative_mismatch")
        observed = abs(total - target) / target
        if (
            mismatch < 0.0
            or mismatch > 0.01
            or not math.isclose(mismatch, observed, rel_tol=1.0e-12, abs_tol=1.0e-15)
        ):
            raise ValueError("Descriptor parameter mismatch is invalid or exceeds 1%")
    return code_digest


def _validate_evidence_cohort(
    grouped: Mapping[str, Sequence[Mapping[str, object]]],
    config: FisherExperimentConfig,
) -> None:
    """Enforce a full locked Fisher design, fairness, and common RNG tapes."""

    if set(grouped) != set(FISHER_ARMS):
        missing = sorted(set(FISHER_ARMS) - set(grouped))
        extra = sorted(set(grouped) - set(FISHER_ARMS))
        raise ValueError(
            f"Evidence admission requires exact six arms: missing={missing}, extra={extra}"
        )
    expected_seeds = frozenset(config.training_seeds)
    records_by_arm_seed: dict[tuple[str, int], Mapping[str, object]] = {}
    for arm in FISHER_ARMS:
        arm_records = grouped[arm]
        seeds = frozenset(int(record["training_seed"]) for record in arm_records)
        if seeds != expected_seeds:
            raise ValueError(
                f"Locked Fisher arm {arm!r} requires exact seeds {config.training_seeds}"
            )
        for record in arm_records:
            records_by_arm_seed[(arm, int(record["training_seed"]))] = record

    expected_task_ids = tuple(instance.task_id for instance in held_two_way_fisher_instances())
    if len(expected_task_ids) != 4 or len(set(expected_task_ids)) != 4:
        raise RuntimeError("Locked Fisher H1--H4 task IDs are not unique")
    code_digests = {
        _validate_evidence_record_integrity(record, config, expected_task_ids)
        for record in records_by_arm_seed.values()
    }
    if len(code_digests) != 1:
        raise ValueError("Evidence records mix code revisions")

    amortized_arms = FISHER_ARMS[:-1]
    for seed in config.training_seeds:
        parameter_targets: set[int] = set()
        meta_signatures: set[tuple[int, str, str, int]] = set()
        for arm in amortized_arms:
            record = records_by_arm_seed[(arm, seed)]
            report = _mapping(record["parameter_report"], "parameter_report")
            parameter_targets.add(
                _positive_int(
                    report.get("target_graph_parameters"),
                    "target_graph_parameters",
                )
            )
            meta = _mapping(record["meta_training"], "meta_training")
            streams = _mapping(meta.get("streams"), "meta_training.streams")
            meta_signatures.add(
                (
                    _nonnegative_int(streams.get("sampler_seed"), "sampler_seed"),
                    _require_sha256(streams.get("task_tape_sha256"), "task_tape_sha256"),
                    _require_sha256(
                        streams.get("collocation_tape_sha256"),
                        "collocation_tape_sha256",
                    ),
                    _positive_int(streams.get("steps_hashed"), "steps_hashed"),
                )
            )
        if len(parameter_targets) != 1:
            raise ValueError(f"Descriptor parameter targets differ for training seed {seed}")
        if len(meta_signatures) != 1:
            raise ValueError(f"Amortized meta-training CRN tapes differ for seed {seed}")
        only_meta_signature = next(iter(meta_signatures))
        if only_meta_signature[3] != config.meta_training.steps:
            raise ValueError("Meta-training tape length differs from the configured steps")

        for task_index in range(4):
            deployment_signatures: set[tuple[int, str, int]] = set()
            for arm in FISHER_ARMS:
                record = records_by_arm_seed[(arm, seed)]
                deployments = _sequence(record["deployments"], "deployments")
                deployment = _mapping(deployments[task_index], "deployment")
                deployment_signatures.add(
                    (
                        _nonnegative_int(deployment.get("deployment_seed"), "deployment_seed"),
                        _require_sha256(
                            deployment.get("collocation_tape_sha256"),
                            "deployment.collocation_tape_sha256",
                        ),
                        _positive_int(
                            deployment.get("collocation_batches_hashed"),
                            "collocation_batches_hashed",
                        ),
                    )
                )
            if len(deployment_signatures) != 1:
                raise ValueError(
                    "Deployment seeds or collocation CRN tapes differ across arms: "
                    f"seed={seed}, task_index={task_index + 1}"
                )
            only_deployment_signature = next(iter(deployment_signatures))
            if only_deployment_signature[2] != config.deployment.steps:
                raise ValueError(
                    "Deployment tape length differs from the configured optimization steps"
                )


def _non_evidence_admission(profile: object, reason: str) -> dict[str, object]:
    """Return an explicit non-claim verdict for smoke or filtered summaries."""

    return {
        "evaluable": False,
        "profile": profile if isinstance(profile, str) else "unknown",
        "verdict": "not_evaluated",
        "admitted": False,
        "reason": reason,
    }


def _evidence_admission(
    summaries: Mapping[str, object],
    *,
    profile: Literal["evidence", "replication"],
    ordered_seeds: tuple[int, ...],
    required_paired_seed_wins: int,
) -> dict[str, object]:
    """Evaluate one locked paired-win and median-improvement graph claim gate."""

    if not ordered_seeds or len(set(ordered_seeds)) != len(ordered_seeds):
        raise ValueError("Admission seeds must be non-empty and unique")
    if not 1 <= required_paired_seed_wins <= len(ordered_seeds):
        raise ValueError("Required paired wins must be within the declared seed count")

    def seed_values(arm: str) -> dict[int, float]:
        arm_summary = _mapping(summaries[arm], f"summaries[{arm!r}]")
        rows = _sequence(arm_summary["seed_level"], "seed_level")
        values: dict[int, float] = {}
        for row_value in rows:
            row = _mapping(row_value, "seed_level row")
            seed = _nonnegative_int(row.get("training_seed"), "training_seed")
            metric = _finite_float(row.get("mean_oracle_best"), "mean_oracle_best")
            if metric < 0.0:
                raise ValueError("Oracle-best relative L2 must be non-negative")
            values[seed] = metric
        return values

    graph_values = seed_values("graph_m2")
    comparisons: dict[str, object] = {}
    components: dict[str, bool] = {}
    for comparator in ("term_set", "graph_m0"):
        comparator_values = seed_values(comparator)
        if set(graph_values) != set(comparator_values):
            raise RuntimeError("Admission comparison unexpectedly has unpaired seeds")
        paired_wins = sum(graph_values[seed] < comparator_values[seed] for seed in ordered_seeds)
        graph_median = float(np.median([graph_values[seed] for seed in ordered_seeds]))
        comparator_median = float(np.median([comparator_values[seed] for seed in ordered_seeds]))
        median_improvement = (
            (comparator_median - graph_median) / comparator_median
            if comparator_median > 0.0
            else float("-inf")
        )
        wins_pass = paired_wins >= required_paired_seed_wins
        improvement_pass = median_improvement >= 0.2
        comparison_pass = wins_pass and improvement_pass
        components[f"graph_m2_vs_{comparator}_paired_wins"] = wins_pass
        components[f"graph_m2_vs_{comparator}_median_improvement"] = improvement_pass
        comparisons[comparator] = {
            "paired_seed_wins": paired_wins,
            "paired_seed_total": len(ordered_seeds),
            "required_paired_seed_wins": required_paired_seed_wins,
            "paired_win_gate_passed": wins_pass,
            "graph_m2_median_oracle_best": graph_median,
            "comparator_median_oracle_best": comparator_median,
            "median_relative_improvement": median_improvement,
            "required_median_relative_improvement": 0.2,
            "median_improvement_gate_passed": improvement_pass,
            "passed": comparison_pass,
        }
    passed_components = sum(components.values())
    admitted = passed_components == len(components)
    verdict = "admitted" if admitted else ("null" if passed_components == 0 else "mixed")
    return {
        "evaluable": True,
        "profile": profile,
        "verdict": verdict,
        "admitted": admitted,
        "claim": "graph_m2 beats term_set and graph_m0 under the frozen paired gate",
        "components": components,
        "comparisons": comparisons,
    }


def summarize_fisher_results(
    records: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Hierarchically reduce four tasks within seed, then seeds within arm.

    Each input must be one complete raw arm/seed record.  The output retains all
    seed-level values; sample standard deviation is computed only across
    independent training seeds and is zero for a single-seed smoke run.  Records
    must share one protocol, exact config hash, and reference-bank hash.  Within
    each training seed, arms must contain the same four ordered held task IDs;
    any multi-arm summary must also have an identical independent-seed set for
    every arm.  A filtered single-arm summary remains valid.
    """

    if not records:
        raise ValueError("At least one raw Fisher record is required")
    grouped: dict[str, list[Mapping[str, object]]] = {}
    seen: set[tuple[str, int]] = set()
    cohort_identity: tuple[str, str, str] | None = None
    task_ids_by_seed: dict[int, tuple[str, ...]] = {}
    for record in records:
        if record.get("status") != "complete" or record.get("kind") != (
            "fisher_clean_room_arm_seed"
        ):
            raise ValueError("Only complete Fisher arm/seed records may be summarized")
        arm = record.get("arm")
        seed = record.get("training_seed")
        if not isinstance(arm, str) or isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("Raw record arm/training_seed is malformed")
        identity = (arm, seed)
        if identity in seen:
            raise ValueError(f"Duplicate arm/seed record {identity}")
        seen.add(identity)

        protocol_id = record.get("protocol_id")
        config_sha256 = record.get("config_sha256")
        reference_bank_sha256 = record.get("reference_bank_sha256")
        if any(
            not isinstance(value, str) or not value
            for value in (protocol_id, config_sha256, reference_bank_sha256)
        ):
            raise TypeError(
                "Raw record protocol_id/config_sha256/reference_bank_sha256 is malformed"
            )
        current_cohort = cast(
            tuple[str, str, str],
            (protocol_id, config_sha256, reference_bank_sha256),
        )
        if cohort_identity is None:
            cohort_identity = current_cohort
        elif current_cohort != cohort_identity:
            raise ValueError(
                "Cannot summarize records with mixed protocol, config, or reference bank"
            )

        deployments = _sequence(record["deployments"], "deployments")
        if len(deployments) != 4:
            raise ValueError("Every training seed must contain exactly four held tasks")
        current_task_ids: list[str] = []
        for deployment_value in deployments:
            deployment = _mapping(deployment_value, "deployment")
            task_id = deployment.get("task_id")
            if not isinstance(task_id, str) or not task_id:
                raise TypeError("deployment.task_id must be a non-empty string")
            current_task_ids.append(task_id)
        ordered_task_ids = tuple(current_task_ids)
        previous_task_ids = task_ids_by_seed.setdefault(seed, ordered_task_ids)
        if previous_task_ids != ordered_task_ids:
            raise ValueError(f"Ordered held task IDs differ across arms for training seed {seed}")
        grouped.setdefault(arm, []).append(record)

    if len(grouped) > 1:
        seed_sets = {
            arm: frozenset(int(record["training_seed"]) for record in arm_records)
            for arm, arm_records in grouped.items()
        }
        expected_seeds = next(iter(seed_sets.values()))
        if any(seeds != expected_seeds for seeds in seed_sets.values()):
            raise ValueError(
                "Every summarized arm must contain the same independent training-seed set"
            )

    first_config_value = records[0].get("config")
    first_config = (
        cast(Mapping[str, object], first_config_value)
        if isinstance(first_config_value, Mapping)
        else None
    )
    profile = first_config.get("profile") if first_config is not None else None
    locked_config: FisherExperimentConfig | None = None
    if profile in {"evidence", "replication"} and len(grouped) > 1:
        locked_config = FisherExperimentConfig.from_mapping(first_config)
        _validate_evidence_cohort(grouped, locked_config)

    summaries: dict[str, object] = {}
    for arm, arm_records in sorted(grouped.items()):
        seed_rows: list[dict[str, object]] = []
        total_hits = 0
        total_tasks = 0
        for record in sorted(arm_records, key=lambda row: int(row["training_seed"])):
            deployments = _sequence(record["deployments"], "deployments")
            if len(deployments) != 4:
                raise ValueError("Every training seed must contain exactly four held tasks")
            best_values: list[float] = []
            final_values: list[float] = []
            hits = 0
            for deployment_value in deployments:
                deployment = _mapping(deployment_value, "deployment")
                metrics = _mapping(deployment["metrics"], "deployment.metrics")
                oracle_best = _finite_float(metrics["oracle_best"], "metrics.oracle_best")
                final = _finite_float(metrics["final"], "metrics.final")
                if oracle_best < 0.0 or final < 0.0:
                    raise ValueError("Relative-L2 metrics must be non-negative")
                best_values.append(oracle_best)
                final_values.append(final)
                if not isinstance(metrics["hit"], bool):
                    raise TypeError("metrics.hit must be bool")
                hits += int(metrics["hit"])
            seed_rows.append(
                {
                    "training_seed": int(record["training_seed"]),
                    "mean_oracle_best": float(np.mean(best_values)),
                    "mean_final": float(np.mean(final_values)),
                    "hit_numerator": hits,
                    "hit_denominator": 4,
                    "hit_rate": hits / 4.0,
                }
            )
            total_hits += hits
            total_tasks += 4
        seed_best = np.asarray(
            [float(row["mean_oracle_best"]) for row in seed_rows], dtype=np.float64
        )
        seed_final = np.asarray([float(row["mean_final"]) for row in seed_rows], dtype=np.float64)
        summaries[arm] = {
            "n_independent_training_seeds": len(seed_rows),
            "n_nested_tasks_per_seed": 4,
            "seed_level": seed_rows,
            "oracle_best": {
                "mean": float(np.mean(seed_best)),
                "sample_std": (float(np.std(seed_best, ddof=1)) if len(seed_best) > 1 else 0.0),
                "median": float(np.median(seed_best)),
                "seed_values": seed_best.tolist(),
            },
            "final": {
                "mean": float(np.mean(seed_final)),
                "sample_std": (float(np.std(seed_final, ddof=1)) if len(seed_final) > 1 else 0.0),
                "median": float(np.median(seed_final)),
                "seed_values": seed_final.tolist(),
            },
            "hit_count": {
                "numerator": total_hits,
                "denominator": total_tasks,
                "rate": total_hits / total_tasks,
            },
        }
    if profile not in {"evidence", "replication"}:
        admission = _non_evidence_admission(profile, "profile_is_not_evidence")
    elif len(grouped) == 1:
        admission = _non_evidence_admission(profile, "single_arm_filtered_summary")
    else:
        if locked_config is None:
            raise RuntimeError("Validated locked Fisher config unexpectedly missing")
        required_wins = 4 if locked_config.profile == "evidence" else 8
        admission = _evidence_admission(
            summaries,
            profile=locked_config.profile,
            ordered_seeds=locked_config.training_seeds,
            required_paired_seed_wins=required_wins,
        )
    summary_content = {"arms": summaries, "admission": admission}
    return {
        "schema_version": 1,
        "kind": "fisher_clean_room_hierarchical_summary",
        "arms": summaries,
        "admission": admission,
        "summary_sha256": _canonical_hash(summary_content),
    }
