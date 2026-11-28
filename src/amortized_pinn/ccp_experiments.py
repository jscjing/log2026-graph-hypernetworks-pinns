"""CCP fixed-structure training, adaptation, and evaluation.

The five-arm experiment is configured in
``configs/ccp.json``.
Every arm uses the periodic coordinate map
``[xi, sin(2*pi*tau), cos(2*pi*tau)]``, and reference fields are used only
for scheduled evaluation. Raw coordinates have shape ``[n, 2]`` in
``(xi, tau)`` order and fields have shape ``[..., 2]`` in ``(N, Phi)`` order.

The public configuration parser requires all numerical settings and rejects
unknown keys. The evidence profile checks the fixed protocol, and each
arm/training-seed unit owns one append-only, atomically updated JSON ledger.
A retry restarts the same unit from step zero."""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch
from torch import Tensor, nn

from .ccp_cleanroom_model import (
    CCP_CONTINUITY_WEIGHT,
    CCP_ORTHOGONALITY_WEIGHT,
    CCP_POISSON_WEIGHT,
    CCPArm,
    CCPCleanroomBackbone,
    CCPConditionedModel,
    CCPGraphData,
    build_ccp_model,
    ccp_deployment_codes,
    ccp_operator_graph_data,
    ccp_physics_loss,
    ccp_row_normalized_adjacency,
    ccp_scratch_codes,
    make_ccp_descriptor,
)
from .ccp_cleanroom_protocols import (
    CCP_ALL_CELL_INDICES,
    CCP_CLEANROOM_PROTOCOL_ID,
    CCP_PRIMARY_CELL_INDICES,
    CCP_PROSPECTIVE_SPEC,
    CCP_TRAINING_SEEDS,
    CCPInstance,
    ccp_collocation_tape_sha256,
    ccp_derived_seed,
    ccp_random_tape_seeds,
    ccp_reference_cells,
    ccp_task_tape_sha256,
    make_ccp_cpu_generator,
    sample_ccp_collocation,
    sample_ccp_instance,
)
from .ccp_cleanroom_protocols import (
    CCP_ARMS as PROTOCOL_CCP_ARMS,
)
from .ccp_cleanroom_reference import (
    CCP_REFERENCE_PERIODIC_RELATIVE_L2_TOLERANCE,
    CCP_REFERENCE_TIMESTEP_RELATIVE_L2_TOLERANCE,
    CCPReferenceBank,
    CCPReferenceConfig,
    CCPReferenceSolution,
    CCPReferenceValidation,
    build_ccp_reference_bank,
    validate_ccp_reference,
)
from .metrics import fieldwise_relative_l2

CCPProfile = Literal["smoke_not_paper", "prospective_scaled"]
CCPDType = Literal["float32"]
ReferenceBankCallback = Callable[
    [tuple[CCPInstance, ...], "CCPReferenceSettings", Path], CCPReferenceBank
]

CCP_ARMS: tuple[CCPArm, ...] = cast(tuple[CCPArm, ...], PROTOCOL_CCP_ARMS)
_RESULT_KIND = "ccp_fixed_structure_arm_seed"
_COORDINATE_FEATURE_CONTRACT = "clean_periodic_3d"
_COORDINATE_FEATURES = ("xi", "sin(2*pi*tau)", "cos(2*pi*tau)")
_OPTIMIZER_NAME = "adam"
_SCHEDULE_NAME = "none"
_RETRY_CONTRACT = "deterministic_same_seed_full_retry_no_checkpoint"
_CODE_FILENAMES = (
    "ccp_cleanroom_model.py",
    "ccp_cleanroom_protocols.py",
    "ccp_cleanroom_reference.py",
    "ccp_experiments.py",
    "families.py",
    "metrics.py",
    "sampling.py",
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
    "primary_cell_indices",
    "zero_shot_cell_indices",
    "dtype",
    "device",
    "evaluation_batch_size",
    "deterministic",
    "torch_num_threads",
}


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise TypeError(f"{name} must be a JSON object with string keys")
    return cast(Mapping[str, object], value)


def _sequence(value: object, name: str) -> Sequence[object]:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a JSON array")
    return value


def _exact_keys(value: Mapping[str, object], expected: set[str], name: str) -> None:
    missing = sorted(expected - set(value))
    extra = sorted(set(value) - expected)
    if missing or extra:
        raise ValueError(f"{name} keys differ: missing={missing}, unknown={extra}")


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
    parsed = float(value)
    if not math.isfinite(parsed) or (positive and parsed <= 0.0):
        qualifier = "finite and positive" if positive else "finite"
        raise ValueError(f"{name} must be {qualifier}")
    return parsed


def _required_string(value: Mapping[str, object], key: str, name: str) -> str:
    candidate = value[key]
    if not isinstance(candidate, str) or not candidate:
        raise ValueError(f"{name}.{key} must be a non-empty string")
    return candidate


def _float_close(observed: float, expected: float) -> bool:
    return math.isclose(observed, expected, rel_tol=0.0, abs_tol=1.0e-15)


@dataclass(frozen=True, slots=True)
class CCPModelConfig:
    """Explicit shared backbone, coordinate, descriptor, and loss contract."""

    backbone_width: int
    coded_layers: int
    coordinate_feature_contract: str
    coordinate_features: tuple[str, ...]
    activation: str
    basis_initialization: str
    max_parameter_relative_mismatch: float
    continuity_loss_weight: float
    poisson_loss_weight: float
    meta_orthogonality_weight: float

    def __post_init__(self) -> None:
        _positive_int(self.backbone_width, "model.backbone_width")
        _positive_int(self.coded_layers, "model.coded_layers")
        if self.coordinate_feature_contract != _COORDINATE_FEATURE_CONTRACT:
            raise ValueError("model.coordinate_feature_contract must be clean_periodic_3d")
        if self.coordinate_features != _COORDINATE_FEATURES:
            raise ValueError("model.coordinate_features must name the frozen three-channel map")
        if self.activation != "tanh" or self.basis_initialization != "orthogonal":
            raise ValueError("CCP activation/basis_initialization must be tanh/orthogonal")
        mismatch = _finite_float(
            self.max_parameter_relative_mismatch,
            "model.max_parameter_relative_mismatch",
            positive=True,
        )
        if mismatch > 0.01:
            raise ValueError("model.max_parameter_relative_mismatch may not exceed 1%")
        continuity = _finite_float(
            self.continuity_loss_weight,
            "model.continuity_loss_weight",
            positive=True,
        )
        poisson = _finite_float(
            self.poisson_loss_weight,
            "model.poisson_loss_weight",
            positive=True,
        )
        if not _float_close(continuity + poisson, 1.0):
            raise ValueError("CCP residual-equation loss weights must sum to one")
        orthogonality = _finite_float(
            self.meta_orthogonality_weight,
            "model.meta_orthogonality_weight",
        )
        if orthogonality < 0.0:
            raise ValueError("model.meta_orthogonality_weight must be non-negative")

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> CCPModelConfig:
        """Parse a model object with exact keys and no defaults."""

        expected = {
            "backbone_width",
            "coded_layers",
            "coordinate_feature_contract",
            "coordinate_features",
            "activation",
            "basis_initialization",
            "max_parameter_relative_mismatch",
            "continuity_loss_weight",
            "poisson_loss_weight",
            "meta_orthogonality_weight",
        }
        _exact_keys(value, expected, "model")
        coordinates = _sequence(value["coordinate_features"], "model.coordinate_features")
        if any(not isinstance(item, str) or not item for item in coordinates):
            raise TypeError("model.coordinate_features must contain non-empty strings")
        return cls(
            backbone_width=_positive_int(value["backbone_width"], "model.backbone_width"),
            coded_layers=_positive_int(value["coded_layers"], "model.coded_layers"),
            coordinate_feature_contract=_required_string(
                value, "coordinate_feature_contract", "model"
            ),
            coordinate_features=tuple(cast(Sequence[str], coordinates)),
            activation=_required_string(value, "activation", "model"),
            basis_initialization=_required_string(value, "basis_initialization", "model"),
            max_parameter_relative_mismatch=_finite_float(
                value["max_parameter_relative_mismatch"],
                "model.max_parameter_relative_mismatch",
                positive=True,
            ),
            continuity_loss_weight=_finite_float(
                value["continuity_loss_weight"],
                "model.continuity_loss_weight",
                positive=True,
            ),
            poisson_loss_weight=_finite_float(
                value["poisson_loss_weight"],
                "model.poisson_loss_weight",
                positive=True,
            ),
            meta_orthogonality_weight=_finite_float(
                value["meta_orthogonality_weight"],
                "model.meta_orthogonality_weight",
            ),
        )

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-compatible exact model contract."""

        return {
            "backbone_width": self.backbone_width,
            "coded_layers": self.coded_layers,
            "coordinate_feature_contract": self.coordinate_feature_contract,
            "coordinate_features": list(self.coordinate_features),
            "activation": self.activation,
            "basis_initialization": self.basis_initialization,
            "max_parameter_relative_mismatch": self.max_parameter_relative_mismatch,
            "continuity_loss_weight": self.continuity_loss_weight,
            "poisson_loss_weight": self.poisson_loss_weight,
            "meta_orthogonality_weight": self.meta_orthogonality_weight,
        }


@dataclass(frozen=True, slots=True)
class CCPOptimizationConfig:
    """One explicit fresh-collocation Adam optimization phase."""

    steps: int
    learning_rate: float
    n_interior: int
    report_every: int
    optimizer: str
    schedule: str
    early_stopping: bool
    mode: str
    curriculum_hold_steps: int | None
    curriculum_full_step: int | None

    def __post_init__(self) -> None:
        for name in ("steps", "n_interior", "report_every"):
            _positive_int(getattr(self, name), name)
        _finite_float(self.learning_rate, "learning_rate", positive=True)
        if self.steps % self.report_every != 0:
            raise ValueError("steps must be divisible by report_every")
        if self.optimizer != _OPTIMIZER_NAME or self.schedule != _SCHEDULE_NAME:
            raise ValueError("CCP optimization requires Adam with no schedule")
        if not isinstance(self.early_stopping, bool) or self.early_stopping:
            raise ValueError("CCP optimization requires early_stopping=false")
        if self.mode not in {"amortized", "full_finetune"}:
            raise ValueError("optimization mode must be amortized or full_finetune")
        if self.mode == "amortized":
            if self.curriculum_hold_steps is None or self.curriculum_full_step is None:
                raise ValueError("amortized optimization requires both curriculum steps")
            _nonnegative_int(self.curriculum_hold_steps, "curriculum_hold_steps")
            _positive_int(self.curriculum_full_step, "curriculum_full_step")
            if self.curriculum_hold_steps >= self.curriculum_full_step:
                raise ValueError("curriculum_hold_steps must precede curriculum_full_step")
        elif self.curriculum_hold_steps is not None or self.curriculum_full_step is not None:
            raise ValueError("full_finetune must set both curriculum fields to null")

    @classmethod
    def from_mapping(cls, value: Mapping[str, object], name: str) -> CCPOptimizationConfig:
        """Parse one exact optimization object."""

        expected = {
            "steps",
            "learning_rate",
            "n_interior",
            "report_every",
            "optimizer",
            "schedule",
            "early_stopping",
            "mode",
            "curriculum_hold_steps",
            "curriculum_full_step",
        }
        _exact_keys(value, expected, name)
        early_stopping = value["early_stopping"]
        if not isinstance(early_stopping, bool):
            raise TypeError(f"{name}.early_stopping must be bool")
        hold_raw = value["curriculum_hold_steps"]
        full_raw = value["curriculum_full_step"]
        hold = (
            None
            if hold_raw is None
            else _nonnegative_int(hold_raw, f"{name}.curriculum_hold_steps")
        )
        full = None if full_raw is None else _positive_int(full_raw, f"{name}.curriculum_full_step")
        return cls(
            steps=_positive_int(value["steps"], f"{name}.steps"),
            learning_rate=_finite_float(
                value["learning_rate"], f"{name}.learning_rate", positive=True
            ),
            n_interior=_positive_int(value["n_interior"], f"{name}.n_interior"),
            report_every=_positive_int(value["report_every"], f"{name}.report_every"),
            optimizer=_required_string(value, "optimizer", name),
            schedule=_required_string(value, "schedule", name),
            early_stopping=early_stopping,
            mode=_required_string(value, "mode", name),
            curriculum_hold_steps=hold,
            curriculum_full_step=full,
        )

    def as_dict(self) -> dict[str, object]:
        """Return an exact JSON-compatible phase object."""

        return asdict(self)


def _solver_reference_from_mapping(value: Mapping[str, object]) -> CCPReferenceConfig:
    """Parse every solver dataclass field without public numerical defaults."""

    reference_fields = fields(CCPReferenceConfig)
    expected = {field.name for field in reference_fields}
    _exact_keys(value, expected, "reference.solver")
    template = CCPReferenceConfig.full_scale()
    arguments: dict[str, object] = {}
    for field in reference_fields:
        raw = value[field.name]
        template_value = getattr(template, field.name)
        if isinstance(template_value, tuple):
            sequence = _sequence(raw, f"reference.solver.{field.name}")
            arguments[field.name] = tuple(sequence)
        else:
            arguments[field.name] = raw
    return CCPReferenceConfig(**arguments)


@dataclass(frozen=True, slots=True)
class CCPReferenceSettings:
    """Reference-bank construction and pre-run validation admission contract."""

    solver: CCPReferenceConfig
    apply_validity_screen: bool
    require_all_cells: bool
    validation_required: bool
    validation_cell_indices: tuple[int, ...]
    periodic_tolerance: float
    timestep_tolerance: float

    def __post_init__(self) -> None:
        if not isinstance(self.solver, CCPReferenceConfig):
            raise TypeError("reference.solver must be CCPReferenceConfig")
        for name in (
            "apply_validity_screen",
            "require_all_cells",
            "validation_required",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"reference.{name} must be bool")
        if not self.require_all_cells:
            raise ValueError("reference.require_all_cells must be true")
        if not self.validation_cell_indices or len(set(self.validation_cell_indices)) != len(
            self.validation_cell_indices
        ):
            raise ValueError("reference.validation_cell_indices must be non-empty and unique")
        if any(index not in CCP_ALL_CELL_INDICES for index in self.validation_cell_indices):
            raise ValueError("reference.validation_cell_indices contains an unknown cell")
        _finite_float(
            self.periodic_tolerance,
            "reference.periodic_tolerance",
            positive=True,
        )
        _finite_float(
            self.timestep_tolerance,
            "reference.timestep_tolerance",
            positive=True,
        )

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> CCPReferenceSettings:
        """Parse exact solver, screen, full-bank, and validation settings."""

        expected = {
            "solver",
            "apply_validity_screen",
            "require_all_cells",
            "validation_required",
            "validation_cell_indices",
            "periodic_tolerance",
            "timestep_tolerance",
        }
        _exact_keys(value, expected, "reference")
        flags: dict[str, bool] = {}
        for name in (
            "apply_validity_screen",
            "require_all_cells",
            "validation_required",
        ):
            candidate = value[name]
            if not isinstance(candidate, bool):
                raise TypeError(f"reference.{name} must be bool")
            flags[name] = candidate
        cells = _sequence(
            value["validation_cell_indices"],
            "reference.validation_cell_indices",
        )
        return cls(
            solver=_solver_reference_from_mapping(_mapping(value["solver"], "reference.solver")),
            apply_validity_screen=flags["apply_validity_screen"],
            require_all_cells=flags["require_all_cells"],
            validation_required=flags["validation_required"],
            validation_cell_indices=tuple(
                _nonnegative_int(item, f"reference.validation_cell_indices[{index}]")
                for index, item in enumerate(cells)
            ),
            periodic_tolerance=_finite_float(
                value["periodic_tolerance"],
                "reference.periodic_tolerance",
                positive=True,
            ),
            timestep_tolerance=_finite_float(
                value["timestep_tolerance"],
                "reference.timestep_tolerance",
                positive=True,
            ),
        )

    def as_dict(self) -> dict[str, object]:
        """Return a canonical JSON-compatible reference contract."""

        return {
            "solver": cast(dict[str, object], asdict(self.solver)),
            "apply_validity_screen": self.apply_validity_screen,
            "require_all_cells": self.require_all_cells,
            "validation_required": self.validation_required,
            "validation_cell_indices": list(self.validation_cell_indices),
            "periodic_tolerance": self.periodic_tolerance,
            "timestep_tolerance": self.timestep_tolerance,
        }


@dataclass(frozen=True, slots=True)
class CCPExperimentConfig:
    """Complete strict configuration for one prospective CCP sweep."""

    schema_version: int
    experiment_name: str
    profile: CCPProfile
    protocol_id: str
    arms: tuple[CCPArm, ...]
    training_seeds: tuple[int, ...]
    model: CCPModelConfig
    meta_training: CCPOptimizationConfig
    deployment: CCPOptimizationConfig
    reference: CCPReferenceSettings
    primary_cell_indices: tuple[int, ...]
    zero_shot_cell_indices: tuple[int, ...]
    dtype: CCPDType
    device: str
    evaluation_batch_size: int
    deterministic: bool
    torch_num_threads: int

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("Only CCP config schema_version=1 is supported")
        if not self.experiment_name:
            raise ValueError("experiment_name must be non-empty")
        if self.profile not in {"smoke_not_paper", "prospective_scaled"}:
            raise ValueError("profile must be smoke_not_paper or prospective_scaled")
        if self.protocol_id != CCP_CLEANROOM_PROTOCOL_ID:
            raise ValueError("protocol_id does not match the CCP prospective protocol")
        if not self.arms or len(set(self.arms)) != len(self.arms):
            raise ValueError("arms must be non-empty and unique")
        if any(arm not in CCP_ARMS for arm in self.arms):
            raise ValueError(f"arms must be drawn from {CCP_ARMS}")
        if not self.training_seeds or len(set(self.training_seeds)) != len(self.training_seeds):
            raise ValueError("training_seeds must be non-empty and unique")
        for seed in self.training_seeds:
            _nonnegative_int(seed, "training_seed")
        if not self.primary_cell_indices or len(set(self.primary_cell_indices)) != len(
            self.primary_cell_indices
        ):
            raise ValueError("primary_cell_indices must be non-empty and unique")
        if not self.zero_shot_cell_indices or len(set(self.zero_shot_cell_indices)) != len(
            self.zero_shot_cell_indices
        ):
            raise ValueError("zero_shot_cell_indices must be non-empty and unique")
        if any(index not in CCP_ALL_CELL_INDICES for index in self.primary_cell_indices):
            raise ValueError("primary_cell_indices contains an unknown reference cell")
        if any(index not in CCP_ALL_CELL_INDICES for index in self.zero_shot_cell_indices):
            raise ValueError("zero_shot_cell_indices contains an unknown reference cell")
        if self.dtype != "float32" or self.device != "cpu":
            raise ValueError("CCP experiments are CPU float32 only")
        _positive_int(self.evaluation_batch_size, "evaluation_batch_size")
        if not isinstance(self.deterministic, bool):
            raise TypeError("deterministic must be bool")
        _positive_int(self.torch_num_threads, "torch_num_threads")
        if self.meta_training.mode != "amortized":
            raise ValueError("meta_training.mode must be amortized")
        if self.deployment.mode != "full_finetune":
            raise ValueError("deployment.mode must be full_finetune")
        if self.profile == "prospective_scaled":
            self._validate_prospective_lock()

    def _validate_prospective_lock(self) -> None:
        """Fail closed on every frozen scientific setting."""

        spec = CCP_PROSPECTIVE_SPEC
        required_equalities: tuple[tuple[str, object, object], ...] = (
            ("experiment_name", self.experiment_name, spec.experiment_id),
            ("arms", self.arms, CCP_ARMS),
            ("training_seeds", self.training_seeds, CCP_TRAINING_SEEDS),
            ("primary_cell_indices", self.primary_cell_indices, CCP_PRIMARY_CELL_INDICES),
            ("zero_shot_cell_indices", self.zero_shot_cell_indices, CCP_ALL_CELL_INDICES),
            ("model.backbone_width", self.model.backbone_width, spec.backbone_width),
            ("model.coded_layers", self.model.coded_layers, spec.coded_layers),
            ("model.activation", self.model.activation, spec.activation),
            (
                "model.basis_initialization",
                self.model.basis_initialization,
                spec.basis_initialization,
            ),
            ("meta_training.steps", self.meta_training.steps, spec.meta_steps),
            ("meta_training.n_interior", self.meta_training.n_interior, spec.n_interior),
            ("meta_training.report_every", self.meta_training.report_every, spec.report_every),
            (
                "meta_training.curriculum_hold_steps",
                self.meta_training.curriculum_hold_steps,
                spec.curriculum_hold_steps,
            ),
            (
                "meta_training.curriculum_full_step",
                self.meta_training.curriculum_full_step,
                spec.curriculum_full_step,
            ),
            ("deployment.steps", self.deployment.steps, spec.deployment_steps),
            ("deployment.n_interior", self.deployment.n_interior, spec.n_interior),
            ("deployment.report_every", self.deployment.report_every, spec.report_every),
            ("torch_num_threads", self.torch_num_threads, spec.torch_threads_per_process),
        )
        for name, observed, expected in required_equalities:
            if observed != expected:
                raise ValueError(f"Prospective profile requires {name}={expected!r}")
        for name, observed, expected in (
            (
                "meta_training.learning_rate",
                self.meta_training.learning_rate,
                spec.learning_rate,
            ),
            (
                "deployment.learning_rate",
                self.deployment.learning_rate,
                spec.learning_rate,
            ),
            (
                "model.continuity_loss_weight",
                self.model.continuity_loss_weight,
                CCP_CONTINUITY_WEIGHT,
            ),
            (
                "model.poisson_loss_weight",
                self.model.poisson_loss_weight,
                CCP_POISSON_WEIGHT,
            ),
            (
                "model.meta_orthogonality_weight",
                self.model.meta_orthogonality_weight,
                CCP_ORTHOGONALITY_WEIGHT,
            ),
        ):
            if not _float_close(observed, expected):
                raise ValueError(f"Prospective profile requires {name}={expected!r}")
        if self.reference.solver != CCPReferenceConfig.full_scale():
            raise ValueError("Prospective profile requires CCPReferenceConfig.full_scale()")
        if not (
            self.reference.apply_validity_screen
            and self.reference.require_all_cells
            and self.reference.validation_required
        ):
            raise ValueError("Prospective profile requires screening, all cells, and validation")
        if self.reference.validation_cell_indices != CCP_PRIMARY_CELL_INDICES:
            raise ValueError("Prospective profile validates primary cells 5 and 6")
        if not _float_close(
            self.reference.periodic_tolerance,
            CCP_REFERENCE_PERIODIC_RELATIVE_L2_TOLERANCE,
        ):
            raise ValueError("Prospective profile requires the frozen reference periodic tolerance")
        if not _float_close(
            self.reference.timestep_tolerance,
            CCP_REFERENCE_TIMESTEP_RELATIVE_L2_TOLERANCE,
        ):
            raise ValueError("Prospective profile requires the frozen reference timestep tolerance")
        if self.model.max_parameter_relative_mismatch != 0.01:
            raise ValueError("Prospective profile requires a 1% parameter mismatch ceiling")
        if not self.deterministic:
            raise ValueError("Prospective profile requires deterministic=true")

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> CCPExperimentConfig:
        """Parse an exact top-level CCP configuration."""

        _exact_keys(value, _TOP_LEVEL_KEYS, "config")
        arms_raw = _sequence(value["arms"], "arms")
        seeds_raw = _sequence(value["training_seeds"], "training_seeds")
        primary_raw = _sequence(value["primary_cell_indices"], "primary_cell_indices")
        zero_raw = _sequence(value["zero_shot_cell_indices"], "zero_shot_cell_indices")
        if any(not isinstance(arm, str) for arm in arms_raw):
            raise TypeError("arms must contain strings")
        profile = value["profile"]
        dtype = value["dtype"]
        device = value["device"]
        deterministic = value["deterministic"]
        if not isinstance(profile, str):
            raise TypeError("profile must be a string")
        if not isinstance(dtype, str) or not isinstance(device, str):
            raise TypeError("dtype and device must be strings")
        if not isinstance(deterministic, bool):
            raise TypeError("deterministic must be bool")
        return cls(
            schema_version=_positive_int(value["schema_version"], "schema_version"),
            experiment_name=_required_string(value, "experiment_name", "config"),
            profile=cast(CCPProfile, profile),
            protocol_id=_required_string(value, "protocol_id", "config"),
            arms=tuple(cast(Sequence[CCPArm], arms_raw)),
            training_seeds=tuple(
                _nonnegative_int(seed, f"training_seeds[{index}]")
                for index, seed in enumerate(seeds_raw)
            ),
            model=CCPModelConfig.from_mapping(_mapping(value["model"], "model")),
            meta_training=CCPOptimizationConfig.from_mapping(
                _mapping(value["meta_training"], "meta_training"), "meta_training"
            ),
            deployment=CCPOptimizationConfig.from_mapping(
                _mapping(value["deployment"], "deployment"), "deployment"
            ),
            reference=CCPReferenceSettings.from_mapping(_mapping(value["reference"], "reference")),
            primary_cell_indices=tuple(
                _nonnegative_int(item, f"primary_cell_indices[{index}]")
                for index, item in enumerate(primary_raw)
            ),
            zero_shot_cell_indices=tuple(
                _nonnegative_int(item, f"zero_shot_cell_indices[{index}]")
                for index, item in enumerate(zero_raw)
            ),
            dtype=cast(CCPDType, dtype),
            device=device,
            evaluation_batch_size=_positive_int(
                value["evaluation_batch_size"], "evaluation_batch_size"
            ),
            deterministic=deterministic,
            torch_num_threads=_positive_int(value["torch_num_threads"], "torch_num_threads"),
        )

    def as_dict(self) -> dict[str, object]:
        """Return the canonical JSON configuration embedded in every record."""

        return {
            "schema_version": self.schema_version,
            "experiment_name": self.experiment_name,
            "profile": self.profile,
            "protocol_id": self.protocol_id,
            "arms": list(self.arms),
            "training_seeds": list(self.training_seeds),
            "model": self.model.as_dict(),
            "meta_training": self.meta_training.as_dict(),
            "deployment": self.deployment.as_dict(),
            "reference": self.reference.as_dict(),
            "primary_cell_indices": list(self.primary_cell_indices),
            "zero_shot_cell_indices": list(self.zero_shot_cell_indices),
            "dtype": self.dtype,
            "device": self.device,
            "evaluation_batch_size": self.evaluation_batch_size,
            "deterministic": self.deterministic,
            "torch_num_threads": self.torch_num_threads,
        }


@dataclass(frozen=True, slots=True)
class CCPRunUnit:
    """One independent arm/training-seed result identity."""

    arm: CCPArm
    training_seed: int

    @property
    def output_name(self) -> str:
        """Return the exclusive result filename for this unit."""

        return f"{self.arm}--seed-{self.training_seed}.json"


def load_ccp_config(path: Path) -> CCPExperimentConfig:
    """Load and strictly validate one UTF-8 CCP JSON configuration."""

    if not isinstance(path, Path):
        raise TypeError("path must be pathlib.Path")
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    return CCPExperimentConfig.from_mapping(_mapping(value, "config"))


def build_ccp_run_plan(
    config: CCPExperimentConfig,
    arms: Sequence[str] | None = None,
    training_seeds: Sequence[int] | None = None,
) -> tuple[CCPRunUnit, ...]:
    """Return an arm-major filtered plan without executing it."""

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
        CCPRunUnit(cast(CCPArm, arm), seed) for arm in selected_arms for seed in selected_seeds
    )


def _canonical_hash(value: object) -> str:
    """Return a SHA-256 over canonical finite ASCII JSON."""

    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def _code_record() -> dict[str, object]:
    """Hash every local module capable of altering a CCP result."""

    directory = Path(__file__).resolve().parent
    paths = tuple(directory / name for name in _CODE_FILENAMES)
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"CCP provenance modules are missing: {missing}")
    file_hashes = {path.name: _file_sha256(path) for path in paths}
    return {
        "git_commit": _git_commit(directory),
        "files": file_hashes,
        "sha256": _canonical_hash(file_hashes),
    }


def current_ccp_code_sha256() -> str:
    """Return the current complete CCP execution-code digest."""

    return cast(str, _code_record()["sha256"])


def _environment_record(config: CCPExperimentConfig) -> dict[str, object]:
    """Record numerical runtime identity and hash it as one object."""

    value: dict[str, object] = {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": _package_version("scipy"),
        "device": config.device,
        "dtype": config.dtype,
        "deterministic_algorithms": config.deterministic,
        "torch_num_threads": config.torch_num_threads,
    }
    value["sha256"] = _canonical_hash(value)
    return value


def _ccp_run_identity(config_sha256: str, arm: CCPArm, training_seed: int) -> str:
    return _canonical_hash(
        {
            "kind": _RESULT_KIND,
            "config_sha256": config_sha256,
            "arm": arm,
            "training_seed": training_seed,
        }
    )


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _atomic_json_create(path: Path, value: Mapping[str, object]) -> None:
    """Create one finite JSON artifact atomically without overwriting."""

    destination = path.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, destination)
        except FileExistsError:
            raise FileExistsError(
                f"Refusing to overwrite existing artifact: {destination}"
            ) from None
        temporary.unlink()
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_json_replace(path: Path, value: Mapping[str, object]) -> None:
    """Atomically replace a previously identity-validated JSON ledger."""

    destination = path.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def _reference_validation_code_record() -> dict[str, object]:
    """Bind a validation manifest to protocol and numerical reference code."""

    directory = Path(__file__).resolve().parent
    paths = (
        directory / "ccp_cleanroom_protocols.py",
        directory / "ccp_cleanroom_reference.py",
    )
    file_hashes = {path.name: _file_sha256(path) for path in paths}
    return {"files": file_hashes, "sha256": _canonical_hash(file_hashes)}


def _reference_numeric_environment() -> dict[str, object]:
    """Bind the reference gate to the numerical stack that produced it."""

    value: dict[str, object] = {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "scipy": _package_version("scipy"),
    }
    value["sha256"] = _canonical_hash(value)
    return value


def _reference_bank_record(bank: CCPReferenceBank) -> dict[str, object]:
    """Return the ordered logical hashes bound by a prepared bank."""

    return {
        "configuration_sha256": bank.config.canonical_sha256,
        "cell_indices": bank.cell_indices.tolist(),
        "omitted_cell_indices": list(bank.omitted_cell_indices),
        "solution_sha256": list(bank.solution_sha256),
        "bank_sha256": bank.bank_sha256,
    }


def _reference_validation_identity(config: CCPExperimentConfig) -> str:
    """Return the stable identity of the required primary-cell gate."""

    return _canonical_hash(
        {
            "kind": "ccp_reference_validation",
            "protocol_id": config.protocol_id,
            "reference": config.reference.as_dict(),
            "validation_cell_indices": list(config.reference.validation_cell_indices),
        }
    )


def ccp_reference_validation_path(
    config: CCPExperimentConfig,
    cache_directory: Path,
) -> Path:
    """Return the canonical immutable validation-manifest path."""

    if not isinstance(config, CCPExperimentConfig) or not isinstance(cache_directory, Path):
        raise TypeError("config/cache_directory use CCPExperimentConfig/pathlib.Path")
    identity = _reference_validation_identity(config)
    return cache_directory.resolve() / f"validation--{identity}.json"


def _validation_record(validation: CCPReferenceValidation) -> dict[str, object]:
    """Serialize one full primary-cell reference validation."""

    instance = validation.instance
    return {
        "cell_index": instance.cell_index,
        "task_id": instance.task_id,
        "voltage_v": instance.voltage_v,
        "source_rate_m3_s": instance.source_rate_m3_s,
        "periodic_field_relative_l2": list(validation.periodic_field_relative_l2),
        "timestep_field_relative_l2": list(validation.timestep_field_relative_l2),
        "periodic_tolerance": validation.periodic_tolerance,
        "timestep_tolerance": validation.timestep_tolerance,
        "passed": validation.passed,
    }


def _validate_reference_manifest(
    config: CCPExperimentConfig,
    value: Mapping[str, object],
) -> dict[str, object]:
    """Validate every identity, code, tolerance, cell, and self-hash field."""

    expected_top = {
        "schema_version",
        "kind",
        "created_at_utc",
        "protocol_id",
        "validation_identity",
        "reference",
        "reference_code",
        "numeric_environment",
        "bank",
        "records",
        "manifest_sha256",
    }
    _exact_keys(value, expected_top, "reference validation manifest")
    expected_identity = _reference_validation_identity(config)
    expected_values = {
        "schema_version": 1,
        "kind": "ccp_reference_validation",
        "protocol_id": config.protocol_id,
        "validation_identity": expected_identity,
        "reference": config.reference.as_dict(),
    }
    for name, expected in expected_values.items():
        if value.get(name) != expected:
            raise ValueError(f"Reference validation manifest {name} does not match config")
    code = _mapping(value["reference_code"], "reference_code")
    current_code = _reference_validation_code_record()
    if code != current_code:
        raise ValueError("Reference validation code hash differs from the current solver")
    numeric_environment = _mapping(value["numeric_environment"], "reference numeric_environment")
    if numeric_environment != _reference_numeric_environment():
        raise ValueError("Reference validation numerical environment differs from current runtime")
    bank_record = _mapping(value["bank"], "reference validation bank")
    expected_bank_keys = {
        "configuration_sha256",
        "cell_indices",
        "omitted_cell_indices",
        "solution_sha256",
        "bank_sha256",
    }
    _exact_keys(bank_record, expected_bank_keys, "reference validation bank")
    if bank_record["configuration_sha256"] != config.reference.solver.canonical_sha256:
        raise ValueError("Reference validation bank uses a different solver config")
    if bank_record["cell_indices"] != list(config.zero_shot_cell_indices):
        raise ValueError("Reference validation bank does not contain ordered cells 0--11")
    if bank_record["omitted_cell_indices"] != []:
        raise ValueError("Reference validation bank may not omit any cell")
    solution_hashes = _sequence(
        bank_record["solution_sha256"], "reference validation solution_sha256"
    )
    if len(solution_hashes) != len(config.zero_shot_cell_indices) or any(
        not isinstance(item, str) or len(item) != 64 for item in solution_hashes
    ):
        raise ValueError("Reference validation bank solution hashes are malformed")
    bank_sha256 = bank_record["bank_sha256"]
    if not isinstance(bank_sha256, str) or len(bank_sha256) != 64:
        raise ValueError("Reference validation bank_sha256 is malformed")
    records = _sequence(value["records"], "reference validation records")
    expected_cells = config.reference.validation_cell_indices
    if len(records) != len(expected_cells):
        raise ValueError("Reference validation manifest has the wrong record count")
    observed_cells: list[int] = []
    for position, row_value in enumerate(records):
        row = _mapping(row_value, "reference validation record")
        expected_row_keys = {
            "cell_index",
            "task_id",
            "voltage_v",
            "source_rate_m3_s",
            "periodic_field_relative_l2",
            "timestep_field_relative_l2",
            "periodic_tolerance",
            "timestep_tolerance",
            "passed",
        }
        _exact_keys(row, expected_row_keys, "reference validation record")
        cell_index = row["cell_index"]
        if isinstance(cell_index, bool) or not isinstance(cell_index, int):
            raise TypeError("reference validation cell_index must be int")
        if cell_index != expected_cells[position]:
            raise ValueError("Reference validation cells are not in the configured order")
        instance = ccp_reference_cells()[cell_index]
        if (
            row["task_id"] != instance.task_id
            or row["voltage_v"] != instance.voltage_v
            or row["source_rate_m3_s"] != instance.source_rate_m3_s
        ):
            raise ValueError("Reference validation record controls do not match its cell")
        periodic = _sequence(
            row["periodic_field_relative_l2"],
            "periodic_field_relative_l2",
        )
        timestep = _sequence(
            row["timestep_field_relative_l2"],
            "timestep_field_relative_l2",
        )
        if len(periodic) != 2 or len(timestep) != 2:
            raise ValueError("Reference validation errors must contain N and Phi values")
        periodic_values = tuple(
            _finite_float(item, f"periodic_field_relative_l2[{index}]")
            for index, item in enumerate(periodic)
        )
        timestep_values = tuple(
            _finite_float(item, f"timestep_field_relative_l2[{index}]")
            for index, item in enumerate(timestep)
        )
        if any(item < 0.0 for item in periodic_values + timestep_values):
            raise ValueError("Reference validation errors must be non-negative")
        if not _float_close(
            _finite_float(row["periodic_tolerance"], "periodic_tolerance", positive=True),
            config.reference.periodic_tolerance,
        ) or not _float_close(
            _finite_float(row["timestep_tolerance"], "timestep_tolerance", positive=True),
            config.reference.timestep_tolerance,
        ):
            raise ValueError("Reference validation record uses different tolerances")
        passed = row["passed"]
        if not isinstance(passed, bool) or not passed:
            raise ValueError("Every required primary reference validation must pass")
        if (
            max(periodic_values) > config.reference.periodic_tolerance
            or max(timestep_values) > config.reference.timestep_tolerance
        ):
            raise ValueError("Reference validation passed flag conflicts with its errors")
        observed_cells.append(cell_index)
    if tuple(observed_cells) != expected_cells:
        raise RuntimeError("Reference validation record ordering changed unexpectedly")
    manifest_hash = value["manifest_sha256"]
    if not isinstance(manifest_hash, str):
        raise TypeError("reference validation manifest_sha256 must be a string")
    unhashed = dict(value)
    unhashed.pop("manifest_sha256")
    if _canonical_hash(unhashed) != manifest_hash:
        raise ValueError("Reference validation manifest hash does not match its payload")
    return dict(value)


def load_ccp_reference_validation_manifest(
    config: CCPExperimentConfig,
    cache_directory: Path,
) -> dict[str, object]:
    """Load the immutable, current-code validation gate required by evidence."""

    path = ccp_reference_validation_path(config, cache_directory)
    if not path.is_file():
        raise FileNotFoundError(
            "Required CCP reference validation manifest is absent; run the prepare CLI first: "
            f"{path}"
        )
    value = json.loads(path.read_text(encoding="utf-8"))
    return _validate_reference_manifest(config, _mapping(value, "reference manifest"))


def prepare_ccp_reference_artifacts(
    config: CCPExperimentConfig,
    cache_directory: Path,
    *,
    validator: Callable[..., CCPReferenceValidation] = validate_ccp_reference,
    reference_solver_callback: Callable[..., CCPReferenceSolution] | None = None,
) -> tuple[dict[str, object], CCPReferenceBank]:
    """Validate primary cells, write one manifest, and cache all twelve cells.

    This explicit pre-run operation is intentionally separate from descriptor
    training.  The prospective runner only consumes the resulting immutable
    manifest and full bank; it never changes validation tolerances after seeing
    model results.
    """

    if not callable(validator):
        raise TypeError("validator must be callable")
    cache = cache_directory.resolve()
    cells = ccp_reference_cells()
    validations: list[CCPReferenceValidation] = []
    for cell_index in config.reference.validation_cell_indices:
        keyword_arguments: dict[str, object] = {
            "config": config.reference.solver,
            "periodic_tolerance": config.reference.periodic_tolerance,
            "timestep_tolerance": config.reference.timestep_tolerance,
        }
        if reference_solver_callback is not None:
            keyword_arguments["solver"] = reference_solver_callback
        validation = validator(cells[cell_index], **keyword_arguments)
        if not isinstance(validation, CCPReferenceValidation) or not validation.passed:
            raise RuntimeError(f"CCP reference validation failed for cell {cell_index}")
        validations.append(validation)
    solver_arguments: dict[str, object] = {}
    if reference_solver_callback is not None:
        solver_arguments["solver"] = reference_solver_callback
    bank = build_ccp_reference_bank(
        cells,
        config=config.reference.solver,
        cache_directory=cache,
        apply_validity_screen=config.reference.apply_validity_screen,
        require_primary_cells=True,
        **solver_arguments,
    )
    _validate_full_reference_bank(config, bank)

    manifest: dict[str, object] = {
        "schema_version": 1,
        "kind": "ccp_reference_validation",
        "created_at_utc": _utc_now(),
        "protocol_id": config.protocol_id,
        "validation_identity": _reference_validation_identity(config),
        "reference": config.reference.as_dict(),
        "reference_code": _reference_validation_code_record(),
        "numeric_environment": _reference_numeric_environment(),
        "bank": _reference_bank_record(bank),
        "records": [_validation_record(value) for value in validations],
    }
    manifest["manifest_sha256"] = _canonical_hash(manifest)
    _validate_reference_manifest(config, manifest)
    manifest_path = ccp_reference_validation_path(config, cache)
    _atomic_json_create(manifest_path, manifest)
    return manifest, bank


def _validate_full_reference_bank(
    config: CCPExperimentConfig,
    bank: CCPReferenceBank,
) -> None:
    """Require the exact ordered 12-cell bank used by zero-shot evaluation."""

    if not isinstance(bank, CCPReferenceBank):
        raise TypeError("reference callback must return CCPReferenceBank")
    if bank.config != config.reference.solver:
        raise ValueError("reference bank solver config differs from the run config")
    if bank.omitted_cell_indices:
        raise ValueError("CCP evidence bank may not omit any reference cell")
    if tuple(int(value) for value in bank.cell_indices) != config.zero_shot_cell_indices:
        raise ValueError("CCP reference bank must retain all 12 cells in configured order")
    if bank.fields.shape[0] != len(config.zero_shot_cell_indices):
        raise ValueError("CCP reference bank field count disagrees with cell identities")


def _validate_manifest_bank(
    manifest: Mapping[str, object],
    bank: CCPReferenceBank,
) -> None:
    """Require the consumed bank to be exactly the prepared manifest bank."""

    prepared = _mapping(manifest["bank"], "reference validation bank")
    observed = _reference_bank_record(bank)
    if prepared != observed:
        raise ValueError("Runtime reference bank differs from the prepared validation bank")


@contextmanager
def _torch_runtime(config: CCPExperimentConfig) -> Any:
    """Temporarily apply deterministic CPU/thread/RNG state and restore it."""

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


def _tensor_sha256(name: str, tensor: Tensor) -> str:
    """Hash one exact CPU tensor with its scientific name, dtype, and shape."""

    cpu = tensor.detach().to(device="cpu").contiguous()
    digest = hashlib.sha256(
        json.dumps(
            {
                "name": name,
                "dtype": str(cpu.dtype),
                "shape": list(cpu.shape),
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
    )
    digest.update(cpu.numpy().tobytes(order="C"))
    return digest.hexdigest()


def _state_dict_sha256(model: nn.Module) -> str:
    """Hash an ordered state dictionary including every tensor byte."""

    state = model.state_dict()
    return _canonical_hash(
        {
            "keys": list(state),
            "tensors": {
                name: _tensor_sha256(f"state_dict.{name}", tensor) for name, tensor in state.items()
            },
        }
    )


def _graph_pair_initialization_certificate(model_seed: int) -> dict[str, object]:
    """Build fresh graph arms and bind their bitwise-equal initial states."""

    graph_zero = build_ccp_model("graph_m0", model_seed, device="cpu")
    graph_two = build_ccp_model("graph_m2", model_seed, device="cpu")
    zero_state = graph_zero.state_dict()
    two_state = graph_two.state_dict()
    identical = zero_state.keys() == two_state.keys() and all(
        torch.equal(zero_state[name], two_state[name]) for name in zero_state
    )
    zero_hash = _state_dict_sha256(graph_zero)
    two_hash = _state_dict_sha256(graph_two)
    if not identical or zero_hash != two_hash:
        raise RuntimeError("Graph-0/Graph-2 initial state dictionaries differ")
    return {
        "model_seed": model_seed,
        "graph_m0_state_sha256": zero_hash,
        "graph_m2_state_sha256": two_hash,
        "bitwise_identical": True,
    }


def _graph_topology_sha256(graph: CCPGraphData) -> str:
    """Hash coefficient-invariant graph topology and normalized adjacency."""

    return _canonical_hash(
        {
            "node_kinds": list(graph.node_kinds),
            "edge_index_sha256": _tensor_sha256("edge_index", graph.edge_index),
            "edge_roles_sha256": _tensor_sha256("edge_roles", graph.edge_roles),
            "edge_signs_sha256": _tensor_sha256("edge_signs", graph.edge_signs),
            "field_node_indices": graph.field_node_indices.detach().cpu().tolist(),
            "pooled_node_mask_sha256": _tensor_sha256("pooled_node_mask", graph.pooled_node_mask),
            "normalized_adjacency_sha256": _tensor_sha256(
                "row_normalized_adjacency",
                ccp_row_normalized_adjacency(graph),
            ),
        }
    )


def _permuted_graph(graph: CCPGraphData) -> CCPGraphData:
    """Return one fixed, fully remapped node permutation for equivariance QA."""

    n_nodes = graph.node_features.shape[0]
    permutation = torch.arange(n_nodes - 1, -1, -1, dtype=torch.long)
    inverse = torch.empty_like(permutation)
    inverse[permutation] = torch.arange(n_nodes, dtype=torch.long)
    if graph.node_features.device.type != "cpu":
        permutation = permutation.to(graph.node_features.device)
        inverse = inverse.to(graph.node_features.device)
    node_features = graph.node_features[permutation]
    all_node_features = torch.cat(
        (node_features, graph.all_node_features[graph.global_node_index :]),
        dim=0,
    )
    remapped_edges = inverse[graph.edge_index]
    remapped_fields = inverse[graph.field_node_indices]
    remapped_mask = graph.pooled_node_mask[permutation]
    permutation_cpu = permutation.detach().cpu().tolist()
    return CCPGraphData(
        all_node_features=all_node_features,
        node_features=node_features,
        node_kinds=tuple(graph.node_kinds[index] for index in permutation_cpu),
        edge_index=remapped_edges,
        edge_roles=graph.edge_roles.clone(),
        edge_signs=graph.edge_signs.clone(),
        field_node_indices=remapped_fields,
        pooled_node_mask=remapped_mask,
        global_node_index=n_nodes,
    )


def ccp_structure_preflight(model_seed: int, *, tolerance: float = 1.0e-6) -> dict[str, object]:
    """Audit fixed topology and Graph-0/2 permutation equivariance before training."""

    _nonnegative_int(model_seed, "model_seed")
    _finite_float(tolerance, "tolerance", positive=True)
    graphs = tuple(
        ccp_operator_graph_data(instance.coefficients, device="cpu")
        for instance in ccp_reference_cells()
    )
    topology_hashes = tuple(_graph_topology_sha256(graph) for graph in graphs)
    if len(set(topology_hashes)) != 1:
        raise RuntimeError("CCP reference cells do not share one graph topology/adjacency")

    representative = graphs[0]
    permuted = _permuted_graph(representative)
    differences: dict[str, float] = {}
    for arm in ("graph_m0", "graph_m2"):
        model = build_ccp_model(cast(CCPArm, arm), model_seed, device="cpu")
        with torch.no_grad():
            original_codes = model.encode_descriptor(representative)
            permuted_codes = model.encode_descriptor(permuted)
        maximum = float(torch.max(torch.abs(original_codes - permuted_codes)).item())
        if not math.isfinite(maximum) or maximum > tolerance:
            raise RuntimeError(
                f"{arm} node-permutation equivariance probe failed: {maximum} > {tolerance}"
            )
        differences[arm] = maximum
    return {
        "all_12_topology_and_normalized_adjacency_identical": True,
        "cell_topology_sha256": list(topology_hashes),
        "shared_topology_sha256": topology_hashes[0],
        "permutation": "reverse_encoder_facing_nodes_keep_global_last",
        "permutation_equivariance_tolerance": tolerance,
        "permutation_equivariance_max_abs_difference": differences,
        "passed": True,
    }


def _default_reference_bank_callback(
    instances: tuple[CCPInstance, ...],
    settings: CCPReferenceSettings,
    cache_directory: Path,
) -> CCPReferenceBank:
    """Build/load one screened bank through immutable per-cell caches."""

    return build_ccp_reference_bank(
        instances,
        config=settings.solver,
        cache_directory=cache_directory,
        apply_validity_screen=settings.apply_validity_screen,
        require_primary_cells=True,
    )


def _reference_record(
    config: CCPExperimentConfig,
    bank: CCPReferenceBank,
    validation_manifest: Mapping[str, object] | None,
) -> dict[str, object]:
    """Serialize all logical reference identities without embedding field arrays."""

    return {
        "configuration": config.reference.as_dict(),
        "configuration_sha256": _canonical_hash(config.reference.as_dict()),
        "validation_manifest_sha256": (
            None if validation_manifest is None else validation_manifest["manifest_sha256"]
        ),
        "validation_records": (
            [] if validation_manifest is None else validation_manifest["records"]
        ),
        "validation_identity": (
            None if validation_manifest is None else validation_manifest["validation_identity"]
        ),
        "validation_reference_code_sha256": (
            None
            if validation_manifest is None
            else _mapping(validation_manifest["reference_code"], "reference_code")["sha256"]
        ),
        "validation_numeric_environment_sha256": (
            None
            if validation_manifest is None
            else _mapping(validation_manifest["numeric_environment"], "numeric_environment")[
                "sha256"
            ]
        ),
        "validation_bank": (None if validation_manifest is None else validation_manifest["bank"]),
        "cell_indices": bank.cell_indices.tolist(),
        "omitted_cell_indices": list(bank.omitted_cell_indices),
        "solution_sha256": list(bank.solution_sha256),
        "bank_sha256": bank.bank_sha256,
        "grid": {
            "n_tau": int(bank.tau.size),
            "n_xi": int(bank.xi.size),
            "tau_endpoint_excluded": True,
            "xi_includes_both_walls": True,
            "field_order": ["N", "Phi"],
        },
        "usage_contract": "scheduled_evaluation_only",
    }


def _parameter_report(model: CCPConditionedModel) -> dict[str, object]:
    """Return the immutable registered-count report as plain JSON values."""

    return cast(dict[str, object], asdict(model.parameter_report))


def _require_finite_gradients(parameters: Sequence[nn.Parameter], phase: str) -> None:
    """Reject missing/non-finite optimization state before mutating parameters."""

    gradients = [parameter.grad for parameter in parameters if parameter.requires_grad]
    if not gradients or all(gradient is None for gradient in gradients):
        raise RuntimeError(f"{phase} produced no trainable gradients")
    for index, gradient in enumerate(gradients):
        if gradient is not None and not torch.isfinite(gradient).all().item():
            raise FloatingPointError(f"{phase} gradient {index} contains NaN or Inf")


def _validate_optimizer_parameters(
    parameters: Sequence[nn.Parameter],
    phase: str,
) -> None:
    """Validate float32, finite, co-located trainables before optimizer creation."""

    values = tuple(parameters)
    if not values or any(not isinstance(parameter, nn.Parameter) for parameter in values):
        raise TypeError(f"{phase} optimizer inputs must be non-empty nn.Parameter values")
    if any(parameter.dtype != torch.float32 for parameter in values):
        raise TypeError(f"{phase} optimizer parameters must remain torch.float32")
    devices = {parameter.device for parameter in values}
    if devices != {torch.device("cpu")}:
        raise ValueError(f"{phase} optimizer parameters must all be on CPU")
    for index, parameter in enumerate(values):
        if not torch.isfinite(parameter).all().item():
            raise FloatingPointError(f"{phase} optimizer parameter {index} contains NaN or Inf")


def _aggregate_batch_hashes(schema: str, hashes: Sequence[str]) -> str:
    """Hash the exact ordered list of per-batch tape digests."""

    if not hashes:
        raise ValueError("at least one batch hash is required")
    return _canonical_hash({"schema": schema, "batch_sha256": list(hashes)})


def _meta_train(
    model: CCPConditionedModel,
    config: CCPExperimentConfig,
    training_seed: int,
) -> dict[str, object]:
    """Physics-only amortized training with arm-independent CPU RNG tapes."""

    if model.arm == "scratch":
        return {
            "status": "not_applicable",
            "steps_completed": 0,
            "history": [],
            "streams": None,
        }
    task_generator = make_ccp_cpu_generator(training_seed, "task")
    collocation_generator = make_ccp_cpu_generator(training_seed, "meta_collocation")
    if model.backbone.execution_device() != torch.device("cpu"):
        raise ValueError("CCP meta-training backbone must execute on CPU")
    parameters = list(model.parameters())
    _validate_optimizer_parameters(parameters, "CCP meta-training")
    optimizer = torch.optim.Adam(parameters, lr=config.meta_training.learning_rate)
    tasks: list[CCPInstance] = []
    collocation_hashes: list[str] = []
    history: list[dict[str, object]] = []
    for step_index in range(config.meta_training.steps):
        instance = sample_ccp_instance(step_index, generator=task_generator)
        coordinates = sample_ccp_collocation(
            config.meta_training.n_interior,
            generator=collocation_generator,
            dtype=torch.float32,
            device="cpu",
        )
        tasks.append(instance)
        collocation_hashes.append(ccp_collocation_tape_sha256(coordinates))
        descriptor = make_ccp_descriptor(model.arm, instance.coefficients, device="cpu")
        if descriptor is None:
            raise RuntimeError("amortized CCP arm unexpectedly produced no descriptor")
        codes = model.encode_descriptor(descriptor)
        optimizer.zero_grad(set_to_none=True)
        losses = ccp_physics_loss(
            model.backbone,
            codes,
            instance.coefficients,
            coordinates,
            phase="meta",
        )
        losses.total.backward()
        _require_finite_gradients(parameters, "CCP meta-training")
        optimizer.step()
        completed_step = step_index + 1
        if completed_step % config.meta_training.report_every == 0:
            history.append(
                {
                    "step": completed_step,
                    "total_loss": float(losses.total.detach().item()),
                    "residual_loss": float(losses.residual.detach().item()),
                    "continuity_loss": float(losses.continuity.detach().item()),
                    "poisson_loss": float(losses.poisson.detach().item()),
                    "orthogonality_loss": float(losses.orthogonality.detach().item()),
                }
            )
    if not history or history[-1]["step"] != config.meta_training.steps:
        raise RuntimeError("meta-training history omitted the configured final report")
    tapes = ccp_random_tape_seeds(training_seed)
    return {
        "status": "complete",
        "steps_completed": config.meta_training.steps,
        "history": history,
        "streams": {
            "task_seed": tapes.task,
            "task_count": len(tasks),
            "task_tape_sha256": ccp_task_tape_sha256(tasks),
            "collocation_seed": tapes.meta_collocation,
            "collocation_batch_count": len(collocation_hashes),
            "collocation_tape_sha256": _aggregate_batch_hashes(
                "ccp-meta-collocation-batches-v1", collocation_hashes
            ),
        },
    }


def _reference_coordinates(bank: CCPReferenceBank) -> Tensor:
    """Materialize flattened raw coordinates in bank ``[tau,xi]`` order."""

    tau, xi = np.meshgrid(bank.tau, bank.xi, indexing="ij")
    coordinates = np.stack((xi, tau), axis=-1).reshape(-1, 2)
    return torch.as_tensor(coordinates, dtype=torch.float32, device="cpu")


def _evaluate_model(
    backbone: CCPCleanroomBackbone,
    codes: Tensor,
    bank: CCPReferenceBank,
    cell_index: int,
    *,
    batch_size: int,
) -> dict[str, object]:
    """Evaluate one field pair on the immutable bank grid in bounded batches."""

    coordinates = _reference_coordinates(bank)
    predictions: list[Tensor] = []
    with torch.no_grad():
        for start in range(0, coordinates.shape[0], batch_size):
            stop = min(start + batch_size, coordinates.shape[0])
            predictions.append(backbone(coordinates[start:stop], codes).detach().cpu())
    prediction = (
        torch.cat(predictions, dim=0)
        .numpy()
        .reshape(
            bank.tau.size,
            bank.xi.size,
            2,
        )
    )
    reference = bank.solution_for_cell(cell_index)
    metric = fieldwise_relative_l2(prediction, reference, field_axis=-1)
    return {
        "relative_l2_per_field": list(metric.per_field),
        "mean_relative_l2": metric.mean,
    }


def _cell_record(instance: CCPInstance) -> dict[str, object]:
    """Serialize physical controls and nondimensional coefficients for one cell."""

    return {
        "cell_index": instance.cell_index,
        "task_id": instance.task_id,
        "voltage_v": instance.voltage_v,
        "source_rate_m3_s": instance.source_rate_m3_s,
        "coefficients": cast(dict[str, object], asdict(instance.coefficients)),
    }


def _reference_hash_for_cell(bank: CCPReferenceBank, cell_index: int) -> str:
    matches = np.flatnonzero(bank.cell_indices == cell_index)
    if matches.size != 1:
        raise KeyError(f"reference cell {cell_index} is absent or duplicated")
    return bank.solution_sha256[int(matches[0])]


def _initial_deployment_state(
    arm: CCPArm,
    model: CCPConditionedModel,
    instance: CCPInstance,
    training_seed: int,
) -> tuple[CCPCleanroomBackbone, nn.Parameter, int | None, str]:
    """Build an independent full-finetune state for one nested deployment cell."""

    if instance.cell_index is None:
        raise ValueError("deployment instance must have a reference cell index")
    if arm == "scratch":
        initialization_seed = ccp_derived_seed(
            training_seed,
            "deploy_initialization",
            cell_index=instance.cell_index,
        )
        scratch = build_ccp_model("scratch", initialization_seed, device="cpu")
        return (
            scratch.backbone,
            ccp_scratch_codes(scratch.backbone),
            initialization_seed,
            "fresh_scratch_model_and_unit_codes",
        )
    backbone = copy.deepcopy(model.backbone)
    descriptor = make_ccp_descriptor(arm, instance.coefficients, device="cpu")
    if descriptor is None:
        raise RuntimeError("amortized deployment unexpectedly lacks a descriptor")
    with torch.no_grad():
        encoded = model.encode_descriptor(descriptor)
    return (
        backbone,
        ccp_deployment_codes(encoded, backbone),
        None,
        "meta_checkpoint_and_encoder",
    )


def _zero_shot(
    arm: CCPArm,
    model: CCPConditionedModel,
    config: CCPExperimentConfig,
    training_seed: int,
    bank: CCPReferenceBank,
) -> list[dict[str, object]]:
    """Evaluate all twelve nested bank cells before any deployment update."""

    cells = ccp_reference_cells()
    rows: list[dict[str, object]] = []
    for cell_index in config.zero_shot_cell_indices:
        instance = cells[cell_index]
        backbone, codes, initialization_seed, initialization_source = _initial_deployment_state(
            arm,
            model,
            instance,
            training_seed,
        )
        metric = _evaluate_model(
            backbone,
            codes,
            bank,
            cell_index,
            batch_size=config.evaluation_batch_size,
        )
        rows.append(
            {
                **_cell_record(instance),
                "deployment_initialization_seed": initialization_seed,
                "initialization_source": initialization_source,
                "reference_solution_sha256": _reference_hash_for_cell(bank, cell_index),
                "metrics": metric,
            }
        )
    return rows


def _deploy_one(
    arm: CCPArm,
    model: CCPConditionedModel,
    config: CCPExperimentConfig,
    training_seed: int,
    bank: CCPReferenceBank,
    instance: CCPInstance,
) -> dict[str, object]:
    """Run every declared full-finetune step and retain scheduled eval metrics."""

    if instance.cell_index is None:
        raise ValueError("primary deployment requires a reference cell")
    backbone, codes, initialization_seed, initialization_source = _initial_deployment_state(
        arm,
        model,
        instance,
        training_seed,
    )
    parameters = [*backbone.parameters(), codes]
    if backbone.execution_device() != torch.device("cpu"):
        raise ValueError("CCP deployment backbone must execute on CPU")
    _validate_optimizer_parameters(parameters, "CCP deployment")
    optimizer = torch.optim.Adam(parameters, lr=config.deployment.learning_rate)
    generator = make_ccp_cpu_generator(
        training_seed,
        "deploy_collocation",
        cell_index=instance.cell_index,
    )
    collocation_hashes: list[str] = []
    loss_history: list[dict[str, object]] = []
    evaluations: list[dict[str, object]] = [
        {
            "step": 0,
            **_evaluate_model(
                backbone,
                codes,
                bank,
                instance.cell_index,
                batch_size=config.evaluation_batch_size,
            ),
        }
    ]
    for step_index in range(config.deployment.steps):
        coordinates = sample_ccp_collocation(
            config.deployment.n_interior,
            generator=generator,
            dtype=torch.float32,
            device="cpu",
        )
        collocation_hashes.append(ccp_collocation_tape_sha256(coordinates))
        optimizer.zero_grad(set_to_none=True)
        losses = ccp_physics_loss(
            backbone,
            codes,
            instance.coefficients,
            coordinates,
            phase="deploy",
        )
        losses.total.backward()
        _require_finite_gradients(parameters, "CCP deployment")
        optimizer.step()
        completed_step = step_index + 1
        if completed_step % config.deployment.report_every == 0:
            loss_history.append(
                {
                    "step": completed_step,
                    "total_loss": float(losses.total.detach().item()),
                    "continuity_loss": float(losses.continuity.detach().item()),
                    "poisson_loss": float(losses.poisson.detach().item()),
                }
            )
            evaluations.append(
                {
                    "step": completed_step,
                    **_evaluate_model(
                        backbone,
                        codes,
                        bank,
                        instance.cell_index,
                        batch_size=config.evaluation_batch_size,
                    ),
                }
            )
    if evaluations[-1]["step"] != config.deployment.steps:
        raise RuntimeError("deployment evaluation omitted the configured final step")
    best_index = min(
        range(len(evaluations)),
        key=lambda index: cast(float, evaluations[index]["mean_relative_l2"]),
    )
    best = evaluations[best_index]
    return {
        **_cell_record(instance),
        "deployment_initialization_seed": initialization_seed,
        "initialization_source": initialization_source,
        "collocation_seed": ccp_derived_seed(
            training_seed,
            "deploy_collocation",
            cell_index=instance.cell_index,
        ),
        "collocation_batch_count": len(collocation_hashes),
        "collocation_tape_sha256": _aggregate_batch_hashes(
            "ccp-deployment-collocation-batches-v1", collocation_hashes
        ),
        "reference_solution_sha256": _reference_hash_for_cell(bank, instance.cell_index),
        "posthoc_metric_selection": "lowest_scheduled_reference_mean_relative_l2",
        "reference_used_for_training_or_stopping": False,
        "loss_history": loss_history,
        "metric_trajectory": evaluations,
        "best_deployment_relative_l2": float(best["mean_relative_l2"]),
        "best_deployment_step": int(best["step"]),
        "best_deployment_per_field_relative_l2": best["relative_l2_per_field"],
    }


def _load_ccp_run_record(
    path: Path,
    *,
    config: CCPExperimentConfig,
    config_sha256: str,
    run_identity: str,
    arm: CCPArm,
    training_seed: int,
    code_sha256: str,
) -> dict[str, Any]:
    """Load a retry ledger only after exact config/code/unit validation."""

    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ValueError("Unsupported or malformed CCP run record")
    expected = {
        "kind": _RESULT_KIND,
        "protocol_id": config.protocol_id,
        "config": config.as_dict(),
        "config_sha256": config_sha256,
        "run_identity": run_identity,
        "arm": arm,
        "training_seed": training_seed,
    }
    for name, expected_value in expected.items():
        if value.get(name) != expected_value:
            raise ValueError(f"CCP retry {name} does not match the requested run")
    code = value.get("code")
    if not isinstance(code, Mapping) or code.get("sha256") != code_sha256:
        raise ValueError("CCP retry code hash does not match the existing run")
    attempts = value.get("attempts")
    if not isinstance(attempts, list) or not attempts:
        raise ValueError("CCP run record has no auditable attempts")
    if value.get("status") not in {"running", "paused", "complete", "failed"}:
        raise ValueError("CCP run record has an invalid status")
    if value.get("status") == "complete":
        recorded_hash = value.get("result_sha256")
        if not isinstance(recorded_hash, str):
            raise ValueError("Completed CCP result is missing result_sha256")
        unhashed = dict(value)
        unhashed.pop("result_sha256")
        if _canonical_hash(unhashed) != recorded_hash:
            raise ValueError("Completed CCP result hash does not match its payload")
    return cast(dict[str, Any], value)


def _begin_attempt(record: dict[str, Any], *, resumed: bool) -> None:
    """Append one same-seed full-retry attempt without erasing history."""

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
    attempt: dict[str, Any] = {
        "attempt": len(attempts) + 1,
        "status": "running",
        "stage": "initializing",
        "started_at_utc": now,
        "updated_at_utc": now,
        "strategy": ("deterministic_same_seed_full_retry" if resumed else "fresh_same_seed_run"),
    }
    if attempts:
        attempt["retry_of_attempt"] = attempts[-1]["attempt"]
    attempts.append(attempt)
    record["status"] = "running"
    record["updated_at_utc"] = now
    record.pop("failure", None)


def _persist_run_stage(record: dict[str, Any], path: Path, stage: str) -> None:
    """Expose the current unit stage through one atomic ledger update."""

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
    """Retain a numerical failure or interruption without silent continuation."""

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
    record.update({"status": status, "updated_at_utc": now, "failure": failure})
    _atomic_json_replace(path, record)


def run_one_ccp_arm_seed(
    config: CCPExperimentConfig,
    arm: CCPArm,
    training_seed: int,
    output_path: Path,
    *,
    resume: bool = False,
    reference_bank_callback: ReferenceBankCallback = _default_reference_bank_callback,
) -> dict[str, object]:
    """Execute one arm/seed ledger, or explicitly retry it from step zero.

    Reference arrays are prepared before training but remain inaccessible to
    meta/deployment objectives.  They are consulted only at the predeclared
    reporting steps to score the fixed trajectory post hoc; all configured
    optimization steps run regardless of those scores.
    """

    if not isinstance(config, CCPExperimentConfig):
        raise TypeError("config must be CCPExperimentConfig")
    if arm not in config.arms or training_seed not in config.training_seeds:
        raise ValueError("arm/training_seed is outside the configured run plan")
    if not isinstance(output_path, Path):
        raise TypeError("output_path must be pathlib.Path")
    if not isinstance(resume, bool):
        raise TypeError("resume must be bool")
    if not callable(reference_bank_callback):
        raise TypeError("reference_bank_callback must be callable")
    output_path = output_path.resolve()
    if output_path.exists() and not resume:
        raise FileExistsError(f"Refusing to overwrite existing result: {output_path}")

    config_dict = config.as_dict()
    config_sha256 = _canonical_hash(config_dict)
    run_identity = _ccp_run_identity(config_sha256, arm, training_seed)
    code = _code_record()
    code_sha256 = cast(str, code["sha256"])
    if output_path.exists():
        record = _load_ccp_run_record(
            output_path,
            config=config,
            config_sha256=config_sha256,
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
        record: dict[str, Any] = {
            "schema_version": 1,
            "kind": _RESULT_KIND,
            "status": "running",
            "created_at_utc": created,
            "updated_at_utc": created,
            "protocol_id": config.protocol_id,
            "protocol_spec_sha256": CCP_PROSPECTIVE_SPEC.canonical_sha256,
            "prospective_cleanroom": True,
            "submitted_exact_reproduction": False,
            "coordinate_feature_contract": _COORDINATE_FEATURE_CONTRACT,
            "config": config_dict,
            "config_sha256": config_sha256,
            "run_identity": run_identity,
            "arm": arm,
            "training_seed": training_seed,
            "retry_contract": _RETRY_CONTRACT,
            "attempts": [],
            "code": code,
            "environment": _environment_record(config),
        }
        _begin_attempt(record, resumed=False)
        _atomic_json_create(output_path, record)

    cache_directory = output_path.parent / ".ccp_reference_cache"
    try:
        with _torch_runtime(config):
            _persist_run_stage(record, output_path, "reference_validation")
            validation_manifest: Mapping[str, object] | None
            if config.reference.validation_required:
                validation_manifest = load_ccp_reference_validation_manifest(
                    config,
                    cache_directory,
                )
            else:
                validation_manifest = None

            _persist_run_stage(record, output_path, "reference_bank")
            bank = reference_bank_callback(
                ccp_reference_cells(),
                config.reference,
                cache_directory,
            )
            _validate_full_reference_bank(config, bank)
            if validation_manifest is not None:
                _validate_manifest_bank(validation_manifest, bank)

            tape_seeds = ccp_random_tape_seeds(training_seed)
            _persist_run_stage(record, output_path, "structure_preflight")
            structure_preflight = ccp_structure_preflight(tape_seeds.model)

            _persist_run_stage(record, output_path, "model_initialization")
            model = build_ccp_model(arm, tape_seeds.model, device="cpu")
            graph_pair_identical: bool | None = None
            graph_pair_certificate: Mapping[str, object] | None = None
            if arm in {"graph_m0", "graph_m2"}:
                graph_pair_certificate = _graph_pair_initialization_certificate(tape_seeds.model)
                graph_pair_identical = cast(bool, graph_pair_certificate["bitwise_identical"])
            parameter_report = _parameter_report(model)
            mismatch = float(parameter_report["relative_mismatch"])
            if arm != "scratch" and mismatch > config.model.max_parameter_relative_mismatch:
                raise RuntimeError("CCP descriptor parameter mismatch exceeds config ceiling")

            _persist_run_stage(record, output_path, "meta_training")
            meta_training = _meta_train(model, config, training_seed)

            _persist_run_stage(record, output_path, "zero_shot_evaluation")
            zero_shot = _zero_shot(
                arm,
                model,
                config,
                training_seed,
                bank,
            )

            deployments: list[dict[str, object]] = []
            cells = ccp_reference_cells()
            for cell_index in config.primary_cell_indices:
                _persist_run_stage(record, output_path, f"deployment_cell_{cell_index}")
                deployments.append(
                    _deploy_one(
                        arm,
                        model,
                        config,
                        training_seed,
                        bank,
                        cells[cell_index],
                    )
                )

            _persist_run_stage(record, output_path, "finalizing")
            reference = _reference_record(config, bank, validation_manifest)
            record.update(
                {
                    "model_seed": tape_seeds.model,
                    "parameter_report": parameter_report,
                    "graph_pair_initialization_identical": graph_pair_identical,
                    "graph_pair_initialization_certificate": graph_pair_certificate,
                    "structure_preflight": structure_preflight,
                    "reference": reference,
                    "reference_bank_sha256": bank.bank_sha256,
                    "meta_training": meta_training,
                    "zero_shot": zero_shot,
                    "deployments": deployments,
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


def _require_complete_record(record: Mapping[str, object]) -> tuple[CCPArm, int]:
    """Validate one complete self-hashed unit before any reduction."""

    if record.get("status") != "complete" or record.get("kind") != _RESULT_KIND:
        raise ValueError("Only complete CCP arm/seed records may be summarized")
    arm = record.get("arm")
    seed = record.get("training_seed")
    if arm not in CCP_ARMS or isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("CCP record arm/training_seed is malformed")
    recorded_hash = record.get("result_sha256")
    if not isinstance(recorded_hash, str):
        raise ValueError("CCP record is missing result_sha256")
    unhashed = dict(record)
    unhashed.pop("result_sha256")
    if _canonical_hash(unhashed) != recorded_hash:
        raise ValueError("CCP result_sha256 does not match the raw payload")
    preflight = _mapping(record.get("structure_preflight"), "structure_preflight")
    if (
        preflight.get("passed") is not True
        or preflight.get("all_12_topology_and_normalized_adjacency_identical") is not True
    ):
        raise ValueError("CCP record did not pass fixed-topology preflight")
    if (
        arm in {"graph_m0", "graph_m2"}
        and record.get("graph_pair_initialization_identical") is not True
    ):
        raise ValueError("Graph record lacks bitwise paired initialization evidence")
    if arm in {"graph_m0", "graph_m2"}:
        certificate = _mapping(
            record.get("graph_pair_initialization_certificate"),
            "graph_pair_initialization_certificate",
        )
        if (
            certificate.get("bitwise_identical") is not True
            or certificate.get("model_seed") != ccp_random_tape_seeds(seed).model
            or certificate.get("graph_m0_state_sha256") != certificate.get("graph_m2_state_sha256")
        ):
            raise ValueError("Graph record lacks a matching state-dictionary certificate")
    elif record.get("graph_pair_initialization_certificate") is not None:
        raise ValueError("Non-graph CCP record contains a graph-pair certificate")
    return cast(CCPArm, arm), seed


def _validated_metric(value: object, name: str) -> tuple[tuple[float, float], float]:
    """Validate a serialized two-field metric and its equal-weight mean."""

    metric = _mapping(value, name)
    _exact_keys(metric, {"relative_l2_per_field", "mean_relative_l2"}, name)
    fields_raw = _sequence(metric["relative_l2_per_field"], f"{name}.per_field")
    if len(fields_raw) != 2:
        raise ValueError(f"{name}.relative_l2_per_field must contain N and Phi")
    field_values = cast(
        tuple[float, float],
        tuple(
            _finite_float(item, f"{name}.relative_l2_per_field[{index}]")
            for index, item in enumerate(fields_raw)
        ),
    )
    mean_value = _finite_float(metric["mean_relative_l2"], f"{name}.mean_relative_l2")
    if any(item < 0.0 for item in field_values) or mean_value < 0.0:
        raise ValueError(f"{name} relative-L2 values must be non-negative")
    if not _float_close(mean_value, 0.5 * (field_values[0] + field_values[1])):
        raise ValueError(f"{name}.mean_relative_l2 is not the two-field mean")
    return field_values, mean_value


def _validate_record_semantics(
    record: Mapping[str, object],
    config: CCPExperimentConfig,
    arm: CCPArm,
    seed: int,
) -> str:
    """Reject a self-consistent but scientifically incomplete/tampered ledger."""

    config_sha256 = cast(str, record["config_sha256"])
    if record.get("run_identity") != _ccp_run_identity(config_sha256, arm, seed):
        raise ValueError("CCP run_identity does not match config/arm/seed")
    attempts = _sequence(record.get("attempts"), "attempts")
    if not attempts:
        raise ValueError("CCP complete record must retain at least one attempt")
    for index, attempt_value in enumerate(attempts, start=1):
        attempt = _mapping(attempt_value, "attempt")
        if attempt.get("attempt") != index:
            raise ValueError("CCP attempt numbering is not contiguous")
        if attempt.get("strategy") not in {
            "fresh_same_seed_run",
            "deterministic_same_seed_full_retry",
        }:
            raise ValueError("CCP attempt has an unknown retry strategy")
        if index < len(attempts) and attempt.get("status") not in {"failed", "paused"}:
            raise ValueError("Prior CCP attempts must be retained as failed or paused")
    last_attempt = _mapping(attempts[-1], "last attempt")
    if last_attempt.get("status") != "complete" or last_attempt.get("stage") != "complete":
        raise ValueError("CCP complete record does not end with a complete attempt")

    code = _mapping(record.get("code"), "code")
    files = _mapping(code.get("files"), "code.files")
    if not files or code.get("sha256") != _canonical_hash(dict(files)):
        raise ValueError("CCP code digest does not bind its listed files")
    environment = _mapping(record.get("environment"), "environment")
    environment_without_hash = dict(environment)
    environment_sha256 = environment_without_hash.pop("sha256", None)
    if environment_sha256 != _canonical_hash(environment_without_hash):
        raise ValueError("CCP environment digest does not bind its payload")

    tape_seeds = ccp_random_tape_seeds(seed)
    if record.get("model_seed") != tape_seeds.model:
        raise ValueError("CCP model_seed differs from the derived protocol seed")
    report = _mapping(record.get("parameter_report"), "parameter_report")
    expected_report_keys = {
        "arm",
        "backbone_parameters",
        "encoder_parameters",
        "total_parameters",
        "target_graph_parameters",
        "relative_mismatch",
    }
    _exact_keys(report, expected_report_keys, "parameter_report")
    if report.get("arm") != arm:
        raise ValueError("CCP parameter report arm disagrees with the unit")
    for name in (
        "backbone_parameters",
        "total_parameters",
        "target_graph_parameters",
    ):
        _positive_int(report[name], f"parameter_report.{name}")
    _nonnegative_int(report["encoder_parameters"], "parameter_report.encoder_parameters")
    mismatch = _finite_float(report["relative_mismatch"], "relative_mismatch")
    if arm != "scratch" and mismatch > config.model.max_parameter_relative_mismatch:
        raise ValueError("CCP descriptor parameter mismatch exceeds the configured ceiling")

    meta = _mapping(record.get("meta_training"), "meta_training")
    _exact_keys(meta, {"status", "steps_completed", "history", "streams"}, "meta_training")
    if arm == "scratch":
        if meta != {
            "status": "not_applicable",
            "steps_completed": 0,
            "history": [],
            "streams": None,
        }:
            raise ValueError("Scratch CCP record has an invalid meta-training block")
    else:
        if (
            meta.get("status") != "complete"
            or meta.get("steps_completed") != config.meta_training.steps
        ):
            raise ValueError("CCP amortized record has incomplete meta-training")
        history = _sequence(meta["history"], "meta_training.history")
        expected_steps = tuple(
            range(
                config.meta_training.report_every,
                config.meta_training.steps + 1,
                config.meta_training.report_every,
            )
        )
        observed_steps = tuple(
            _nonnegative_int(_mapping(row, "meta history row").get("step"), "meta step")
            for row in history
        )
        if observed_steps != expected_steps:
            raise ValueError("CCP meta-training report cadence is incomplete or altered")
        for row_value in history:
            row = _mapping(row_value, "meta history row")
            for name in (
                "total_loss",
                "residual_loss",
                "continuity_loss",
                "poisson_loss",
                "orthogonality_loss",
            ):
                loss_value = _finite_float(row.get(name), f"meta history.{name}")
                if loss_value < 0.0:
                    raise ValueError("CCP meta-training losses must be non-negative")
        streams = _mapping(meta["streams"], "meta_training.streams")
        if (
            streams.get("task_seed") != tape_seeds.task
            or streams.get("collocation_seed") != tape_seeds.meta_collocation
            or streams.get("task_count") != config.meta_training.steps
            or streams.get("collocation_batch_count") != config.meta_training.steps
        ):
            raise ValueError("CCP meta-training stream metadata differs from protocol")
        for name in ("task_tape_sha256", "collocation_tape_sha256"):
            if not isinstance(streams.get(name), str) or len(cast(str, streams[name])) != 64:
                raise ValueError(f"CCP meta-training {name} is malformed")

    reference = _mapping(record.get("reference"), "reference")
    if reference.get("configuration") != config.reference.as_dict():
        raise ValueError("CCP reference configuration differs from the run config")
    if reference.get("configuration_sha256") != _canonical_hash(config.reference.as_dict()):
        raise ValueError("CCP reference configuration hash is inconsistent")
    if reference.get("cell_indices") != list(config.zero_shot_cell_indices):
        raise ValueError("CCP reference record lacks ordered cells 0--11")
    if reference.get("omitted_cell_indices") != []:
        raise ValueError("CCP reference record contains omitted cells")
    solution_hashes = _sequence(reference.get("solution_sha256"), "solution_sha256")
    if len(solution_hashes) != 12 or any(
        not isinstance(value, str) or len(value) != 64 for value in solution_hashes
    ):
        raise ValueError("CCP reference solution hashes are incomplete")
    if reference.get("bank_sha256") != record.get("reference_bank_sha256"):
        raise ValueError("CCP top-level and nested reference bank hashes disagree")
    if reference.get("usage_contract") != "scheduled_evaluation_only":
        raise ValueError("CCP reference usage contract is missing or altered")
    if config.reference.validation_required:
        if not isinstance(reference.get("validation_manifest_sha256"), str):
            raise ValueError("CCP evidence record lacks its validation manifest hash")
        if reference.get("validation_identity") != _reference_validation_identity(config):
            raise ValueError("CCP evidence record has the wrong validation identity")
        for name in (
            "validation_reference_code_sha256",
            "validation_numeric_environment_sha256",
        ):
            if not isinstance(reference.get(name), str) or len(cast(str, reference[name])) != 64:
                raise ValueError(f"CCP evidence reference {name} is malformed")
        validation_bank = _mapping(reference.get("validation_bank"), "validation_bank")
        if (
            validation_bank.get("configuration_sha256") != config.reference.solver.canonical_sha256
            or validation_bank.get("cell_indices") != list(config.zero_shot_cell_indices)
            or validation_bank.get("omitted_cell_indices") != []
            or validation_bank.get("solution_sha256") != list(solution_hashes)
            or validation_bank.get("bank_sha256") != record.get("reference_bank_sha256")
        ):
            raise ValueError("CCP evidence validation manifest does not bind the runtime bank")
        validation_rows = _sequence(reference.get("validation_records"), "validation_records")
        if tuple(
            _mapping(row, "validation row").get("cell_index") for row in validation_rows
        ) != config.reference.validation_cell_indices or any(
            _mapping(row, "validation row").get("passed") is not True for row in validation_rows
        ):
            raise ValueError("CCP evidence reference validation records are incomplete")
    elif (
        any(
            reference.get(name) is not None
            for name in (
                "validation_manifest_sha256",
                "validation_identity",
                "validation_reference_code_sha256",
                "validation_numeric_environment_sha256",
                "validation_bank",
            )
        )
        or reference.get("validation_records") != []
    ):
        raise ValueError("CCP smoke record must not carry an evidence validation claim")

    zero_shot = _sequence(record.get("zero_shot"), "zero_shot")
    if len(zero_shot) != len(config.zero_shot_cell_indices):
        raise ValueError("CCP zero-shot record count is incomplete")
    for position, row_value in enumerate(zero_shot):
        row = _mapping(row_value, "zero_shot row")
        cell_index = config.zero_shot_cell_indices[position]
        if row.get("cell_index") != cell_index:
            raise ValueError("CCP zero-shot cell order differs from config")
        expected_cell = _cell_record(ccp_reference_cells()[cell_index])
        if any(row.get(name) != expected for name, expected in expected_cell.items()):
            raise ValueError("CCP zero-shot physical controls/coefficients are inconsistent")
        if row.get("reference_solution_sha256") != solution_hashes[cell_index]:
            raise ValueError("CCP zero-shot row references the wrong bank cell")
        _validated_metric(row.get("metrics"), "zero_shot.metrics")
        if arm == "scratch":
            expected_seed = ccp_derived_seed(
                seed, "deploy_initialization", cell_index=config.zero_shot_cell_indices[position]
            )
            if (
                row.get("deployment_initialization_seed") != expected_seed
                or row.get("initialization_source") != "fresh_scratch_model_and_unit_codes"
            ):
                raise ValueError("Scratch zero-shot initialization provenance is incorrect")
        elif (
            row.get("deployment_initialization_seed") is not None
            or row.get("initialization_source") != "meta_checkpoint_and_encoder"
        ):
            raise ValueError("Amortized zero-shot initialization provenance is incorrect")

    deployments = _sequence(record.get("deployments"), "deployments")
    if len(deployments) != len(config.primary_cell_indices):
        raise ValueError("CCP primary deployment count is incomplete")
    expected_eval_steps = tuple(
        range(0, config.deployment.steps + 1, config.deployment.report_every)
    )
    expected_loss_steps = expected_eval_steps[1:]
    for position, deployment_value in enumerate(deployments):
        deployment = _mapping(deployment_value, "deployment")
        cell_index = config.primary_cell_indices[position]
        if deployment.get("cell_index") != cell_index:
            raise ValueError("CCP deployment cell order differs from config")
        expected_cell = _cell_record(ccp_reference_cells()[cell_index])
        if any(deployment.get(name) != expected for name, expected in expected_cell.items()):
            raise ValueError("CCP deployment physical controls/coefficients are inconsistent")
        if deployment.get("reference_solution_sha256") != solution_hashes[cell_index]:
            raise ValueError("CCP deployment references the wrong bank cell")
        if (
            deployment.get("posthoc_metric_selection")
            != "lowest_scheduled_reference_mean_relative_l2"
            or deployment.get("reference_used_for_training_or_stopping") is not False
        ):
            raise ValueError("CCP deployment reference-use semantics are inconsistent")
        if (
            deployment.get("collocation_seed")
            != ccp_derived_seed(seed, "deploy_collocation", cell_index=cell_index)
            or deployment.get("collocation_batch_count") != config.deployment.steps
        ):
            raise ValueError("CCP deployment stream metadata differs from protocol")
        trajectory = _sequence(deployment.get("metric_trajectory"), "metric_trajectory")
        observed_eval_steps: list[int] = []
        trajectory_values: list[float] = []
        trajectory_fields: list[tuple[float, float]] = []
        for row_value in trajectory:
            row = _mapping(row_value, "metric trajectory row")
            step = _nonnegative_int(row.get("step"), "metric trajectory step")
            observed_eval_steps.append(step)
            field_values, mean_value = _validated_metric(
                {
                    "relative_l2_per_field": row.get("relative_l2_per_field"),
                    "mean_relative_l2": row.get("mean_relative_l2"),
                },
                "metric trajectory row",
            )
            trajectory_values.append(mean_value)
            trajectory_fields.append(field_values)
        if tuple(observed_eval_steps) != expected_eval_steps:
            raise ValueError("CCP deployment evaluation cadence is incomplete or altered")
        loss_history = _sequence(deployment.get("loss_history"), "loss_history")
        observed_loss_steps = tuple(
            _nonnegative_int(_mapping(row, "loss row").get("step"), "loss step")
            for row in loss_history
        )
        if observed_loss_steps != expected_loss_steps:
            raise ValueError("CCP deployment loss cadence is incomplete or altered")
        for row_value in loss_history:
            row = _mapping(row_value, "loss row")
            for name in ("total_loss", "continuity_loss", "poisson_loss"):
                loss_value = _finite_float(row.get(name), f"loss row.{name}")
                if loss_value < 0.0:
                    raise ValueError("CCP deployment losses must be non-negative")
        best_index = min(range(len(trajectory_values)), key=trajectory_values.__getitem__)
        if (
            not _float_close(
                _finite_float(
                    deployment.get("best_deployment_relative_l2"),
                    "best_deployment_relative_l2",
                ),
                trajectory_values[best_index],
            )
            or deployment.get("best_deployment_step") != observed_eval_steps[best_index]
            or deployment.get("best_deployment_per_field_relative_l2")
            != list(trajectory_fields[best_index])
        ):
            raise ValueError("CCP deployment best metric is not recomputed from its trajectory")
        if arm == "scratch":
            if (
                deployment.get("deployment_initialization_seed")
                != ccp_derived_seed(seed, "deploy_initialization", cell_index=cell_index)
                or deployment.get("initialization_source") != "fresh_scratch_model_and_unit_codes"
            ):
                raise ValueError("Scratch deployment initialization provenance is incorrect")
        elif (
            deployment.get("deployment_initialization_seed") is not None
            or deployment.get("initialization_source") != "meta_checkpoint_and_encoder"
        ):
            raise ValueError("Amortized deployment initialization provenance is incorrect")
    return cast(str, environment_sha256)


def _deployment_seed_values(
    record: Mapping[str, object], primary: tuple[int, ...]
) -> tuple[float, float]:
    """Return cell-averaged oracle-best and final errors for one training seed."""

    deployments = _sequence(record.get("deployments"), "deployments")
    if len(deployments) != len(primary):
        raise ValueError("CCP record has the wrong number of primary deployments")
    values: list[float] = []
    final_values: list[float] = []
    cells: list[int] = []
    for deployment_value in deployments:
        deployment = _mapping(deployment_value, "deployment")
        cell_index = deployment.get("cell_index")
        if isinstance(cell_index, bool) or not isinstance(cell_index, int):
            raise TypeError("deployment.cell_index must be int")
        cells.append(cell_index)
        best = _finite_float(
            deployment.get("best_deployment_relative_l2"),
            "best_deployment_relative_l2",
        )
        if best < 0.0:
            raise ValueError("best deployment relative-L2 must be non-negative")
        if deployment.get("reference_used_for_training_or_stopping") is not False:
            raise ValueError("CCP deployment violates the evaluation-only reference contract")
        values.append(best)
        trajectory = _sequence(deployment.get("metric_trajectory"), "metric_trajectory")
        final = _mapping(trajectory[-1], "final metric trajectory row")
        final_values.append(_finite_float(final.get("mean_relative_l2"), "final.mean_relative_l2"))
    if tuple(cells) != primary:
        raise ValueError("CCP primary cells are not in configured order")
    return (
        float(np.mean(np.asarray(values, dtype=np.float64))),
        float(np.mean(np.asarray(final_values, dtype=np.float64))),
    )


def _paired_win_count(candidate: Mapping[int, float], comparator: Mapping[int, float]) -> int:
    if set(candidate) != set(comparator):
        raise ValueError("Paired CCP comparisons require identical seed sets")
    return sum(candidate[seed] < comparator[seed] for seed in sorted(candidate))


def _relative_reduction(candidate: float, comparator: float) -> float:
    if comparator <= 0.0:
        raise ValueError("Relative reduction comparator mean must be positive")
    return (comparator - candidate) / comparator


def summarize_ccp_results(
    records: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Reduce cells within seed, then report mean and sample SD across seeds.

    Final errors use the last scheduled evaluation at the configured deployment
    budget. Oracle-best errors use each cell's lowest scheduled evaluation.
    Both average the primary cells within each independent training seed.
    """

    if not records:
        raise ValueError("At least one CCP result record is required")
    seen: set[tuple[CCPArm, int]] = set()
    grouped: dict[CCPArm, dict[int, float]] = {}
    grouped_final: dict[CCPArm, dict[int, float]] = {}
    configs: list[CCPExperimentConfig] = []
    cohort_identity: tuple[str, str, str, str] | None = None
    meta_tapes_by_seed: dict[int, tuple[str, str]] = {}
    deployment_tapes_by_seed_cell: dict[tuple[int, int], str] = {}
    code_sha256: str | None = None
    environment_sha256: str | None = None
    parameter_reports: dict[tuple[CCPArm, int], Mapping[str, object]] = {}
    graph_certificates: dict[tuple[CCPArm, int], Mapping[str, object]] = {}
    for record in records:
        arm, seed = _require_complete_record(record)
        if (arm, seed) in seen:
            raise ValueError(f"Duplicate CCP arm/seed record {(arm, seed)}")
        seen.add((arm, seed))
        config = CCPExperimentConfig.from_mapping(_mapping(record.get("config"), "config"))
        configs.append(config)
        current_environment_sha256 = _validate_record_semantics(
            record,
            config,
            arm,
            seed,
        )
        if environment_sha256 is None:
            environment_sha256 = current_environment_sha256
        elif current_environment_sha256 != environment_sha256:
            raise ValueError("CCP records mix numerical runtime environments")
        parameter_reports[(arm, seed)] = _mapping(
            record.get("parameter_report"), "parameter_report"
        )
        if arm in {"graph_m0", "graph_m2"}:
            graph_certificates[(arm, seed)] = _mapping(
                record.get("graph_pair_initialization_certificate"),
                "graph_pair_initialization_certificate",
            )
        config_sha256 = record.get("config_sha256")
        reference_sha256 = record.get("reference_bank_sha256")
        protocol_id = record.get("protocol_id")
        code = _mapping(record.get("code"), "code")
        current_code_sha256 = code.get("sha256")
        if any(
            not isinstance(value, str) or not value
            for value in (
                config_sha256,
                reference_sha256,
                protocol_id,
                current_code_sha256,
            )
        ):
            raise TypeError("CCP cohort hashes are malformed")
        if config_sha256 != _canonical_hash(config.as_dict()):
            raise ValueError("CCP config_sha256 does not match embedded config")
        identity = cast(
            tuple[str, str, str, str],
            (protocol_id, config_sha256, reference_sha256, current_code_sha256),
        )
        if cohort_identity is None:
            cohort_identity = identity
            code_sha256 = cast(str, current_code_sha256)
        elif identity != cohort_identity:
            raise ValueError("CCP records mix protocol, config, reference bank, or code")

        zero_shot = _sequence(record.get("zero_shot"), "zero_shot")
        zero_cells = tuple(
            _nonnegative_int(_mapping(row, "zero_shot row").get("cell_index"), "cell_index")
            for row in zero_shot
        )
        if zero_cells != config.zero_shot_cell_indices:
            raise ValueError("CCP zero-shot rows do not cover the configured ordered bank")
        seed_value, final_seed_value = _deployment_seed_values(record, config.primary_cell_indices)
        grouped.setdefault(arm, {})[seed] = seed_value
        grouped_final.setdefault(arm, {})[seed] = final_seed_value

        meta = _mapping(record.get("meta_training"), "meta_training")
        if arm != "scratch":
            streams = _mapping(meta.get("streams"), "meta_training.streams")
            meta_pair = (
                cast(str, streams.get("task_tape_sha256")),
                cast(str, streams.get("collocation_tape_sha256")),
            )
            if any(not isinstance(value, str) or not value for value in meta_pair):
                raise ValueError("CCP amortized record lacks meta tape hashes")
            previous = meta_tapes_by_seed.setdefault(seed, meta_pair)
            if previous != meta_pair:
                raise ValueError("Same-seed CCP amortized arms consumed different meta tapes")
        deployments = _sequence(record.get("deployments"), "deployments")
        for deployment_value in deployments:
            deployment = _mapping(deployment_value, "deployment")
            cell_index = _nonnegative_int(deployment.get("cell_index"), "cell_index")
            tape_hash = deployment.get("collocation_tape_sha256")
            if not isinstance(tape_hash, str) or not tape_hash:
                raise ValueError("CCP deployment lacks a collocation tape hash")
            previous = deployment_tapes_by_seed_cell.setdefault((seed, cell_index), tape_hash)
            if previous != tape_hash:
                raise ValueError("Same-seed/cell CCP arms consumed different deployment tapes")

    first_config = configs[0]
    if any(config.as_dict() != first_config.as_dict() for config in configs[1:]):
        raise ValueError("CCP embedded configs differ despite their cohort hash")
    expected = {(arm, seed) for arm in first_config.arms for seed in first_config.training_seeds}
    if seen != expected:
        raise ValueError(
            f"CCP cohort is not rectangular: missing={sorted(expected - seen)}, "
            f"extra={sorted(seen - expected)}"
        )
    if first_config.profile == "prospective_scaled" and (
        first_config.arms != CCP_ARMS or first_config.training_seeds != CCP_TRAINING_SEEDS
    ):
        raise ValueError("Prospective summary requires the complete 5-by-5 cohort")
    if {"graph_m0", "graph_m2"}.issubset(first_config.arms):
        for seed in first_config.training_seeds:
            graph_zero_report = dict(parameter_reports[("graph_m0", seed)])
            graph_two_report = dict(parameter_reports[("graph_m2", seed)])
            graph_zero_report["arm"] = "graph_pair"
            graph_two_report["arm"] = "graph_pair"
            if graph_zero_report != graph_two_report:
                raise ValueError("Graph-0/Graph-2 parameter reports are not exactly matched")
            if dict(graph_certificates[("graph_m0", seed)]) != dict(
                graph_certificates[("graph_m2", seed)]
            ):
                raise ValueError("Graph-0/Graph-2 state certificates differ across records")

    means: dict[CCPArm, float] = {}
    public_arms: dict[str, object] = {}
    for arm in first_config.arms:
        ordered_values = np.asarray(
            [grouped[arm][seed] for seed in first_config.training_seeds],
            dtype=np.float64,
        )
        mean_value = float(np.mean(ordered_values))
        sample_std = float(np.std(ordered_values, ddof=1)) if ordered_values.size > 1 else 0.0
        final_values = np.asarray(
            [grouped_final[arm][seed] for seed in first_config.training_seeds],
            dtype=np.float64,
        )
        means[arm] = mean_value
        public_arms[arm] = {
            "n_independent_training_seeds": int(ordered_values.size),
            "n_nested_primary_cells_per_seed": len(first_config.primary_cell_indices),
            "mean_final_deployment_relative_l2": float(np.mean(final_values)),
            "sample_std_final_deployment_relative_l2": (
                float(np.std(final_values, ddof=1)) if final_values.size > 1 else 0.0
            ),
            "mean_best_deployment_relative_l2": mean_value,
            "sample_std_best_deployment_relative_l2": sample_std,
        }

    reductions: dict[str, float] = {}
    for candidate, comparator in (
        ("vector", "scratch"),
        ("set", "scratch"),
        ("graph_m2", "scratch"),
        ("vector", "set"),
        ("vector", "graph_m2"),
        ("graph_m2", "graph_m0"),
    ):
        if candidate in means and comparator in means:
            reductions[f"{candidate}_vs_{comparator}"] = _relative_reduction(
                means[cast(CCPArm, candidate)],
                means[cast(CCPArm, comparator)],
            )

    full_prospective_cohort = (
        first_config.profile == "prospective_scaled"
        and first_config.arms == CCP_ARMS
        and first_config.training_seeds == CCP_TRAINING_SEEDS
    )
    gates: dict[str, object] = {"evaluable": full_prospective_cohort}
    paired_values: dict[str, object] = {}
    if full_prospective_cohort:
        vector = grouped["vector"]
        set_values = grouped["set"]
        graph_zero = grouped["graph_m0"]
        graph_two = grouped["graph_m2"]
        vector_set_wins = _paired_win_count(vector, set_values)
        vector_graph_wins = _paired_win_count(vector, graph_two)
        graph_pair_wins = _paired_win_count(graph_two, graph_zero)
        vector_lowest = means["vector"] == min(means.values())
        fixed_not_supported = means["set"] < means["vector"] or means["graph_m2"] < means["vector"]
        gates.update(
            {
                "vector_strongest": (
                    vector_lowest and vector_set_wins >= 4 and vector_graph_wins >= 4
                ),
                "vector_lowest_mean_only": (
                    vector_lowest and (vector_set_wins < 4 or vector_graph_wins < 4)
                ),
                "message_passing_useful": (
                    means["graph_m2"] < means["graph_m0"] and graph_pair_wins >= 4
                ),
                "message_passing_mixed": not (
                    means["graph_m2"] < means["graph_m0"] and graph_pair_wins >= 4
                ),
                "fixed_structure_claim_not_supported": fixed_not_supported,
            }
        )
        paired_values = {
            "vector_vs_set_wins": vector_set_wins,
            "vector_vs_graph_m2_wins": vector_graph_wins,
            "graph_m2_vs_graph_m0_wins": graph_pair_wins,
            "required_wins_out_of_five": 4,
            "seed_values": {
                arm: [grouped[arm][seed] for seed in first_config.training_seeds]
                for arm in first_config.arms
            },
        }
    else:
        gates["reason"] = "not prospective full cohort"

    summary: dict[str, object] = {
        "schema_version": 1,
        "kind": "ccp_fixed_structure_hierarchical_summary",
        "protocol_id": first_config.protocol_id,
        "profile": first_config.profile,
        "config_sha256": cast(str, cohort_identity[1]),
        "code_sha256": code_sha256,
        "reference_bank_sha256": cast(str, cohort_identity[2]),
        "environment_sha256": environment_sha256,
        "paper_admissible": full_prospective_cohort,
        "smoke_not_paper": first_config.profile == "smoke_not_paper",
        "aggregation": "mean_two_primary_cells_within_seed_then_mean_and_sample_sd_across_seeds",
        "public": {
            "arms": public_arms,
            "final_deployment_step": first_config.deployment.steps,
            "relative_reductions_metric": "oracle_best",
            "relative_reductions_from_arm_means": reductions,
        },
        "admission_audit": {"gates": gates, "paired": paired_values},
    }
    summary["summary_sha256"] = _canonical_hash(summary)
    return summary
