"""Training and adaptation runner for scalar CDR.

The runner uses one global PyTorch device stream, one separate NumPy task
stream, and a grouped optimizer step over five or seven structures. The
five-to-two protocol meta-trains on A, D, R, AD, and DR. The all-seven protocol
also includes AR and ADR. The high-reaction protocols share a coefficient
curriculum and a registry of 12 deployment tasks; the primary comparison uses
the eight AR/ADR tasks documented in ``README.md``.

Each invocation executes one ``(descriptor arm, training seed)`` unit. An
interrupted unit must restart from step zero. Completed result files are
installed atomically and are never overwritten.

All coordinates and CDR coefficients are nondimensional. Training tensors use
float32. Reference fields and metric reductions use float64."""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import sys
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from math import isfinite
from pathlib import Path
from typing import Literal, cast

import numpy as np
import torch
from torch import Tensor, nn

from .cdr_protocols import (
    CDR_AXIS_GRIDS,
    IN_SCOPE_HELD_STRUCTURES,
    IN_SCOPE_TRAIN_STRUCTURES,
    CDRCurriculumConfig,
    CDRInstance,
    high_reaction_control_tasks,
    high_reaction_deployment_tasks,
    in_scope_deployment_tasks,
    sample_high_reaction_five_to_two_group,
    sample_submitted_high_reaction_group,
    sample_submitted_in_scope_group,
)
from .descriptors import ScalarStatistics
from .families import build_cdr_spec, cdr_initial_condition
from .legacy_cdr_backbone import (
    LEGACY_CDR_BACKBONE_PARAMETERS,
    LegacyCDRBackbone,
    LegacyDeploymentMode,
    configure_legacy_cdr_deployment,
    legacy_cdr_deployment_codes,
)
from .legacy_cdr_descriptors import (
    legacy_cdr_coefficient_vector,
    legacy_cdr_high_reaction_statistics,
    legacy_cdr_in_scope_statistics,
    legacy_cdr_operator_graph_data,
    legacy_cdr_term_set_data,
)
from .legacy_cdr_encoders import (
    LegacyCDRArm,
    build_submitted_exact_legacy_cdr_encoder,
    legacy_cdr_encoder_ledger,
    validate_legacy_cdr_encoder_parameter_inventory,
)
from .legacy_cdr_loss import legacy_cdr_deploy_objective, legacy_cdr_meta_objective
from .physics import PhysicsBatch, evaluate_residuals
from .reference import CDRReferenceConfig, CDRReferenceSolution, solve_cdr_reference
from .sampling import sample_xt_physics_batch_global

LegacyCDRProtocol = Literal[
    "in_scope",
    "scheduled",
    "full_jitter",
    "grid_only",
    "in_scope_5_to_2",
    "high_reaction_matched_all_7",
    "high_reaction_5_to_2",
]
LegacyCDRProfile = Literal[
    "submitted_fresh_seed",
    "reviewer_ten_seed_extension",
    "new_rebuttal_evidence",
    "implementation_smoke",
]
DeploymentTraversal = Literal["task_major_mode_minor"]
DeploymentTraversalProvenance = Literal[
    "reconstruction_choice_not_recovered",
    "predeclared_for_new_extension",
]
ReferenceCallback = Callable[[CDRInstance, "LegacyCDRMetaExperimentConfig"], CDRReferenceSolution]

_ARMS: tuple[LegacyCDRArm, ...] = ("vector", "set", "graph")
_MODES: tuple[LegacyDeploymentMode, ...] = ("full", "frozen_bases")
_PROTOCOLS: frozenset[str] = frozenset(
    {
        "in_scope",
        "scheduled",
        "full_jitter",
        "grid_only",
        "in_scope_5_to_2",
        "high_reaction_matched_all_7",
        "high_reaction_5_to_2",
    }
)
_RESULT_KIND = "legacy_cdr_meta_unit_v1"
_SUMMARY_KIND = "legacy_cdr_meta_summary_v1"
_DOMAIN_BOUNDS = (0.0, 1.0)


def _reject_unknown(value: Mapping[str, object], allowed: set[str], name: str) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"Unknown {name} key(s): {unknown}")


def _require_keys(value: Mapping[str, object], required: set[str], name: str) -> None:
    missing = sorted(required - set(value))
    if missing:
        raise ValueError(f"Missing {name} key(s): {missing}")


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a JSON object")
    if any(not isinstance(key, str) for key in value):
        raise TypeError(f"{name} keys must be strings")
    return cast(Mapping[str, object], value)


def _string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise TypeError(f"{name} must be a non-empty string")
    return value


def _integer(value: object, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _number(value: object, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a real scalar")
    result = float(value)
    if not isfinite(result) or (positive and result <= 0.0):
        qualifier = "finite and positive" if positive else "finite"
        raise ValueError(f"{name} must be {qualifier}")
    return result


def _boolean(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be boolean")
    return value


@dataclass(frozen=True, slots=True)
class LegacyCDRMetaExperimentConfig:
    """Strict configuration for one recovered submitted CDR cohort.

    The JSON schema intentionally repeats recovered constants.  This makes a
    configuration self-describing and lets the parser reject scientific drift
    before a long run begins.  ``task_limit`` is available only for the
    explicitly non-paper smoke profile.
    """

    schema_version: int
    profile: LegacyCDRProfile
    experiment_name: str
    protocol: LegacyCDRProtocol
    arms: tuple[LegacyCDRArm, ...]
    training_seeds_by_arm: Mapping[LegacyCDRArm, tuple[int, ...]]
    meta_steps: int
    meta_report_every: int
    deployment_steps: int
    deployment_report_every: int
    deployment_modes: tuple[LegacyDeploymentMode, ...]
    deployment_traversal: DeploymentTraversal
    deployment_traversal_provenance: DeploymentTraversalProvenance
    threshold: float
    n_interior: int
    n_initial: int
    n_periodic: int
    learning_rate: float
    adam_betas: tuple[float, float]
    adam_epsilon: float
    weight_decay: float
    orthogonality_weight: float
    reference_modes: int
    reference_times: int
    reference_rtol: float
    reference_atol: float
    reference_max_step: float | None
    vector_statistics_source: str
    vector_statistics_values: Mapping[str, tuple[float, float]]
    device: str
    dtype: Literal["float32"]
    deterministic_algorithms: bool
    resume_policy: Literal["restart_incomplete_arm_seed"]
    overwrite_policy: Literal["forbid"]
    paper_admissible: bool
    task_limit: int | None
    matched_pairing: Mapping[str, object] | None

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> LegacyCDRMetaExperimentConfig:
        """Parse a strict standalone JSON mapping and validate its profile."""

        root_keys = {
            "schema_version",
            "profile",
            "experiment_name",
            "protocol",
            "arms",
            "training_seeds_by_arm",
            "model",
            "optimization",
            "collocation",
            "deployment",
            "reference",
            "vector_statistics",
            "runtime",
            "safety",
            "matched_pairing",
        }
        _reject_unknown(value, root_keys, "configuration")
        _require_keys(value, root_keys - {"matched_pairing"}, "configuration")

        schema_version = _integer(value["schema_version"], "schema_version", minimum=1)
        if schema_version != 1:
            raise ValueError("schema_version must be exactly 1")
        profile_text = _string(value["profile"], "profile")
        if profile_text not in {
            "submitted_fresh_seed",
            "reviewer_ten_seed_extension",
            "new_rebuttal_evidence",
            "implementation_smoke",
        }:
            raise ValueError(
                "profile must be submitted_fresh_seed, reviewer_ten_seed_extension, "
                "new_rebuttal_evidence, or implementation_smoke"
            )
        profile = cast(LegacyCDRProfile, profile_text)
        protocol_text = _string(value["protocol"], "protocol")
        if protocol_text not in _PROTOCOLS:
            raise ValueError(
                "protocol must be one of in_scope, scheduled, full_jitter, grid_only, "
                "in_scope_5_to_2, high_reaction_matched_all_7, high_reaction_5_to_2; "
                "onset, CCP, and Fisher are unavailable on this runner"
            )
        protocol = cast(LegacyCDRProtocol, protocol_text)

        matched_pairing: Mapping[str, object] | None = None
        if "matched_pairing" in value:
            matched_pairing = _mapping(value["matched_pairing"], "matched_pairing")
            pairing_keys = {
                "task_draw_policy",
                "common_five_task_pairing",
                "collocation_stream_alignment",
            }
            _reject_unknown(matched_pairing, pairing_keys, "matched_pairing")
            _require_keys(matched_pairing, pairing_keys, "matched_pairing")

        arms_value = value["arms"]
        if not isinstance(arms_value, list) or any(
            not isinstance(item, str) for item in arms_value
        ):
            raise TypeError("arms must be a JSON string list")
        arms = tuple(cast(LegacyCDRArm, item) for item in arms_value)
        if not arms or len(set(arms)) != len(arms) or any(arm not in _ARMS for arm in arms):
            raise ValueError("arms must be a unique non-empty subset of vector, set, graph")

        seeds_raw = _mapping(value["training_seeds_by_arm"], "training_seeds_by_arm")
        _reject_unknown(seeds_raw, set(_ARMS), "training_seeds_by_arm")
        _require_keys(seeds_raw, set(arms), "training_seeds_by_arm")
        if set(seeds_raw) != set(arms):
            raise ValueError("training_seeds_by_arm keys must exactly match arms")
        seeds: dict[LegacyCDRArm, tuple[int, ...]] = {}
        for arm in arms:
            raw_arm_seeds = seeds_raw[arm]
            if not isinstance(raw_arm_seeds, list):
                raise TypeError(f"training_seeds_by_arm.{arm} must be a JSON list")
            parsed = tuple(
                _integer(seed, f"training_seeds_by_arm.{arm}[{index}]")
                for index, seed in enumerate(raw_arm_seeds)
            )
            if not parsed or len(set(parsed)) != len(parsed):
                raise ValueError(f"training_seeds_by_arm.{arm} must be non-empty and unique")
            seeds[arm] = parsed

        model = _mapping(value["model"], "model")
        model_keys = {
            "coordinate_width",
            "backbone_width",
            "coded_layers",
            "code_width",
            "activation",
            "basis_initialization",
            "code_transform",
            "encoder_widths",
            "graph_message_passing_steps",
            "graph_residual_update",
            "graph_jumping_knowledge",
        }
        _reject_unknown(model, model_keys, "model")
        _require_keys(model, model_keys, "model")
        expected_model: dict[str, object] = {
            "coordinate_width": 2,
            "backbone_width": 256,
            "coded_layers": 3,
            "code_width": 256,
            "activation": "tanh",
            "basis_initialization": "orthogonal",
            "code_transform": "submitted_direct_code",
            "graph_message_passing_steps": 2,
            "graph_residual_update": True,
            "graph_jumping_knowledge": True,
        }
        for key, expected in expected_model.items():
            if model[key] != expected:
                raise ValueError(f"model.{key} must equal recovered value {expected!r}")
        widths = _mapping(model["encoder_widths"], "model.encoder_widths")
        if dict(widths) != {"vector": 390, "set": 338, "graph": 219}:
            raise ValueError("model.encoder_widths must be vector=390, set=338, graph=219")

        optimization = _mapping(value["optimization"], "optimization")
        optimization_keys = {
            "meta_steps",
            "meta_report_every",
            "learning_rate",
            "adam_betas",
            "adam_epsilon",
            "weight_decay",
            "schedule",
            "gradient_clipping",
            "early_stopping",
            "orthogonality_weight",
        }
        _reject_unknown(optimization, optimization_keys, "optimization")
        _require_keys(optimization, optimization_keys, "optimization")
        if optimization["schedule"] != "none":
            raise ValueError("optimization.schedule must be 'none'")
        if optimization["gradient_clipping"] != "none":
            raise ValueError("optimization.gradient_clipping must be 'none'")
        if optimization["early_stopping"] != "none":
            raise ValueError("optimization.early_stopping must be 'none'")
        raw_betas = optimization["adam_betas"]
        if not isinstance(raw_betas, list) or len(raw_betas) != 2:
            raise ValueError("optimization.adam_betas must contain two values")
        betas = (
            _number(raw_betas[0], "optimization.adam_betas[0]"),
            _number(raw_betas[1], "optimization.adam_betas[1]"),
        )

        collocation = _mapping(value["collocation"], "collocation")
        collocation_keys = {"interior", "initial", "periodic", "policy", "draw_order"}
        _reject_unknown(collocation, collocation_keys, "collocation")
        _require_keys(collocation, collocation_keys, "collocation")
        if collocation["policy"] != "fresh_per_loss_evaluation":
            raise ValueError("collocation.policy must be fresh_per_loss_evaluation")
        if collocation["draw_order"] != ["interior_x", "interior_t", "initial_x", "periodic_t"]:
            raise ValueError("collocation.draw_order does not match the recovered stream")

        deployment = _mapping(value["deployment"], "deployment")
        deployment_keys = {
            "steps",
            "report_every",
            "modes",
            "traversal",
            "traversal_provenance",
            "threshold",
            "threshold_operator",
            "task_limit",
        }
        _reject_unknown(deployment, deployment_keys, "deployment")
        _require_keys(deployment, deployment_keys, "deployment")
        raw_modes = deployment["modes"]
        if (
            not isinstance(raw_modes, list)
            or not raw_modes
            or any(mode not in _MODES for mode in raw_modes)
            or len(set(raw_modes)) != len(raw_modes)
            or raw_modes != [mode for mode in _MODES if mode in raw_modes]
        ):
            raise ValueError(
                "deployment.modes must be a unique ordered subset of ['full','frozen_bases']"
            )
        deployment_modes = tuple(cast(LegacyDeploymentMode, mode) for mode in raw_modes)
        if deployment["traversal"] != "task_major_mode_minor":
            raise ValueError("deployment.traversal must be task_major_mode_minor")
        traversal_provenance_text = _string(
            deployment["traversal_provenance"],
            "deployment.traversal_provenance",
        )
        if traversal_provenance_text not in {
            "reconstruction_choice_not_recovered",
            "predeclared_for_new_extension",
        }:
            raise ValueError(
                "deployment.traversal_provenance must be reconstruction_choice_not_recovered "
                "or predeclared_for_new_extension"
            )
        traversal_provenance = cast(
            DeploymentTraversalProvenance,
            traversal_provenance_text,
        )
        if deployment["threshold_operator"] != "inclusive_le":
            raise ValueError("deployment.threshold_operator must be inclusive_le")
        task_limit_value = deployment["task_limit"]
        task_limit = (
            None
            if task_limit_value is None
            else _integer(task_limit_value, "deployment.task_limit", minimum=1)
        )

        reference = _mapping(value["reference"], "reference")
        reference_keys = {
            "n_modes",
            "n_times",
            "relative_tolerance",
            "absolute_tolerance",
            "maximum_step",
            "prediction_dtype",
            "reference_dtype",
            "metric",
            "denominator_epsilon",
        }
        _reject_unknown(reference, reference_keys, "reference")
        _require_keys(reference, reference_keys, "reference")
        if reference["prediction_dtype"] != "float32":
            raise ValueError("reference.prediction_dtype must be float32")
        if reference["reference_dtype"] != "float64":
            raise ValueError("reference.reference_dtype must be float64")
        if reference["metric"] != "global_frobenius_relative_l2":
            raise ValueError("reference.metric must be global_frobenius_relative_l2")
        if reference["denominator_epsilon"] != 1.0e-30:
            raise ValueError("reference.denominator_epsilon must equal 1e-30")
        maximum_step_raw = reference["maximum_step"]
        maximum_step = (
            None
            if maximum_step_raw is None
            else _number(maximum_step_raw, "reference.maximum_step", positive=True)
        )

        statistics_mapping = _mapping(value["vector_statistics"], "vector_statistics")
        _reject_unknown(statistics_mapping, {"source", "values"}, "vector_statistics")
        _require_keys(statistics_mapping, {"source", "values"}, "vector_statistics")
        statistics_source = _string(statistics_mapping["source"], "vector_statistics.source")
        raw_statistics = _mapping(statistics_mapping["values"], "vector_statistics.values")
        _reject_unknown(raw_statistics, {"a", "D", "r"}, "vector_statistics.values")
        _require_keys(raw_statistics, {"a", "D", "r"}, "vector_statistics.values")
        statistics_values: dict[str, tuple[float, float]] = {}
        for name in ("a", "D", "r"):
            row = _mapping(raw_statistics[name], f"vector_statistics.values.{name}")
            _reject_unknown(row, {"mean", "standard_deviation"}, f"statistics.{name}")
            _require_keys(row, {"mean", "standard_deviation"}, f"statistics.{name}")
            statistics_values[name] = (
                _number(row["mean"], f"statistics.{name}.mean"),
                _number(
                    row["standard_deviation"],
                    f"statistics.{name}.standard_deviation",
                    positive=True,
                ),
            )

        runtime = _mapping(value["runtime"], "runtime")
        runtime_keys = {"device", "dtype", "amp", "deterministic_algorithms"}
        _reject_unknown(runtime, runtime_keys, "runtime")
        _require_keys(runtime, runtime_keys, "runtime")
        if runtime["dtype"] != "float32":
            raise ValueError("runtime.dtype must be float32")
        if runtime["amp"] is not False:
            raise ValueError("runtime.amp must be false")

        safety = _mapping(value["safety"], "safety")
        safety_keys = {
            "output_unit",
            "resume_policy",
            "overwrite_policy",
            "paper_admissible",
        }
        _reject_unknown(safety, safety_keys, "safety")
        _require_keys(safety, safety_keys, "safety")
        if safety["output_unit"] != "one_arm_training_seed":
            raise ValueError("safety.output_unit must be one_arm_training_seed")
        if safety["resume_policy"] != "restart_incomplete_arm_seed":
            raise ValueError("safety.resume_policy must be restart_incomplete_arm_seed")
        if safety["overwrite_policy"] != "forbid":
            raise ValueError("safety.overwrite_policy must be forbid")

        config = cls(
            schema_version=schema_version,
            profile=profile,
            experiment_name=_string(value["experiment_name"], "experiment_name"),
            protocol=protocol,
            arms=arms,
            training_seeds_by_arm=seeds,
            meta_steps=_integer(optimization["meta_steps"], "optimization.meta_steps", minimum=1),
            meta_report_every=_integer(
                optimization["meta_report_every"],
                "optimization.meta_report_every",
                minimum=1,
            ),
            deployment_steps=_integer(deployment["steps"], "deployment.steps", minimum=1),
            deployment_report_every=_integer(
                deployment["report_every"], "deployment.report_every", minimum=1
            ),
            deployment_modes=deployment_modes,
            deployment_traversal="task_major_mode_minor",
            deployment_traversal_provenance=traversal_provenance,
            threshold=_number(deployment["threshold"], "deployment.threshold", positive=True),
            n_interior=_integer(collocation["interior"], "collocation.interior", minimum=1),
            n_initial=_integer(collocation["initial"], "collocation.initial", minimum=1),
            n_periodic=_integer(collocation["periodic"], "collocation.periodic", minimum=1),
            learning_rate=_number(
                optimization["learning_rate"], "optimization.learning_rate", positive=True
            ),
            adam_betas=betas,
            adam_epsilon=_number(
                optimization["adam_epsilon"], "optimization.adam_epsilon", positive=True
            ),
            weight_decay=_number(optimization["weight_decay"], "optimization.weight_decay"),
            orthogonality_weight=_number(
                optimization["orthogonality_weight"],
                "optimization.orthogonality_weight",
                positive=True,
            ),
            reference_modes=_integer(reference["n_modes"], "reference.n_modes", minimum=4),
            reference_times=_integer(reference["n_times"], "reference.n_times", minimum=2),
            reference_rtol=_number(
                reference["relative_tolerance"],
                "reference.relative_tolerance",
                positive=True,
            ),
            reference_atol=_number(
                reference["absolute_tolerance"],
                "reference.absolute_tolerance",
                positive=True,
            ),
            reference_max_step=maximum_step,
            vector_statistics_source=statistics_source,
            vector_statistics_values=statistics_values,
            device=_string(runtime["device"], "runtime.device"),
            dtype="float32",
            deterministic_algorithms=_boolean(
                runtime["deterministic_algorithms"], "runtime.deterministic_algorithms"
            ),
            resume_policy="restart_incomplete_arm_seed",
            overwrite_policy="forbid",
            paper_admissible=_boolean(safety["paper_admissible"], "safety.paper_admissible"),
            task_limit=task_limit,
            matched_pairing=matched_pairing,
        )
        config._validate_recovered_contract()
        return config

    def _validate_recovered_contract(self) -> None:
        """Reject profile/protocol values inconsistent with the recovered card."""

        new_profiles = {"new_rebuttal_evidence"}
        paired_high_reaction_protocols = {
            "high_reaction_matched_all_7",
            "high_reaction_5_to_2",
        }
        new_protocols = {
            "in_scope_5_to_2",
            *paired_high_reaction_protocols,
        }
        if self.protocol in new_protocols and self.profile not in {
            *new_profiles,
            "implementation_smoke",
        }:
            raise ValueError(
                "matched high-reaction protocols require an explicitly new, not-submitted profile"
            )
        if self.profile in new_profiles and self.protocol not in new_protocols:
            raise ValueError("new rebuttal profiles require one explicitly new CDR protocol")
        expected_pairing: dict[str, object] = {
            "task_draw_policy": "draw_all_seven_then_train_declared_structures",
            "common_five_task_pairing": True,
            "collocation_stream_alignment": (
                "seven_batches_per_step_with_no_forward_held_draws_for_five_to_two"
            ),
        }
        if self.protocol in paired_high_reaction_protocols:
            if dict(self.matched_pairing or {}) != expected_pairing:
                raise ValueError(
                    "matched high-reaction protocols require the exact task/collocation "
                    "pairing contract"
                )
        elif self.matched_pairing is not None:
            raise ValueError("matched_pairing is allowed only for matched high-reaction protocols")
        expected_traversal_provenance = (
            "predeclared_for_new_extension"
            if self.protocol in new_protocols
            else "reconstruction_choice_not_recovered"
        )
        if self.deployment_traversal_provenance != expected_traversal_provenance:
            raise ValueError(
                "deployment traversal provenance must distinguish the new predeclared "
                "extension from recovered historical protocols"
            )

        expected_statistics = (
            legacy_cdr_in_scope_statistics()
            if self.protocol in {"in_scope", "in_scope_5_to_2"}
            else legacy_cdr_high_reaction_statistics()
        )
        expected_source = (
            "derived_default_rng0_4000_interleaved_draws"
            if self.protocol in {"in_scope", "in_scope_5_to_2"}
            else "five_grid_nodes_population_std_plus_1e-8"
        )
        if self.vector_statistics_source != expected_source:
            raise ValueError(
                f"vector_statistics.source must be {expected_source!r} for {self.protocol}"
            )
        for name, statistic in expected_statistics.items():
            configured = self.vector_statistics_values[name]
            expected = (statistic.mean, statistic.standard_deviation)
            if configured != expected:
                raise ValueError(
                    f"vector_statistics.values.{name} must equal recovered values {expected}"
                )
        if self.learning_rate != 2.5e-4 or self.adam_betas != (0.9, 0.999):
            raise ValueError("recovered Adam requires lr=2.5e-4 and betas=(0.9,0.999)")
        if self.adam_epsilon != 1.0e-8 or self.weight_decay != 0.0:
            raise ValueError("recovered Adam requires eps=1e-8 and weight_decay=0")
        if self.orthogonality_weight != 1.0e-4 or self.threshold != 0.1:
            raise ValueError("recovered loss/metric require orthogonality=1e-4 and threshold=0.1")
        if self.deterministic_algorithms:
            raise ValueError("submitted CDR did not enable deterministic algorithms")

        if self.profile == "implementation_smoke":
            if self.paper_admissible:
                raise ValueError("implementation_smoke cannot be paper_admissible")
            if self.task_limit is None:
                raise ValueError("implementation_smoke requires an explicit task_limit")
            return

        if not self.paper_admissible:
            raise ValueError(
                "submitted and reviewer fresh-seed profiles must be marked paper_admissible"
            )
        if self.task_limit is not None:
            raise ValueError("paper-admissible fresh-seed profiles cannot truncate tasks")
        if self.arms != _ARMS:
            raise ValueError("fresh-seed profiles must declare vector, set, graph in order")
        if self.profile == "new_rebuttal_evidence":
            expected_seeds: dict[str, tuple[int, ...]] = {arm: tuple(range(10)) for arm in _ARMS}
        elif self.profile == "reviewer_ten_seed_extension":
            expected_seeds = {arm: tuple(range(10)) for arm in _ARMS}
        else:
            expected_seeds = {
                "vector": (0, 1, 2),
                "set": ((0, 1, 2, 3, 4, 5) if self.protocol == "grid_only" else (0, 1, 2)),
                "graph": ((0, 1, 2, 3, 4, 5) if self.protocol == "grid_only" else (0, 1, 2)),
            }
        if dict(self.training_seeds_by_arm) != expected_seeds:
            registry_name = (
                "balanced ten-seed new-evidence registry"
                if self.profile == "new_rebuttal_evidence"
                else "balanced ten-seed reviewer registry"
                if self.profile == "reviewer_ten_seed_extension"
                else "recovered submitted registry"
            )
            raise ValueError(f"training seeds must match {registry_name} {expected_seeds}")
        if self.profile == "new_rebuttal_evidence":
            expected = (
                (20_000, 2_000, 5_000, 200, 512)
                if self.protocol == "in_scope_5_to_2"
                else (30_000, 3_000, 3_000, 200, 512)
            )
        else:
            expected = {
                "in_scope": (20_000, 2_000, 5_000, 200, 25_000),
                "scheduled": (30_000, 3_000, 3_000, 200, 20_000),
                "full_jitter": (30_000, 3_000, 3_000, 200, 20_000),
                "grid_only": (30_000, 3_000, 3_000, 200, 20_000),
                "in_scope_5_to_2": (20_000, 2_000, 5_000, 200, 25_000),
                "high_reaction_matched_all_7": (30_000, 3_000, 3_000, 200, 20_000),
                "high_reaction_5_to_2": (30_000, 3_000, 3_000, 200, 20_000),
            }[self.protocol]
        observed = (
            self.meta_steps,
            self.meta_report_every,
            self.deployment_steps,
            self.deployment_report_every,
            self.n_interior,
        )
        if observed != expected:
            raise ValueError(f"{self.protocol} recovered budgets must equal {expected}")
        expected_boundary_counts = (
            (128, 128) if self.profile == "new_rebuttal_evidence" else (1_000, 1_000)
        )
        if (self.n_initial, self.n_periodic) != expected_boundary_counts:
            raise ValueError(
                "initial and periodic sample counts must match the selected profile "
                f"{expected_boundary_counts}"
            )
        expected_modes = ("full",) if self.profile in new_profiles else _MODES
        if self.deployment_modes != expected_modes:
            raise ValueError(f"deployment modes must match the selected profile {expected_modes}")
        if self.profile == "new_rebuttal_evidence" and self.device != "cpu":
            raise ValueError("new_rebuttal_evidence requires the predeclared CPU runtime")
        if (
            self.reference_modes,
            self.reference_times,
            self.reference_rtol,
            self.reference_atol,
            self.reference_max_step,
        ) != (256, 101, 1.0e-8, 1.0e-10, None):
            raise ValueError("CDR reference settings must be 256x101 BDF at 1e-8/1e-10")

    def seeds_for(self, arm: LegacyCDRArm) -> tuple[int, ...]:
        """Return admitted training seeds for ``arm``."""

        if arm not in self.arms:
            raise ValueError(f"arm {arm!r} is absent from this configuration")
        return self.training_seeds_by_arm[arm]

    def as_dict(self) -> dict[str, object]:
        """Return a normalized JSON-compatible configuration."""

        normalized: dict[str, object] = {
            "schema_version": self.schema_version,
            "profile": self.profile,
            "experiment_name": self.experiment_name,
            "protocol": self.protocol,
            "arms": list(self.arms),
            "training_seeds_by_arm": {
                arm: list(self.training_seeds_by_arm[arm]) for arm in self.arms
            },
            "model": {
                "coordinate_width": 2,
                "backbone_width": 256,
                "coded_layers": 3,
                "code_width": 256,
                "activation": "tanh",
                "basis_initialization": "orthogonal",
                "code_transform": "submitted_direct_code",
                "encoder_widths": {"vector": 390, "set": 338, "graph": 219},
                "graph_message_passing_steps": 2,
                "graph_residual_update": True,
                "graph_jumping_knowledge": True,
            },
            "optimization": {
                "meta_steps": self.meta_steps,
                "meta_report_every": self.meta_report_every,
                "learning_rate": self.learning_rate,
                "adam_betas": list(self.adam_betas),
                "adam_epsilon": self.adam_epsilon,
                "weight_decay": self.weight_decay,
                "schedule": "none",
                "gradient_clipping": "none",
                "early_stopping": "none",
                "orthogonality_weight": self.orthogonality_weight,
            },
            "collocation": {
                "interior": self.n_interior,
                "initial": self.n_initial,
                "periodic": self.n_periodic,
                "policy": "fresh_per_loss_evaluation",
                "draw_order": ["interior_x", "interior_t", "initial_x", "periodic_t"],
            },
            "deployment": {
                "steps": self.deployment_steps,
                "report_every": self.deployment_report_every,
                "modes": list(self.deployment_modes),
                "traversal": self.deployment_traversal,
                "traversal_provenance": self.deployment_traversal_provenance,
                "threshold": self.threshold,
                "threshold_operator": "inclusive_le",
                "task_limit": self.task_limit,
            },
            "reference": {
                "n_modes": self.reference_modes,
                "n_times": self.reference_times,
                "relative_tolerance": self.reference_rtol,
                "absolute_tolerance": self.reference_atol,
                "maximum_step": self.reference_max_step,
                "prediction_dtype": "float32",
                "reference_dtype": "float64",
                "metric": "global_frobenius_relative_l2",
                "denominator_epsilon": 1.0e-30,
            },
            "vector_statistics": {
                "source": self.vector_statistics_source,
                "values": {
                    name: {"mean": values[0], "standard_deviation": values[1]}
                    for name, values in self.vector_statistics_values.items()
                },
            },
            "runtime": {
                "device": self.device,
                "dtype": self.dtype,
                "amp": False,
                "deterministic_algorithms": self.deterministic_algorithms,
            },
            "safety": {
                "output_unit": "one_arm_training_seed",
                "resume_policy": self.resume_policy,
                "overwrite_policy": self.overwrite_policy,
                "paper_admissible": self.paper_admissible,
            },
        }
        if self.matched_pairing is not None:
            normalized["matched_pairing"] = dict(self.matched_pairing)
        return normalized


def load_legacy_cdr_meta_config(path: Path) -> LegacyCDRMetaExperimentConfig:
    """Load one strict recovered-CDR JSON configuration."""

    if not isinstance(path, Path):
        raise TypeError("path must be pathlib.Path")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return LegacyCDRMetaExperimentConfig.from_mapping(_mapping(raw, "configuration root"))


def preflight_legacy_cdr_meta_config(
    config: LegacyCDRMetaExperimentConfig,
) -> dict[str, object]:
    """Return the admitted unit matrix without constructing a model."""

    if not isinstance(config, LegacyCDRMetaExperimentConfig):
        raise TypeError("config must be LegacyCDRMetaExperimentConfig")
    device = torch.device(config.device)
    available = device.type != "cuda" or torch.cuda.is_available()
    is_new_protocol = config.protocol in {
        "in_scope_5_to_2",
        "high_reaction_matched_all_7",
        "high_reaction_5_to_2",
    }
    is_new_rebuttal = config.profile in {
        "new_rebuttal_evidence",
        "new_rebuttal_paper_scale",
    }
    return {
        "status": "ready" if available else "runtime_unavailable",
        "experiment_name": config.experiment_name,
        "profile": config.profile,
        "protocol": config.protocol,
        "scientific_admission": (
            "new_rebuttal_evidence"
            if is_new_rebuttal
            else "reviewer_ten_seed_extension"
            if config.profile == "reviewer_ten_seed_extension"
            else "fresh_seed_replication"
            if config.paper_admissible
            else "implementation_only"
        ),
        "submitted_artifact": config.profile == "submitted_fresh_seed",
        "evidence_lineage": "configured_protocol" if is_new_protocol else "recovered_protocol",
        "bitwise_historical_replay": False,
        "historical_replay_applicable": not is_new_protocol,
        "bitwise_blockers": (
            []
            if is_new_protocol
            else [
                "historical PyTorch/NumPy/SciPy/CUDA versions were not retained",
                "deployment task/mode traversal was not retained",
            ]
        ),
        "deployment_traversal_choice": config.deployment_traversal,
        "deployment_traversal_provenance": config.deployment_traversal_provenance,
        "paired_randomness_contract": {
            "training_seed_ids_shared_across_arms": len(
                {config.seeds_for(arm) for arm in config.arms}
            )
            == 1,
            "numpy_task_stream_shared_by_seed": True,
            "pytorch_collocation_stream_pointwise_shared_across_arms": False,
            "reason": (
                "Each arm is seeded once before architecture construction. Different encoder "
                "shapes consume different numbers of PyTorch draws before collocation sampling."
            ),
        },
        "resume_policy": config.resume_policy,
        "device_available": available,
        "units": [
            {"arm": arm, "training_seed": seed}
            for arm in config.arms
            for seed in config.seeds_for(arm)
        ],
    }


def _deployment_tasks(
    config: LegacyCDRMetaExperimentConfig,
) -> tuple[tuple[str, CDRInstance], ...]:
    """Return the fixed ordered deployment registry for one protocol."""

    if config.protocol == "in_scope":
        tasks = in_scope_deployment_tasks()
        labelled = tuple(
            ("seen_control" if index < 10 else "held_structure", task)
            for index, task in enumerate(tasks)
        )
        if len(labelled) != 16:
            raise RuntimeError("in-scope deployment registry must contain 16 tasks")
    elif config.protocol == "in_scope_5_to_2":
        tasks = in_scope_deployment_tasks()
        labelled = tuple(
            (
                "seen_structure_reliable_range" if index < 10 else "held_structure_reliable_range",
                task,
            )
            for index, task in enumerate(tasks)
        )
        if len(labelled) != 16:
            raise RuntimeError("reliable-range five-to-two registry must contain 16 tasks")
        if sum(group == "held_structure_reliable_range" for group, _ in labelled) != 6:
            raise RuntimeError("reliable-range registry must contain six held tasks")
    elif config.protocol in {
        "high_reaction_matched_all_7",
        "high_reaction_5_to_2",
    }:
        tasks = high_reaction_deployment_tasks(
            fisher_diffusion=1.0e-2,
            adr_diffusion=1.0e-2,
        )
        labelled = tuple(
            (
                "held_structure_high_reaction"
                if task.structure in IN_SCOPE_HELD_STRUCTURES
                else "seen_structure_high_reaction",
                task,
            )
            for task in tasks
        )
        if len(labelled) != 12:
            raise RuntimeError("matched high-reaction registry must contain 12 tasks")
        if sum(group == "held_structure_high_reaction" for group, _ in labelled) != 8:
            raise RuntimeError("matched high-reaction registry must contain eight held tasks")
        if sum(group == "seen_structure_high_reaction" for group, _ in labelled) != 4:
            raise RuntimeError("matched high-reaction registry must contain four seen tasks")
    else:
        failure = high_reaction_deployment_tasks(
            fisher_diffusion=1.0e-2,
            adr_diffusion=1.0e-2,
        )
        controls = high_reaction_control_tasks()
        labelled = tuple(("high_reaction", task) for task in failure) + tuple(
            ("in_scope_control", task) for task in controls
        )
        if len(labelled) != 19:
            raise RuntimeError("high-reaction registry must contain 12 failures plus 7 controls")
    if config.task_limit is not None:
        return labelled[: config.task_limit]
    return labelled


def preflight_legacy_cdr_reviewer_extension(
    config: LegacyCDRMetaExperimentConfig,
    submitted_config: LegacyCDRMetaExperimentConfig,
) -> dict[str, object]:
    """Audit one balanced ten-seed reviewer rerun against its submitted source.

    Only cohort identity and the declared training-seed registry may differ.
    Architecture, task registry, optimization, collocation, deployment, reference,
    and runtime fields must remain identical to the recovered submitted protocol.
    The returned workload is an exact count of optimizer and structure-update
    units, not a hardware-specific wall-time prediction.
    """

    if config.profile != "reviewer_ten_seed_extension":
        raise ValueError("config must use profile reviewer_ten_seed_extension")
    if submitted_config.profile != "submitted_fresh_seed":
        raise ValueError("submitted_config must use profile submitted_fresh_seed")
    if config.protocol != submitted_config.protocol:
        raise ValueError("reviewer and submitted configurations must use one protocol")

    reviewer_contract = config.as_dict()
    submitted_contract = submitted_config.as_dict()
    for value in (reviewer_contract, submitted_contract):
        value.pop("profile")
        value.pop("experiment_name")
        value.pop("training_seeds_by_arm")
    if reviewer_contract != submitted_contract:
        raise ValueError(
            "reviewer extension changes fields other than cohort identity and training seeds"
        )

    task_count = len(_deployment_tasks(config))
    unit_count = sum(len(config.seeds_for(arm)) for arm in config.arms)
    structures_per_meta_step = 5 if config.protocol == "in_scope" else 7
    meta_optimizer_steps = unit_count * config.meta_steps
    meta_structure_updates = meta_optimizer_steps * structures_per_meta_step
    deployment_optimizer_steps = (
        unit_count * task_count * len(config.deployment_modes) * config.deployment_steps
    )
    pointwise_physics_evaluations = (
        meta_structure_updates * config.n_interior + deployment_optimizer_steps * config.n_interior
    )
    parameter_inventory = {
        arm: {
            "backbone": LEGACY_CDR_BACKBONE_PARAMETERS,
            "encoder": legacy_cdr_encoder_ledger(arm).registered_parameters,
            "total": legacy_cdr_encoder_ledger(arm).arm_total_parameters,
        }
        for arm in config.arms
    }
    submitted_seeds = {arm: set(submitted_config.seeds_for(arm)) for arm in submitted_config.arms}
    return {
        **preflight_legacy_cdr_meta_config(config),
        "submitted_experiment_name": submitted_config.experiment_name,
        "submitted_config_sha256": _canonical_hash(submitted_config.as_dict()),
        "reviewer_config_sha256": _canonical_hash(config.as_dict()),
        "scientific_contract_sha256": _canonical_hash(reviewer_contract),
        "scientific_contract_matches_submitted": True,
        "cohort_interpretation": (
            "new balanced ten-run rerun under the recovered protocol; not the submitted "
            "three/six-seed artifact cohort"
        ),
        "seed_registry": {
            "all_arms": list(range(10)),
            "retained_ids": [0, 1, 2],
            "added_ids": list(range(3, 10)),
            "ids_absent_from_submitted_registry_by_arm": {
                arm: sorted(set(config.seeds_for(arm)) - submitted_seeds[arm])
                for arm in config.arms
            },
            "failed_seed_policy": "retain_in_denominator_never_replace",
        },
        "task_contract": {
            "deployment_tasks_per_training_seed": task_count,
            "deployment_modes": list(config.deployment_modes),
            "structures_per_grouped_meta_step": structures_per_meta_step,
            "task_order_equal_to_submitted": True,
        },
        "parameter_inventory": parameter_inventory,
        "paper_scale_workload": {
            "arm_seed_units": unit_count,
            "meta_optimizer_steps": meta_optimizer_steps,
            "meta_structure_updates": meta_structure_updates,
            "deployment_optimizer_steps": deployment_optimizer_steps,
            "interior_point_structure_evaluations": pointwise_physics_evaluations,
            "excludes": [
                "initial and periodic samples",
                "reference solves",
                "oracle evaluations",
                "encoder and reporting overhead",
            ],
        },
        "output_isolation_requirement": (
            "write reviewer-extension results under a new directory; never reuse a "
            "submitted-cohort result path"
        ),
    }


def preflight_legacy_cdr_matched_high_reaction(
    config: LegacyCDRMetaExperimentConfig,
) -> dict[str, object]:
    """Audit one configured member of the matched high-reaction pair."""

    if config.profile != "new_rebuttal_evidence":
        raise ValueError("config must use an explicitly new rebuttal profile")
    if config.protocol not in {"high_reaction_matched_all_7", "high_reaction_5_to_2"}:
        raise ValueError("config must use one matched high-reaction protocol")

    tasks = _deployment_tasks(config)
    training_structures = (
        (*IN_SCOPE_TRAIN_STRUCTURES, *IN_SCOPE_HELD_STRUCTURES)
        if config.protocol == "high_reaction_matched_all_7"
        else IN_SCOPE_TRAIN_STRUCTURES
    )
    unit_count = sum(len(config.seeds_for(arm)) for arm in config.arms)
    meta_optimizer_steps = unit_count * config.meta_steps
    meta_structure_updates = meta_optimizer_steps * len(training_structures)
    deployment_optimizer_steps = (
        unit_count * len(tasks) * len(config.deployment_modes) * config.deployment_steps
    )
    physics_updates = meta_structure_updates + deployment_optimizer_steps
    coordinate_rows_per_update = config.n_interior + config.n_initial + 2 * config.n_periodic
    return {
        **preflight_legacy_cdr_meta_config(config),
        "matched_pair_id": "cdr-high-reaction-all7-vs-5to2-v1",
        "submitted_artifact": False,
        "evidence_lineage": "configured_protocol",
        "training_structure_count": len(training_structures),
        "training_structures": [structure.value for structure in training_structures],
        "deployment_contract": {
            "task_count": len(tasks),
            "seen_structure_high_reaction_count": sum(
                group == "seen_structure_high_reaction" for group, _ in tasks
            ),
            "held_structure_high_reaction_count": sum(
                group == "held_structure_high_reaction" for group, _ in tasks
            ),
            "task_ids": [task.task_id for _, task in tasks],
            "primary_reducer": (
                "within each seed, mean over the eight held AR/ADR tasks; then mean and "
                "sample SD over ten independent training seeds"
            ),
            "cross_tier_pooling_forbidden": True,
        },
        "coefficient_coverage": {
            "curriculum": "scheduled",
            "zero_jitter_through_iteration": 8_000,
            "full_jitter_at_iteration": 24_000,
            "total_meta_iterations": config.meta_steps,
            "axes": {
                name: {
                    "grid_nodes_in_sampling_coordinate": list(axis.nodes),
                    "jitter_half_width": axis.half_spacing,
                    "bounds_in_sampling_coordinate": list(axis.bounds),
                    "sampling_coordinate": "log10" if axis.logarithmic else "identity",
                }
                for name, axis in CDR_AXIS_GRIDS.items()
            },
            "draw_order": (
                "fixed structure order; within structure use active a,D,r order; each "
                "axis consumes one node-index draw followed by one jitter draw"
            ),
        },
        "randomness_contract": {
            "independent_replication_unit": "arm_by_training_seed",
            "training_seeds": list(range(10)),
            "task_stream": "numpy.random.default_rng(seed)",
            "collocation_stream": "continuing global PyTorch device stream",
            "deployment_reseed": False,
            "failed_seed_policy": "retain_in_denominator_never_replace",
        },
        "workload": {
            "arm_seed_units": unit_count,
            "meta_optimizer_steps": meta_optimizer_steps,
            "meta_structure_updates": meta_structure_updates,
            "deployment_optimizer_steps": deployment_optimizer_steps,
            "interior_point_evaluations": physics_updates * config.n_interior,
            "coordinate_rows_in_physics_losses": physics_updates * coordinate_rows_per_update,
            "reference_solves": unit_count * len(tasks),
            "wall_time": "measure with a full-unit or representative-step benchmark",
        },
        "reporting_gate": (
            "do not report a pair member until all 30 arm-by-seed units complete; "
            "do not replace failed seeds"
        ),
    }


def preflight_legacy_cdr_matched_pair(
    all_seven: LegacyCDRMetaExperimentConfig,
    five_to_two: LegacyCDRMetaExperimentConfig,
) -> dict[str, object]:
    """Prove that a new all-seven/five-to-two pair differs only in train structures."""

    if all_seven.protocol != "high_reaction_matched_all_7":
        raise ValueError("all_seven must use protocol high_reaction_matched_all_7")
    if five_to_two.protocol != "high_reaction_5_to_2":
        raise ValueError("five_to_two must use protocol high_reaction_5_to_2")
    all_contract = all_seven.as_dict()
    five_contract = five_to_two.as_dict()
    for contract in (all_contract, five_contract):
        contract.pop("experiment_name")
        contract.pop("protocol")
    if all_contract != five_contract:
        raise ValueError(
            "matched configs may differ only in experiment_name and training-structure protocol"
        )
    all_tasks = _deployment_tasks(all_seven)
    five_tasks = _deployment_tasks(five_to_two)
    if [(_group, task.task_id) for _group, task in all_tasks] != [
        (_group, task.task_id) for _group, task in five_tasks
    ]:
        raise ValueError("matched configs must deploy on identical labelled tasks")
    return {
        "status": "ready",
        "matched_pair_id": "cdr-high-reaction-all7-vs-5to2-v1",
        "submitted_artifact": False,
        "only_intended_difference": "meta_training_structure_coverage",
        "all_seven_training_structures": [
            structure.value for structure in (*IN_SCOPE_TRAIN_STRUCTURES, *IN_SCOPE_HELD_STRUCTURES)
        ],
        "five_to_two_training_structures": [
            structure.value for structure in IN_SCOPE_TRAIN_STRUCTURES
        ],
        "identical_labelled_deployment_tasks": True,
        "deployment_task_count": len(all_tasks),
        "scientific_contract_sha256": _canonical_hash(all_contract),
    }


def preflight_legacy_cdr_reliable_five_to_two(
    config: LegacyCDRMetaExperimentConfig,
) -> dict[str, object]:
    """Audit the new reliable-range five-to-two reviewer cohort."""

    if config.profile != "new_rebuttal_evidence":
        raise ValueError("reliable-range extension must use profile new_rebuttal_evidence")
    if config.protocol != "in_scope_5_to_2":
        raise ValueError("reliable-range extension must use protocol in_scope_5_to_2")
    tasks = _deployment_tasks(config)
    unit_count = sum(len(config.seeds_for(arm)) for arm in config.arms)
    meta_optimizer_steps = unit_count * config.meta_steps
    meta_structure_updates = meta_optimizer_steps * len(IN_SCOPE_TRAIN_STRUCTURES)
    deployment_optimizer_steps = (
        unit_count * len(tasks) * len(config.deployment_modes) * config.deployment_steps
    )
    physics_updates = meta_structure_updates + deployment_optimizer_steps
    coordinate_rows_per_update = config.n_interior + config.n_initial + 2 * config.n_periodic
    return {
        **preflight_legacy_cdr_meta_config(config),
        "cohort_id": "cdr-reliable-range-5to2-v1",
        "submitted_artifact": False,
        "evidence_lineage": "configured_protocol",
        "training_structures": [structure.value for structure in IN_SCOPE_TRAIN_STRUCTURES],
        "deployment_contract": {
            "task_count": len(tasks),
            "seen_structure_reliable_range_count": sum(
                group == "seen_structure_reliable_range" for group, _ in tasks
            ),
            "held_structure_reliable_range_count": sum(
                group == "held_structure_reliable_range" for group, _ in tasks
            ),
            "primary_reducer": (
                "within each seed, mean over the six reliable-range held AR/ADR tasks; "
                "then mean and sample SD over ten independent training seeds"
            ),
            "cross_tier_pooling_forbidden": True,
        },
        "coefficient_coverage": {
            "a": "uniform on [2,4]",
            "D": "log-uniform on [1e-3,1e-1]",
            "r": "uniform on [1,4]",
            "draw_order": "fixed A,D,R,AD,DR structure order and active a,D,r axis order",
        },
        "workload": {
            "arm_seed_units": unit_count,
            "meta_optimizer_steps": meta_optimizer_steps,
            "meta_structure_updates": meta_structure_updates,
            "deployment_optimizer_steps": deployment_optimizer_steps,
            "interior_point_evaluations": physics_updates * config.n_interior,
            "coordinate_rows_in_physics_losses": physics_updates * coordinate_rows_per_update,
            "reference_solves": unit_count * len(tasks),
            "wall_time": "measure with a full-unit or representative-step benchmark",
        },
        "reporting_gate": (
            "do not report until all 30 arm-by-seed units complete; do not replace failed seeds"
        ),
    }


def _reference_config(config: LegacyCDRMetaExperimentConfig) -> CDRReferenceConfig:
    """Build the deterministic Fourier/BDF reference configuration."""

    return CDRReferenceConfig(
        n_modes=config.reference_modes,
        x_start=0.0,
        x_stop=1.0,
        relative_tolerance=config.reference_rtol,
        absolute_tolerance=config.reference_atol,
        maximum_step=config.reference_max_step,
    )


def _numpy_initial_condition(x: np.ndarray) -> np.ndarray:
    """Evaluate the recovered CDR initial condition in float64."""

    values = np.asarray(x, dtype=np.float64)
    two_pi_x = 2.0 * np.pi * values
    return np.asarray(
        0.5
        + 0.20 * np.sin(two_pi_x)
        + 0.10 * np.sin(2.0 * two_pi_x + 0.7)
        + 0.05 * np.cos(3.0 * two_pi_x),
        dtype=np.float64,
    )


def _solve_reference(
    task: CDRInstance,
    config: LegacyCDRMetaExperimentConfig,
) -> CDRReferenceSolution:
    """Generate one exact-grid deterministic CDR reference field."""

    if not isinstance(task, CDRInstance):
        raise TypeError("task must be CDRInstance")
    coefficients = task.coefficients()
    times = np.linspace(0.0, 1.0, config.reference_times, dtype=np.float64)
    return solve_cdr_reference(
        _numpy_initial_condition,
        times,
        advection=0.0 if coefficients.advection is None else coefficients.advection,
        diffusion=0.0 if coefficients.diffusion is None else coefficients.diffusion,
        reaction=0.0 if coefficients.reaction is None else coefficients.reaction,
        config=_reference_config(config),
    )


def _validate_reference(
    reference: CDRReferenceSolution,
    config: LegacyCDRMetaExperimentConfig,
) -> None:
    """Validate exact grid shape, coordinates, and reference dtype."""

    if not isinstance(reference, CDRReferenceSolution):
        raise TypeError("reference callback must return CDRReferenceSolution")
    expected_shape = (config.reference_times, config.reference_modes)
    if reference.u.shape != expected_shape:
        raise ValueError(f"reference field must have shape {expected_shape}")
    expected_x = np.linspace(
        0.0,
        1.0,
        config.reference_modes,
        endpoint=False,
        dtype=np.float64,
    )
    expected_t = np.linspace(0.0, 1.0, config.reference_times, dtype=np.float64)
    if not np.array_equal(reference.x, expected_x) or not np.array_equal(reference.t, expected_t):
        raise ValueError("reference coordinates do not match the configured CDR evaluation grid")


def _prepare_references(
    config: LegacyCDRMetaExperimentConfig,
    tasks: Sequence[tuple[str, CDRInstance]],
    callback: ReferenceCallback,
) -> tuple[dict[str, CDRReferenceSolution], list[dict[str, object]]]:
    """Create and checksum references before any training seed is installed."""

    references: dict[str, CDRReferenceSolution] = {}
    records: list[dict[str, object]] = []
    for group, task in tasks:
        reference = callback(task, config)
        _validate_reference(reference, config)
        references[task.task_id] = reference
        records.append(
            {
                "task_id": task.task_id,
                "group": group,
                "field_sha256": hashlib.sha256(reference.u.tobytes(order="C")).hexdigest(),
                "shape": list(reference.u.shape),
                "dtype": str(reference.u.dtype),
                "function_evaluations": reference.function_evaluations,
                "jacobian_evaluations": reference.jacobian_evaluations,
                "lu_decompositions": reference.lu_decompositions,
            }
        )
    return references, records


def _validate_module_float32(module: nn.Module, name: str) -> torch.device:
    """Require finite float32 parameters on exactly one non-meta device."""

    if not isinstance(module, nn.Module):
        raise TypeError(f"{name} must be torch.nn.Module")
    parameters = tuple(module.named_parameters())
    if not parameters:
        raise RuntimeError(f"{name} unexpectedly has no parameters")
    if {parameter.dtype for _, parameter in parameters} != {torch.float32}:
        raise TypeError(f"{name} parameters must all remain torch.float32")
    devices = {parameter.device for _, parameter in parameters}
    if len(devices) != 1:
        raise ValueError(f"{name} parameters must share one device")
    device = next(iter(devices))
    if device.type == "meta":
        raise ValueError(f"{name} cannot execute on the meta device")
    for parameter_name, parameter in parameters:
        if not torch.isfinite(parameter).all().item():
            raise FloatingPointError(f"{name} parameter {parameter_name} contains NaN or Inf")
    return device


def _vector_statistics(
    config: LegacyCDRMetaExperimentConfig,
) -> Mapping[str, ScalarStatistics]:
    """Return validated ScalarStatistics instances for the configured protocol."""

    return _protocol_vector_statistics(config.protocol)


@lru_cache(maxsize=2)
def _protocol_vector_statistics(
    protocol: LegacyCDRProtocol,
) -> Mapping[str, ScalarStatistics]:
    """Cache deterministic protocol statistics outside all RNG streams."""

    return (
        legacy_cdr_in_scope_statistics()
        if protocol in {"in_scope", "in_scope_5_to_2"}
        else legacy_cdr_high_reaction_statistics()
    )


def _encode_task(
    arm: LegacyCDRArm,
    encoder: nn.Module,
    task: CDRInstance,
    config: LegacyCDRMetaExperimentConfig,
    *,
    device: torch.device,
) -> Tensor:
    """Lower and encode one task with the exact arm-specific descriptor."""

    spec = build_cdr_spec(task.coefficients())
    if arm == "vector":
        descriptor = legacy_cdr_coefficient_vector(
            spec,
            _vector_statistics(config),
            dtype=torch.float32,
            device=device,
        )
    elif arm == "set":
        descriptor = legacy_cdr_term_set_data(spec, dtype=torch.float32, device=device)
    else:
        descriptor = legacy_cdr_operator_graph_data(
            spec,
            dtype=torch.float32,
            device=device,
        )
    codes = encoder(descriptor)
    if not isinstance(codes, Tensor):
        raise TypeError("legacy encoder must return a torch.Tensor")
    if codes.dtype != torch.float32 or codes.device != device:
        raise TypeError("legacy encoder codes must be float32 on the execution device")
    if not torch.isfinite(codes).all().item():
        raise FloatingPointError("legacy encoder codes contain NaN or Inf")
    return codes


@dataclass(frozen=True, slots=True)
class _PhysicsComponents:
    """Three scalar float32 CDR loss components for one task."""

    residual: Tensor
    initial: Tensor
    periodic_value: Tensor


def _physics_components(
    backbone: LegacyCDRBackbone,
    codes: Tensor,
    task: CDRInstance,
    batch: PhysicsBatch,
) -> _PhysicsComponents:
    """Compute residual, soft-IC, and periodic-value MSEs without a basis term."""

    if not isinstance(backbone, LegacyCDRBackbone):
        raise TypeError("backbone must be LegacyCDRBackbone")
    if not isinstance(codes, Tensor):
        raise TypeError("codes must be a torch.Tensor")
    if not isinstance(task, CDRInstance):
        raise TypeError("task must be CDRInstance")
    if not isinstance(batch, PhysicsBatch):
        raise TypeError("batch must be PhysicsBatch")
    if batch.initial is None or batch.periodic_left is None or batch.periodic_right is None:
        raise ValueError("legacy CDR requires initial and periodic-value batches")

    spec = build_cdr_spec(task.coefficients())
    interior = batch.interior.detach().clone().requires_grad_(True)
    prediction = backbone(interior, codes)
    residual_values = evaluate_residuals(spec, interior, prediction)
    residual = residual_values.square().mean()

    initial_prediction = backbone(batch.initial, codes)
    initial_target = cdr_initial_condition(batch.initial[:, 0])
    initial = (initial_prediction - initial_target).square().mean()

    left = backbone(batch.periodic_left, codes)
    right = backbone(batch.periodic_right, codes)
    periodic_value = (left - right).square().mean()
    for name, value in (
        ("residual", residual),
        ("initial", initial),
        ("periodic_value", periodic_value),
    ):
        if value.ndim != 0 or value.dtype != torch.float32 or not torch.isfinite(value).item():
            raise FloatingPointError(f"invalid legacy CDR {name} loss")
    return _PhysicsComponents(residual, initial, periodic_value)


def _sample_batch(config: LegacyCDRMetaExperimentConfig, device: torch.device) -> PhysicsBatch:
    """Consume one recovered global-device collocation draw sequence."""

    return sample_xt_physics_batch_global(
        n_interior=config.n_interior,
        n_initial=config.n_initial,
        n_periodic=config.n_periodic,
        x_bounds=_DOMAIN_BOUNDS,
        t_bounds=_DOMAIN_BOUNDS,
        dtype=torch.float32,
        device=device,
    )


def _consume_matched_held_collocation_draws(
    config: LegacyCDRMetaExperimentConfig,
    device: torch.device,
) -> int:
    """Advance two held-structure batch draws for strict five-to-two pairing.

    The returned batches are deliberately discarded without an encoder or
    backbone forward pass.  Thus AR/ADR cannot contribute to the loss, while
    the next meta-step starts from the same PyTorch sampling-stream position as
    the matched all-seven cohort.
    """

    if config.protocol != "high_reaction_5_to_2":
        return 0
    held_count = len(IN_SCOPE_HELD_STRUCTURES)
    for _ in range(held_count):
        _sample_batch(config, device)
    return held_count


def _meta_group(
    config: LegacyCDRMetaExperimentConfig,
    step: int,
    task_rng: np.random.Generator,
) -> tuple[CDRInstance, ...]:
    """Sample one fixed-order group from the separate NumPy task stream."""

    if config.protocol in {"in_scope", "in_scope_5_to_2"}:
        return sample_submitted_in_scope_group(task_rng)
    if config.protocol in {"high_reaction_matched_all_7", "high_reaction_5_to_2"}:
        curriculum = (
            CDRCurriculumConfig(
                mode="grid_only",
                hold_steps=0,
                full_coverage_step=1,
                total_steps=config.meta_steps,
            )
            if config.profile == "implementation_smoke"
            else CDRCurriculumConfig(
                mode="scheduled",
                hold_steps=8_000,
                full_coverage_step=24_000,
                total_steps=config.meta_steps,
            )
        )
        if config.protocol == "high_reaction_5_to_2":
            return sample_high_reaction_five_to_two_group(step, task_rng, curriculum)
        return sample_submitted_high_reaction_group(step, task_rng, curriculum)
    curriculum = CDRCurriculumConfig(
        mode=config.protocol,
        hold_steps=8_000,
        full_coverage_step=24_000,
        total_steps=config.meta_steps,
    )
    return sample_submitted_high_reaction_group(step, task_rng, curriculum)


def _adam(
    parameters: Sequence[nn.Parameter],
    config: LegacyCDRMetaExperimentConfig,
) -> torch.optim.Adam:
    """Construct the recovered one-group Adam optimizer."""

    if not parameters or len({id(parameter) for parameter in parameters}) != len(parameters):
        raise ValueError("optimizer parameters must be non-empty and unique")
    return torch.optim.Adam(
        list(parameters),
        lr=config.learning_rate,
        betas=config.adam_betas,
        eps=config.adam_epsilon,
        weight_decay=config.weight_decay,
    )


def _report_step(step: int, *, budget: int, cadence: int) -> bool:
    """Return whether a one-based update step belongs in the stored trace."""

    return step == 1 or step % cadence == 0 or step == budget


def _task_record(task: CDRInstance, group: str) -> dict[str, object]:
    """Return one coefficient-explicit JSON task identity."""

    return {
        "task_id": task.task_id,
        "group": group,
        "structure": task.structure.value,
        "a": task.advection,
        "D": task.diffusion,
        "r": task.reaction,
    }


def _evaluate_relative_l2(
    backbone: LegacyCDRBackbone,
    codes: Tensor,
    reference: CDRReferenceSolution,
) -> float:
    """Evaluate one full-grid float32 prediction and float64 Frobenius metric."""

    device = backbone.validate_execution_state()
    x_grid, t_grid = np.meshgrid(reference.x, reference.t, indexing="xy")
    coordinates = np.stack((x_grid.ravel(), t_grid.ravel()), axis=1)
    coordinate_tensor = torch.as_tensor(coordinates, dtype=torch.float32, device=device)
    with torch.no_grad():
        prediction = backbone(coordinate_tensor, codes).reshape(reference.u.shape)
    estimate = prediction.detach().cpu().numpy().astype(np.float64, copy=False)
    numerator = float(np.linalg.norm((estimate - reference.u).ravel()))
    denominator = float(np.linalg.norm(reference.u.ravel())) + 1.0e-30
    error = numerator / denominator
    if not isfinite(error):
        raise FloatingPointError("deployment relative L2 is NaN or Inf")
    return error


def _train_meta(
    config: LegacyCDRMetaExperimentConfig,
    arm: LegacyCDRArm,
    backbone: LegacyCDRBackbone,
    encoder: nn.Module,
    task_rng: np.random.Generator,
    *,
    device: torch.device,
) -> list[dict[str, object]]:
    """Run the recovered grouped meta loop with one basis penalty per update."""

    backbone_device = backbone.validate_execution_state()
    encoder_device = _validate_module_float32(encoder, "legacy CDR encoder")
    if backbone_device != device or encoder_device != device:
        raise ValueError("backbone, encoder, and configured execution device must agree")
    validate_legacy_cdr_encoder_parameter_inventory(encoder, arm)
    parameters = tuple(backbone.parameters()) + tuple(encoder.parameters())
    optimizer = _adam(parameters, config)
    trace: list[dict[str, object]] = []

    for zero_based_step in range(config.meta_steps):
        group = _meta_group(config, zero_based_step, task_rng)
        residuals: list[Tensor] = []
        initials: list[Tensor] = []
        periodics: list[Tensor] = []
        optimizer.zero_grad(set_to_none=True)
        for task in group:
            codes = _encode_task(arm, encoder, task, config, device=device)
            components = _physics_components(backbone, codes, task, _sample_batch(config, device))
            residuals.append(components.residual)
            initials.append(components.initial)
            periodics.append(components.periodic_value)
        alignment_draws = _consume_matched_held_collocation_draws(config, device)
        total = legacy_cdr_meta_objective(
            torch.stack(residuals),
            torch.stack(initials),
            torch.stack(periodics),
            backbone,
        )
        total.backward()
        optimizer.step()
        step = zero_based_step + 1
        if _report_step(step, budget=config.meta_steps, cadence=config.meta_report_every):
            trace.append(
                {
                    "step": step,
                    "joint_loss": float(total.detach().cpu()),
                    "task_ids": [task.task_id for task in group],
                    "held_collocation_batches_consumed_without_loss": alignment_draws,
                }
            )
    return trace


def _deploy_one(
    config: LegacyCDRMetaExperimentConfig,
    arm: LegacyCDRArm,
    trained_backbone: LegacyCDRBackbone,
    encoder: nn.Module,
    task: CDRInstance,
    group: str,
    mode: LegacyDeploymentMode,
    reference: CDRReferenceSolution,
    *,
    device: torch.device,
) -> dict[str, object]:
    """Deploy one task/mode without reseeding or mutating the meta state."""

    with torch.no_grad():
        predicted_codes = _encode_task(arm, encoder, task, config, device=device)
    backbone = copy.deepcopy(trained_backbone)
    backbone.validate_execution_state()
    codes = legacy_cdr_deployment_codes(predicted_codes, backbone)
    optimizer_parameters = configure_legacy_cdr_deployment(backbone, codes, mode=mode)
    optimizer = _adam(optimizer_parameters, config)

    initial_error = _evaluate_relative_l2(backbone, codes, reference)
    best_error = initial_error
    reached = initial_error <= config.threshold
    n_tau = 0 if reached else config.deployment_steps
    trajectory: list[dict[str, object]] = [{"step": 0, "rel_l2": initial_error}]

    for step in range(1, config.deployment_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        components = _physics_components(backbone, codes, task, _sample_batch(config, device))
        total = legacy_cdr_deploy_objective(
            components.residual,
            components.initial,
            components.periodic_value,
        )
        total.backward()
        optimizer.step()
        if step % config.deployment_report_every == 0 or step == config.deployment_steps:
            error = _evaluate_relative_l2(backbone, codes, reference)
            trajectory.append({"step": step, "rel_l2": error})
            best_error = min(best_error, error)
            if not reached and error <= config.threshold:
                reached = True
                n_tau = step

    return {
        "task": _task_record(task, group),
        "deployment_mode": mode,
        "metrics": {
            "init_rel_l2": initial_error,
            "best_rel_l2": best_error,
            "n_tau": n_tau,
            "reached": reached,
            "hit": best_error <= config.threshold,
            "threshold": config.threshold,
            "threshold_operator": "inclusive_le",
        },
        "trajectory": trajectory,
    }


def _rng_digest() -> dict[str, object]:
    """Return non-restorable hashes proving which streams ended a run."""

    cpu_state = torch.get_rng_state().cpu().numpy().tobytes()
    cuda_hashes: list[str] = []
    if torch.cuda.is_available():
        cuda_hashes = [
            hashlib.sha256(state.cpu().numpy().tobytes()).hexdigest()
            for state in torch.cuda.get_rng_state_all()
        ]
    numpy_legacy = np.random.get_state()
    numpy_payload = (
        numpy_legacy[0].encode(),
        numpy_legacy[1].tobytes(),
        str(numpy_legacy[2:]).encode(),
    )
    numpy_digest = hashlib.sha256(b"".join(numpy_payload)).hexdigest()
    return {
        "torch_cpu_sha256": hashlib.sha256(cpu_state).hexdigest(),
        "torch_cuda_sha256": cuda_hashes,
        "numpy_legacy_sha256": numpy_digest,
    }


def run_legacy_cdr_meta_unit(
    config: LegacyCDRMetaExperimentConfig,
    arm: LegacyCDRArm,
    training_seed: int,
    output_path: Path,
    *,
    reference_callback: ReferenceCallback | None = None,
) -> dict[str, object]:
    """Execute one complete recovered CDR arm/seed unit and atomically save it.

    References are prepared before seeding.  Then the function seeds PyTorch's
    global stream and NumPy's legacy global stream once, constructs the backbone
    before the encoder, creates ``default_rng(S)`` for tasks, and never reseeds.
    Meta-training and every deployment therefore consume one continuous global
    PyTorch stream.  No partial result or resume checkpoint is produced.
    """

    if not isinstance(config, LegacyCDRMetaExperimentConfig):
        raise TypeError("config must be LegacyCDRMetaExperimentConfig")
    if arm not in _ARMS:
        raise ValueError("arm must be vector, set, or graph")
    if training_seed not in config.seeds_for(arm):
        raise ValueError(f"training seed {training_seed} is not admitted for arm {arm}")
    if not isinstance(output_path, Path):
        raise TypeError("output_path must be pathlib.Path")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing result {output_path}")
    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("configured CUDA device is unavailable")
    if device.type not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"unsupported execution device {device}")

    tasks = _deployment_tasks(config)
    callback = _solve_reference if reference_callback is None else reference_callback
    references, reference_records = _prepare_references(config, tasks, callback)

    # This is the only seed boundary.  It occurs after deterministic references
    # and before any module construction, exactly as the recovered source did.
    torch.manual_seed(training_seed)
    np.random.seed(training_seed)
    backbone = LegacyCDRBackbone(device=device)
    encoder = build_submitted_exact_legacy_cdr_encoder(arm, device=device)
    backbone.validate_execution_state()
    _validate_module_float32(encoder, "legacy CDR encoder")
    task_rng = np.random.default_rng(training_seed)

    meta_trace = _train_meta(
        config,
        arm,
        backbone,
        encoder,
        task_rng,
        device=device,
    )
    deployments: list[dict[str, object]] = []
    for group, task in tasks:
        for mode in config.deployment_modes:
            deployments.append(
                _deploy_one(
                    config,
                    arm,
                    backbone,
                    encoder,
                    task,
                    group,
                    mode,
                    references[task.task_id],
                    device=device,
                )
            )

    normalized_config = config.as_dict()
    is_new_protocol = config.protocol in {
        "in_scope_5_to_2",
        "high_reaction_matched_all_7",
        "high_reaction_5_to_2",
    }
    is_new_rebuttal = config.profile in {
        "new_rebuttal_evidence",
        "new_rebuttal_paper_scale",
    }
    result: dict[str, object] = {
        "result_kind": _RESULT_KIND,
        "status": "complete",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "experiment_name": config.experiment_name,
        "profile": config.profile,
        "scientific_admission": (
            "new_rebuttal_evidence"
            if is_new_rebuttal
            else "reviewer_ten_seed_extension"
            if config.profile == "reviewer_ten_seed_extension"
            else "fresh_seed_replication"
            if config.paper_admissible
            else "implementation_only"
        ),
        "submitted_artifact": config.profile == "submitted_fresh_seed",
        "evidence_lineage": "configured_protocol" if is_new_protocol else "recovered_protocol",
        "bitwise_historical_replay": False,
        "arm": arm,
        "training_seed": training_seed,
        "protocol": config.protocol,
        "config": normalized_config,
        "config_sha256": _canonical_hash(normalized_config),
        "source_contract": {
            "seed_application": "torch.manual_seed(S), np.random.seed(S), then backbone, encoder",
            "task_stream": "np.random.default_rng(S)",
            "collocation_stream": "continuing global PyTorch execution-device stream",
            "cross_arm_pairing": (
                "training seed IDs and NumPy task draws are shared; PyTorch collocation "
                "draws are not pointwise paired after architecture-specific construction"
            ),
            "deployment_reseed": False,
            "deployment_traversal": config.deployment_traversal,
            "deployment_traversal_provenance": config.deployment_traversal_provenance,
            "meta_training_structures": (
                [structure.value for structure in IN_SCOPE_TRAIN_STRUCTURES]
                if config.protocol in {"in_scope_5_to_2", "high_reaction_5_to_2"}
                else [
                    structure.value
                    for structure in (*IN_SCOPE_TRAIN_STRUCTURES, *IN_SCOPE_HELD_STRUCTURES)
                ]
                if config.protocol == "high_reaction_matched_all_7"
                else "recovered_protocol_specific_registry"
            ),
            "primary_result_group": (
                "held_structure_reliable_range"
                if config.protocol == "in_scope_5_to_2"
                else "held_structure_high_reaction"
                if is_new_rebuttal
                else None
            ),
            "cross_tier_pooling_forbidden": is_new_rebuttal,
            "matched_pairing": (
                None if config.matched_pairing is None else dict(config.matched_pairing)
            ),
            "held_collocation_batches_consumed_without_loss_per_meta_step": (
                len(IN_SCOPE_HELD_STRUCTURES) if config.protocol == "high_reaction_5_to_2" else 0
            ),
            "resume_policy": config.resume_policy,
            "forbidden_metric_fields": ["final", "best_step"],
        },
        "environment": _environment_record(config.device),
        "reference_records": reference_records,
        "meta_trace": meta_trace,
        "deployments": deployments,
        "terminal_rng_digests": _rng_digest(),
    }
    _atomic_create_json(output_path, result)
    return result


def _numeric_summary(values: Sequence[float]) -> dict[str, object]:
    """Return mean and both explicit SD conventions for a finite sample."""

    if not values or any(not isfinite(value) for value in values):
        raise ValueError("summary values must be a non-empty finite sequence")
    return {
        "mean": statistics.fmean(values),
        "population_standard_deviation": statistics.pstdev(values),
        "sample_standard_deviation": statistics.stdev(values) if len(values) > 1 else None,
        "n": len(values),
    }


def _median(values: Sequence[int]) -> float | None:
    """Return a float median or ``None`` for no target-reaching rows."""

    return None if not values else float(statistics.median(values))


def _validate_completed_result(value: Mapping[str, object]) -> None:
    """Reject partial, malformed, or metric-incompatible unit ledgers."""

    if value.get("result_kind") != _RESULT_KIND or value.get("status") != "complete":
        raise ValueError("reducers accept only complete legacy CDR unit results")
    if value.get("arm") not in _ARMS:
        raise ValueError("result contains an invalid legacy CDR arm")
    if isinstance(value.get("training_seed"), bool) or not isinstance(
        value.get("training_seed"), int
    ):
        raise TypeError("result training_seed must be an integer")
    deployments = value.get("deployments")
    if not isinstance(deployments, list) or not deployments:
        raise ValueError("complete result must contain deployment rows")
    row_identities: set[tuple[str, str]] = set()
    for row in deployments:
        if not isinstance(row, Mapping):
            raise TypeError("deployment row must be a JSON object")
        metrics = row.get("metrics")
        if not isinstance(metrics, Mapping):
            raise TypeError("deployment metrics must be a JSON object")
        if "final" in metrics or "best_step" in metrics:
            raise ValueError("legacy CDR metrics must not fabricate final or best_step")
        required = {"init_rel_l2", "best_rel_l2", "n_tau", "reached", "hit", "threshold"}
        if not required <= set(metrics):
            raise ValueError("deployment metrics are incomplete")
        reached = metrics["reached"]
        hit = metrics["hit"]
        if not isinstance(reached, bool) or not isinstance(hit, bool) or reached != hit:
            raise ValueError("inclusive hit and reached flags must be aligned")
        threshold = _number(metrics["threshold"], "deployment threshold", positive=True)
        best = _number(metrics["best_rel_l2"], "deployment best_rel_l2")
        if hit != (best <= threshold):
            raise ValueError("hit must equal the inclusive best_rel_l2 <= threshold test")
        n_tau = metrics["n_tau"]
        if isinstance(n_tau, bool) or not isinstance(n_tau, int) or n_tau < 0:
            raise ValueError("n_tau must be a non-negative integer")
        task = row.get("task")
        mode = row.get("deployment_mode")
        if not isinstance(task, Mapping) or not isinstance(task.get("task_id"), str):
            raise TypeError("deployment task must contain a string task_id")
        if mode not in _MODES:
            raise ValueError("deployment mode is invalid")
        row_identity = (cast(str, task["task_id"]), cast(str, mode))
        if row_identity in row_identities:
            raise ValueError(f"duplicate deployment row {row_identity}")
        row_identities.add(row_identity)


def summarize_legacy_cdr_meta_results(
    results: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Build headline, pooled-appendix, and reach-only summaries.

    Headline rows first average tasks within each training seed, then report the
    mean and an explicit SD across independent seeds.  Recovered cohorts retain
    population SD; new ten-seed rebuttal cohorts default to sample SD. Appendix rows pool all
    task-by-seed observations and expose both population and sample SD under
    distinct names because the retained in-scope A06 renderer used sample SD
    while the other recovered appendix tables used population SD.  ``n_tau`` is
    summarized only among reaching deployments and is always paired with its
    reach fraction.  All hit tests are inclusive at ``0.1``.
    """

    if not isinstance(results, Sequence) or isinstance(results, str | bytes) or not results:
        raise ValueError("results must be a non-empty sequence")
    normalized = []
    identities: set[tuple[str, int]] = set()
    protocols: set[str] = set()
    profiles: set[str] = set()
    config_hashes: set[str] = set()
    expected_rows: set[tuple[str, str]] | None = None
    for result in results:
        if not isinstance(result, Mapping):
            raise TypeError("each result must be a JSON object")
        _validate_completed_result(result)
        arm = cast(str, result["arm"])
        seed = cast(int, result["training_seed"])
        identity = (arm, seed)
        if identity in identities:
            raise ValueError(f"duplicate completed unit for arm/seed {identity}")
        identities.add(identity)
        protocols.add(cast(str, result["protocol"]))
        profile = result.get("profile")
        if profile is not None:
            if not isinstance(profile, str):
                raise TypeError("result profile must be a string when present")
            profiles.add(profile)
        config_hashes.add(cast(str, result["config_sha256"]))
        deployments = cast(list[Mapping[str, object]], result["deployments"])
        observed_rows = {
            (
                cast(str, cast(Mapping[str, object], row["task"])["task_id"]),
                cast(str, row["deployment_mode"]),
            )
            for row in deployments
        }
        if expected_rows is None:
            expected_rows = observed_rows
        elif observed_rows != expected_rows:
            raise ValueError("completed unit ledgers have unbalanced deployment rows")
        normalized.append(result)
    if len(protocols) != 1:
        raise ValueError("cannot aggregate different CDR protocols")
    if "new_rebuttal_evidence" in profiles:
        if profiles != {"new_rebuttal_evidence"}:
            raise ValueError("cannot mix new rebuttal evidence with another result profile")
        expected_identities = {(arm, seed) for arm in _ARMS for seed in range(10)}
        if identities != expected_identities:
            missing = sorted(expected_identities - identities)
            extra = sorted(identities - expected_identities)
            raise ValueError(
                "new rebuttal summaries require all 30 declared arm-by-seed units; "
                f"missing={missing}, extra={extra}"
            )

    # Config hashes differ when configs enumerate unequal arm seed registries
    # only if a caller edited a unit file. Canonical cohort files should agree.
    if len(config_hashes) != 1:
        raise ValueError("cannot aggregate results from different configurations")
    protocol = next(iter(protocols))
    is_new_tiered_protocol = protocol in {
        "in_scope_5_to_2",
        "high_reaction_matched_all_7",
        "high_reaction_5_to_2",
    }

    grouped_rows: dict[tuple[str, str, str], list[tuple[int, Mapping[str, object]]]] = defaultdict(
        list
    )
    for result in normalized:
        arm = cast(str, result["arm"])
        seed = cast(int, result["training_seed"])
        deployments = cast(list[Mapping[str, object]], result["deployments"])
        for row in deployments:
            task = cast(Mapping[str, object], row["task"])
            mode = cast(str, row["deployment_mode"])
            tier_and_structure = (
                cast(str, task["group"]),
                f"structure:{task['structure']}",
            )
            labels = tier_and_structure if is_new_tiered_protocol else ("all", *tier_and_structure)
            for label in labels:
                grouped_rows[(arm, mode, label)].append((seed, row))

    headline: list[dict[str, object]] = []
    appendix: list[dict[str, object]] = []
    reach_only: list[dict[str, object]] = []
    for (arm, mode, group), rows in sorted(grouped_rows.items()):
        by_seed: dict[int, list[Mapping[str, object]]] = defaultdict(list)
        for seed, row in rows:
            by_seed[seed].append(row)
        seed_summaries: dict[str, dict[str, float]] = {}
        for seed, seed_rows in sorted(by_seed.items()):
            seed_summaries[str(seed)] = {
                metric: statistics.fmean(
                    float(cast(Mapping[str, object], row["metrics"])[metric]) for row in seed_rows
                )
                for metric in ("init_rel_l2", "best_rel_l2", "hit")
            }
        headline.append(
            {
                "arm": arm,
                "deployment_mode": mode,
                "group": group,
                "seed_task_means": seed_summaries,
                "init_rel_l2": _numeric_summary(
                    [summary["init_rel_l2"] for summary in seed_summaries.values()]
                ),
                "best_rel_l2": _numeric_summary(
                    [summary["best_rel_l2"] for summary in seed_summaries.values()]
                ),
                "hit": _numeric_summary([summary["hit"] for summary in seed_summaries.values()]),
                "uncertainty_unit": "independent_training_seed",
                "standard_deviation_default": (
                    "sample" if is_new_tiered_protocol else "population"
                ),
            }
        )

        pooled_metrics: dict[str, dict[str, object]] = {}
        for metric in ("init_rel_l2", "best_rel_l2", "hit"):
            values = [float(cast(Mapping[str, object], row["metrics"])[metric]) for _, row in rows]
            pooled_metrics[metric] = _numeric_summary(values)
        appendix.append(
            {
                "arm": arm,
                "deployment_mode": mode,
                "group": group,
                **pooled_metrics,
                "observation_unit": "task_by_training_seed",
                "historical_sd_note": (
                    "new matched evidence stores population and sample SD under explicit names"
                    if is_new_tiered_protocol
                    else "A06 in-scope best-error rendering used sample SD; other recovered "
                    "appendix uncertainty rows use population SD"
                ),
            }
        )

        reached_values = [
            int(cast(Mapping[str, object], row["metrics"])["n_tau"])
            for _, row in rows
            if cast(Mapping[str, object], row["metrics"])["reached"] is True
        ]
        reach_only.append(
            {
                "arm": arm,
                "deployment_mode": mode,
                "group": group,
                "median_n_tau_among_reachers": _median(reached_values),
                "reached": len(reached_values),
                "total": len(rows),
                "reach_fraction": len(reached_values) / len(rows),
                "nonreach_n_tau_policy": "stored_at_deployment_budget_excluded_from_median",
            }
        )

    primary_headline = (
        [
            row
            for row in headline
            if row["group"]
            == (
                "held_structure_reliable_range"
                if protocol == "in_scope_5_to_2"
                else "held_structure_high_reaction"
            )
        ]
        if is_new_tiered_protocol
        else headline
    )
    return {
        "summary_kind": _SUMMARY_KIND,
        "status": "complete",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "protocol": protocol,
        "unit_count": len(normalized),
        "unit_identities": [
            {"arm": arm, "training_seed": seed} for arm, seed in sorted(identities)
        ],
        "headline_hierarchical": headline,
        "primary_headline": primary_headline,
        "appendix_pooled": appendix,
        "n_tau_reach_only": reach_only,
        "metric_contract": {
            "hit_operator": "inclusive_le",
            "threshold": 0.1,
            "forbidden_fields": ["final", "best_step"],
            "primary_group": (
                "held_structure_reliable_range"
                if protocol == "in_scope_5_to_2"
                else "held_structure_high_reaction"
                if is_new_tiered_protocol
                else "all"
            ),
            "cross_tier_pooling_forbidden": is_new_tiered_protocol,
            "ten_seed_reporting_gate_satisfied": profiles == {"new_rebuttal_evidence"},
        },
    }


def load_and_summarize_legacy_cdr_meta_results(
    input_paths: Sequence[Path],
    output_path: Path,
) -> dict[str, object]:
    """Load complete unit JSONs, summarize them, and atomically create output."""

    if not input_paths:
        raise ValueError("input_paths must be non-empty")
    values: list[Mapping[str, object]] = []
    for path in input_paths:
        if not isinstance(path, Path):
            raise TypeError("every input path must be pathlib.Path")
        raw = json.loads(path.read_text(encoding="utf-8"))
        values.append(_mapping(raw, f"result {path}"))
    summary = summarize_legacy_cdr_meta_results(values)
    _atomic_create_json(output_path, summary)
    return summary


def _canonical_hash(value: object) -> str:
    """Return SHA-256 of canonical JSON bytes."""

    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _environment_record(device: str) -> dict[str, object]:
    """Capture runtime versions without claiming historical equality."""

    return {
        "python_version": sys.version,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "scipy_version": _package_version("scipy"),
        "requested_device": device,
        "resolved_cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
        "torch_num_threads": torch.get_num_threads(),
        "git_commit": _git_commit(Path(__file__).resolve().parents[2]),
        "historical_versions_recovered": False,
    }


def _package_version(name: str) -> str | None:
    """Return one installed package version or ``None``."""

    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_commit(directory: Path) -> str | None:
    """Read the enclosing Git commit without requiring a clean worktree."""

    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=directory,
            check=True,
            capture_output=True,
            text=True,
            timeout=3,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _atomic_create_json(path: Path, value: Mapping[str, object]) -> None:
    """Atomically create a JSON result while refusing any existing target.

    The temporary file lives beside the target and is hard-linked into place.
    The link operation is atomic and fails if another process created the target.
    Thus an interruption before completion leaves no authoritative result.
    """

    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing result {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}-{id(value)}")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise FileExistsError(f"Refusing to overwrite existing result {path}") from exc
        directory_descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        if temporary.exists():
            temporary.unlink()
