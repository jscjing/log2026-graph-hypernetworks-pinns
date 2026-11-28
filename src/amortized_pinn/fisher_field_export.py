"""Deterministic field replay for the Fisher--KPP H1 illustration.

The saved evidence records contain scalar trajectories without model checkpoints.
This module replays one completed arm for H1 and training seed 101, captures its
earliest reported overall oracle-best checkpoint, and exports the reference,
prediction, and pointwise absolute error.

The input records remain unchanged. Arrays use axis order ``[time, space, field]``
with field order ``(u, v)`` and float64 storage. Space and time are nondimensional."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch
from numpy.typing import NDArray

from .fisher_experiments import (
    CLEAN_ROOM_FISHER_PROTOCOL_ID,
    FisherExperimentConfig,
    PreparedFisherReference,
    _canonical_hash,
    _code_record,
    _descriptor_kind,
    _dynamic_held_task,
    _history_dict,
    _meta_train_bundle,
    _optimization,
    _reference_evaluator,
    _torch_dtype,
    _torch_runtime,
    _validate_evidence_record_integrity,
    build_fisher_model,
    prepare_fisher_references,
)
from .fisher_protocols import (
    held_two_way_fisher_instances,
    make_fisher_hard_initial_transform,
    make_fisher_task,
)
from .metrics import fieldwise_relative_l2
from .replication import derive_seed
from .sampling import sample_xt_physics_batch
from .training import DeploymentCheckpoint, deploy, encode_descriptor

FloatArray = NDArray[np.float64]
ReplayArm = Literal["graph_m2", "term_set", "graph_m0", "scratch"]

_ALLOWED_ARMS: tuple[ReplayArm, ...] = ("graph_m2", "term_set", "graph_m0", "scratch")
_LOCKED_TRAINING_SEED = 101
_LOCKED_TASK_INDEX = 1
_LOGICAL_ARRAY_SCHEMA = "fisher-field-replay-arrays-v1"


@dataclass(frozen=True, slots=True)
class FisherFieldArtifact:
    """One provenance-bound replayed field artifact.

    ``x`` has shape ``[256]``, ``t`` has shape ``[101]``, and the remaining
    arrays have shape ``[101,256,2]`` in ``(u,v)`` field order.  The prediction
    is evaluated at the arm's earliest 100-step-grid checkpoint attaining its
    recorded overall oracle-best equal-weight fieldwise relative-L2 error.
    """

    x: FloatArray
    t: FloatArray
    reference: FloatArray
    prediction: FloatArray
    absolute_error: FloatArray
    manifest: dict[str, object]

    def __post_init__(self) -> None:
        if self.x.shape != (256,) or self.t.shape != (101,):
            raise ValueError("Locked Fisher field axes must have shapes [256] and [101]")
        expected = (101, 256, 2)
        for name, value in (
            ("reference", self.reference),
            ("prediction", self.prediction),
            ("absolute_error", self.absolute_error),
        ):
            if value.shape != expected:
                raise ValueError(f"{name} must have shape {expected}")
        for name, value in (
            ("x", self.x),
            ("t", self.t),
            ("reference", self.reference),
            ("prediction", self.prediction),
            ("absolute_error", self.absolute_error),
        ):
            if value.dtype != np.float64:
                raise TypeError(f"{name} must have dtype float64")
            if not np.isfinite(value).all():
                raise FloatingPointError(f"{name} contains NaN or Inf")
        if not np.array_equal(self.absolute_error, np.abs(self.prediction - self.reference)):
            raise ValueError("absolute_error is not exactly abs(prediction-reference)")


def _mapping(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a JSON object")
    return cast(dict[str, Any], value)


def _sequence(value: object, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise TypeError(f"{name} must be a JSON array")
    return cast(list[Any], value)


def _load_record(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    return _mapping(value, "record")


def _cache_miss(*_args: object, **_kwargs: object) -> Any:
    raise FileNotFoundError("Locked field replay refuses to solve a missing reference cache")


def _evaluate_fields(
    prepared: PreparedFisherReference,
    config: FisherExperimentConfig,
    backbone: torch.nn.Module,
    codes: torch.Tensor,
    *,
    dtype: torch.dtype,
) -> FloatArray:
    """Evaluate one checkpoint on the exact endpoint-excluded reference grid."""

    reference = prepared.solution
    space = np.tile(reference.x, reference.t.size)
    times = np.repeat(reference.t, reference.x.size)
    coordinates = torch.as_tensor(
        np.stack((space, times), axis=1),
        dtype=dtype,
        device="cpu",
    )
    transform = make_fisher_hard_initial_transform()
    chunks: list[FloatArray] = []
    backbone.eval()
    with torch.no_grad():
        for start in range(0, coordinates.shape[0], config.evaluation_batch_size):
            batch = coordinates[start : start + config.evaluation_batch_size]
            values = transform(backbone(batch, codes), batch)
            if values.shape[1] != 2 or not torch.isfinite(values).all().item():
                raise FloatingPointError("Replayed field prediction is malformed or non-finite")
            chunks.append(values.detach().cpu().double().numpy())
    prediction = np.concatenate(chunks, axis=0).reshape(reference.fields.shape)
    return np.asarray(prediction, dtype=np.float64)


def _logical_array_sha256(arrays: dict[str, FloatArray]) -> str:
    """Hash array names, shapes, and canonical little-endian C-order values."""

    digest = hashlib.sha256(_LOGICAL_ARRAY_SCHEMA.encode("ascii"))
    for name in sorted(arrays):
        array = np.ascontiguousarray(arrays[name], dtype="<f8")
        digest.update(name.encode("ascii"))
        digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _compare_history(actual: object, expected: object, name: str) -> str:
    actual_hash = _canonical_hash(actual)
    expected_hash = _canonical_hash(expected)
    if actual_hash != expected_hash:
        raise RuntimeError(f"{name} replay differs from the admitted raw record")
    return actual_hash


def replay_locked_fisher_fields(
    record_path: Path,
    reference_cache_directory: Path,
) -> FisherFieldArtifact:
    """Replay one locked arm and return its H1/seed-101 oracle field arrays.

    Parameters
    ----------
    record_path:
        Complete admitted evidence JSON for one of ``graph_m2``, ``term_set``,
        ``graph_m0``, or ``scratch`` at independent training seed 101.
    reference_cache_directory:
        Existing directory containing all eight admitted fine/coarse reference
        caches.  A missing cache is a hard failure; this routine never invokes
        the numerical reference solver.

    Returns
    -------
    FisherFieldArtifact
        Replayed arrays and a manifest binding the source record, checkpoint,
        exact histories, sampling tapes, code cohort, and logical array bytes.

    Side effects
    ------------
    Performs a deterministic full meta-training/deployment replay in memory.
    It does not modify the evidence record or cache directory.
    """

    record_path = record_path.resolve()
    reference_cache_directory = reference_cache_directory.resolve()
    if not record_path.is_file():
        raise FileNotFoundError(record_path)
    if not reference_cache_directory.is_dir():
        raise NotADirectoryError(reference_cache_directory)
    record = _load_record(record_path)
    if record.get("status") != "complete":
        raise ValueError("Field replay requires a complete admitted evidence record")
    arm = record.get("arm")
    if arm not in _ALLOWED_ARMS:
        raise ValueError(f"Field replay arm must be one of {_ALLOWED_ARMS}")
    replay_arm = cast(ReplayArm, arm)
    if record.get("training_seed") != _LOCKED_TRAINING_SEED:
        raise ValueError("The frozen representative field uses training seed 101")
    config = FisherExperimentConfig.from_mapping(_mapping(record.get("config"), "record.config"))
    if config.profile != "evidence" or config.protocol_id != CLEAN_ROOM_FISHER_PROTOCOL_ID:
        raise ValueError("Field replay requires the locked evidence profile")
    task_ids = tuple(task.task_id for task in held_two_way_fisher_instances())
    recorded_code_sha = _validate_evidence_record_integrity(record, config, task_ids)
    current_code = _code_record()
    if current_code.get("sha256") != recorded_code_sha:
        raise RuntimeError("Current evidence-core files differ from the recorded code cohort")
    if current_code.get("files") != _mapping(record.get("code"), "record.code").get("files"):
        raise RuntimeError("Current evidence-core per-file hashes differ from the raw record")

    deployments = _sequence(record.get("deployments"), "record.deployments")
    recorded_deployment = _mapping(deployments[_LOCKED_TASK_INDEX - 1], "record.deployment.H1")
    recorded_metrics = _mapping(recorded_deployment.get("metrics"), "record.metrics.H1")
    target_step = recorded_metrics.get("best_step")
    if not isinstance(target_step, int) or target_step <= 0:
        raise ValueError("Locked H1 oracle-best checkpoint must be a positive reported step")
    if target_step % config.deployment.report_every != 0:
        raise ValueError("Recorded oracle-best step is not on the configured reporting grid")

    dtype = _torch_dtype(config.dtype)
    with _torch_runtime(config):
        references = prepare_fisher_references(
            config,
            reference_cache_directory,
            reference_callback=_cache_miss,
        )
        prepared = references[_LOCKED_TASK_INDEX - 1]
        if prepared.task.task_id != recorded_deployment.get("task_id"):
            raise RuntimeError("Prepared H1 task does not match the evidence record")
        recorded_reference = _mapping(recorded_deployment.get("reference"), "record.reference.H1")
        if prepared.solution.solution_sha256 != recorded_reference.get("solution_sha256"):
            raise RuntimeError("Prepared H1 solution hash differs from the evidence record")
        if prepared.cache_sha256 != recorded_reference.get("cache_sha256"):
            raise RuntimeError("Prepared H1 logical cache hash differs from the evidence record")

        bundle = build_fisher_model(
            config,
            replay_arm,
            _LOCKED_TRAINING_SEED,
            dtype=dtype,
            device="cpu",
        )
        if bundle.model_seed != record.get("model_seed"):
            raise RuntimeError("Replayed model seed differs from the evidence record")
        if bundle.parameter_report != record.get("parameter_report"):
            raise RuntimeError("Replayed parameter report differs from the evidence record")
        meta_history, meta_streams = _meta_train_bundle(
            bundle,
            config,
            _LOCKED_TRAINING_SEED,
            dtype=dtype,
        )
        recorded_meta = _mapping(record.get("meta_training"), "record.meta_training")
        if meta_streams != recorded_meta.get("streams"):
            raise RuntimeError("Replayed meta-training tapes differ from the evidence record")
        meta_history_hash = _compare_history(
            _history_dict(meta_history),
            recorded_meta.get("history"),
            "Meta-training history",
        )

        tape_hashes: list[str] = []
        if replay_arm == "scratch":
            backbone = bundle.backbone
            initial_codes = torch.full(
                (2, config.model.hidden_layers, config.model.backbone_width),
                config.model.scratch_code_initial_value,
                dtype=dtype,
                device="cpu",
            )
            descriptor_name = "graph"
        else:
            if bundle.descriptor_model is None:
                raise RuntimeError("Descriptor replay is missing its encoder")
            backbone = bundle.backbone
            descriptor_name = _descriptor_kind(replay_arm)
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
        deployment_seed = derive_seed(
            _LOCKED_TRAINING_SEED,
            "fisher-clean-room",
            "deployment-stream",
            prepared.task.task_id,
        )
        if deployment_seed != recorded_deployment.get("deployment_seed"):
            raise RuntimeError("Derived H1 deployment seed differs from the evidence record")
        selected_checkpoint: DeploymentCheckpoint | None = None

        def retain_target(checkpoint: DeploymentCheckpoint) -> None:
            nonlocal selected_checkpoint
            if checkpoint.steps_completed == target_step:
                if selected_checkpoint is not None:
                    raise RuntimeError("Oracle checkpoint was emitted more than once")
                selected_checkpoint = checkpoint

        result = deploy(
            backbone,
            initial_codes,
            physics_task,
            _optimization(config.deployment, seed=deployment_seed),
            mode="full",
            evaluator=_reference_evaluator(prepared, config, dtype=dtype),
            checkpoint_every=config.deployment.report_every,
            checkpoint_callback=retain_target,
        )
        if selected_checkpoint is None:
            raise RuntimeError("Replay did not emit the recorded oracle-best checkpoint")
        deployment_history_hash = _compare_history(
            _history_dict(result.history),
            recorded_deployment.get("history"),
            "Deployment history",
        )
        tape_sha = _canonical_hash(tape_hashes)
        if tape_sha != recorded_deployment.get("collocation_tape_sha256"):
            raise RuntimeError("Replayed H1 collocation tape differs from the evidence record")
        if len(tape_hashes) != recorded_deployment.get("collocation_batches_hashed"):
            raise RuntimeError("Replayed H1 collocation-batch count differs from the record")

        checkpoint_backbone = copy.deepcopy(result.backbone)
        checkpoint_backbone.load_state_dict(selected_checkpoint.backbone_state)
        checkpoint_codes = selected_checkpoint.codes.detach().clone()
        prediction = _evaluate_fields(
            prepared,
            config,
            checkpoint_backbone,
            checkpoint_codes,
            dtype=dtype,
        )

    reference = np.asarray(prepared.solution.fields, dtype=np.float64)
    absolute_error = np.asarray(np.abs(prediction - reference), dtype=np.float64)
    metric = fieldwise_relative_l2(prediction, reference, field_axis=-1)
    target_row = next(
        (
            row
            for row in _sequence(recorded_metrics.get("trajectory"), "record.metrics.trajectory")
            if _mapping(row, "trajectory row").get("step") == target_step
        ),
        None,
    )
    if target_row is None:
        raise RuntimeError("Recorded trajectory does not contain its oracle-best checkpoint")
    expected_mean = float(_mapping(target_row, "target trajectory row")["relative_l2"])
    expected_u = float(_mapping(target_row, "target trajectory row")["u_relative_l2"])
    expected_v = float(_mapping(target_row, "target trajectory row")["v_relative_l2"])
    for name, actual, expected in (
        ("mean", metric.mean, expected_mean),
        ("u", metric.per_field[0], expected_u),
        ("v", metric.per_field[1], expected_v),
    ):
        if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1.0e-12):
            raise RuntimeError(
                f"Replayed {name} checkpoint metric {actual} differs from recorded {expected}"
            )

    arrays = {
        "x": np.asarray(prepared.solution.x, dtype=np.float64),
        "t": np.asarray(prepared.solution.t, dtype=np.float64),
        "reference": reference,
        "prediction": prediction,
        "absolute_error": absolute_error,
    }
    array_hash = _logical_array_sha256(arrays)
    manifest: dict[str, object] = {
        "schema_version": 1,
        "kind": "fisher_clean_room_field_replay",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "protocol_id": config.protocol_id,
        "selection_rule": (
            "predeclared H1 at training seed 101; earliest reported checkpoint "
            "attaining this arm's recorded overall oracle-best error"
        ),
        "arm": replay_arm,
        "training_seed": _LOCKED_TRAINING_SEED,
        "task_index": _LOCKED_TASK_INDEX,
        "task_id": prepared.task.task_id,
        "checkpoint_step": target_step,
        "checkpoint_is_reference_selected": True,
        "metrics": {
            "equal_weight_fieldwise_relative_l2": metric.mean,
            "u_relative_l2": metric.per_field[0],
            "v_relative_l2": metric.per_field[1],
        },
        "source": {
            "record_path": str(record_path),
            "result_sha256": record["result_sha256"],
            "config_sha256": record["config_sha256"],
            "code_sha256": recorded_code_sha,
            "reference_bank_sha256": record["reference_bank_sha256"],
            "reference_solution_sha256": prepared.solution.solution_sha256,
            "reference_cache_sha256": prepared.cache_sha256,
        },
        "replay_validation": {
            "meta_history_sha256": meta_history_hash,
            "meta_streams": meta_streams,
            "deployment_history_sha256": deployment_history_hash,
            "deployment_seed": deployment_seed,
            "deployment_collocation_tape_sha256": tape_sha,
            "deployment_batches_hashed": len(tape_hashes),
            "full_history_exact": True,
        },
        "arrays": {
            "axis_order": ["time", "space", "field"],
            "field_order": ["u", "v"],
            "dtype": "float64",
            "shapes": {
                "x": list(arrays["x"].shape),
                "t": list(arrays["t"].shape),
                "reference": list(reference.shape),
                "prediction": list(prediction.shape),
                "absolute_error": list(absolute_error.shape),
            },
            "logical_sha256": array_hash,
        },
    }
    return FisherFieldArtifact(
        x=arrays["x"],
        t=arrays["t"],
        reference=reference,
        prediction=prediction,
        absolute_error=absolute_error,
        manifest=manifest,
    )


def write_fisher_field_artifact(
    artifact: FisherFieldArtifact,
    output_prefix: Path,
) -> tuple[Path, Path]:
    """Atomically create one compressed array file and its JSON manifest.

    Existing targets are never overwritten.  ``output_prefix`` receives
    ``.npz`` and ``.json`` suffixes.  The manifest stores the physical NPZ hash
    in addition to the canonical logical array hash.
    """

    if not isinstance(artifact, FisherFieldArtifact):
        raise TypeError("artifact must be a FisherFieldArtifact")
    prefix = output_prefix.resolve()
    npz_path = prefix.with_suffix(".npz")
    manifest_path = prefix.with_suffix(".json")
    if npz_path.exists() or manifest_path.exists():
        raise FileExistsError(f"Refusing to overwrite field artifact at prefix {prefix}")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    temporary_npz = npz_path.with_name(f".{npz_path.name}.tmp-{os.getpid()}")
    temporary_json = manifest_path.with_name(f".{manifest_path.name}.tmp-{os.getpid()}")
    manifest = copy.deepcopy(artifact.manifest)
    try:
        with temporary_npz.open("xb") as stream:
            np.savez_compressed(
                stream,
                x=artifact.x,
                t=artifact.t,
                reference=artifact.reference,
                prediction=artifact.prediction,
                absolute_error=artifact.absolute_error,
            )
            stream.flush()
            os.fsync(stream.fileno())
        manifest["npz_sha256"] = _file_sha256(temporary_npz)
        manifest["npz_filename"] = npz_path.name
        with temporary_json.open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary_npz, npz_path)
        try:
            os.link(temporary_json, manifest_path)
        except Exception:
            npz_path.unlink(missing_ok=True)
            raise
    except FileExistsError:
        raise FileExistsError(f"Refusing to overwrite field artifact at prefix {prefix}") from None
    finally:
        temporary_npz.unlink(missing_ok=True)
        temporary_json.unlink(missing_ok=True)
    return npz_path, manifest_path


def load_fisher_field_artifact(
    manifest_path: Path,
) -> FisherFieldArtifact:
    """Load and fully validate one derived field artifact and its NPZ arrays."""

    manifest_path = manifest_path.resolve()
    with manifest_path.open("r", encoding="utf-8") as stream:
        manifest = _mapping(json.load(stream), "manifest")
    npz_filename = manifest.get("npz_filename")
    if not isinstance(npz_filename, str) or Path(npz_filename).name != npz_filename:
        raise ValueError("Manifest npz_filename must be one local filename")
    npz_path = manifest_path.with_name(npz_filename)
    if _file_sha256(npz_path) != manifest.get("npz_sha256"):
        raise ValueError("Field artifact NPZ physical hash mismatch")
    with np.load(npz_path, allow_pickle=False) as value:
        arrays = {
            name: np.asarray(value[name], dtype=np.float64)
            for name in ("x", "t", "reference", "prediction", "absolute_error")
        }
    logical = _logical_array_sha256(arrays)
    arrays_manifest = _mapping(manifest.get("arrays"), "manifest.arrays")
    if logical != arrays_manifest.get("logical_sha256"):
        raise ValueError("Field artifact logical array hash mismatch")
    return FisherFieldArtifact(
        x=arrays["x"],
        t=arrays["t"],
        reference=arrays["reference"],
        prediction=arrays["prediction"],
        absolute_error=arrays["absolute_error"],
        manifest=manifest,
    )
