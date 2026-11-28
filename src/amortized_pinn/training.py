"""Physics-only meta-training and deployment with deterministic failure checks."""

from __future__ import annotations

import copy
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import torch
from torch import Tensor, nn

from .backbone import SharedFactorizedPINN
from .descriptors import OperatorGraphData, TermSetData
from .encoders import (
    CoefficientVectorEncoder,
    DescriptorEncoder,
    OperatorGraphEncoder,
    TermSetEncoder,
)
from .ir import PDESpec
from .physics import (
    InitialTarget,
    LossWeights,
    PhysicsBatch,
    PhysicsLoss,
    PredictionTransform,
    ResidualEvaluator,
    evaluate_residuals,
    identity_prediction,
    physics_loss,
)
from .sampling import make_cpu_generator

Descriptor = Tensor | TermSetData | OperatorGraphData
BatchSampler = Callable[[torch.Generator], PhysicsBatch]
GroupedTaskSampler = Callable[[int, torch.Generator], Mapping[str, "PhysicsTask"]]
GroupedCheckpointCallback = Callable[["GroupedMetaCheckpoint"], None]
ModelEvaluator = Callable[[SharedFactorizedPINN, Tensor], Mapping[str, float]]
DeploymentCheckpointCallback = Callable[["DeploymentCheckpoint"], None]

_CHECKPOINT_SCHEMA_VERSION = 2


def _require_run_identity(value: object, name: str) -> str:
    """Return a non-empty generic run identity for checkpoint binding."""

    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _validate_cpu_rng_state(state: object, name: str) -> Tensor:
    """Validate PyTorch's one-dimensional CPU ``uint8`` RNG-state contract."""

    if not isinstance(state, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if state.ndim != 1 or state.numel() == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional tensor")
    if state.dtype != torch.uint8:
        raise TypeError(f"{name} must have dtype torch.uint8")
    if state.device.type != "cpu":
        raise ValueError(f"{name} must reside on CPU")
    return state


def _normalize_cpu_rng_state(state: object, name: str) -> Tensor:
    """Copy an accelerator-mapped RNG byte tensor back to contiguous CPU memory."""

    if not isinstance(state, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if state.ndim != 1 or state.numel() == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional tensor")
    if state.dtype != torch.uint8:
        raise TypeError(f"{name} must have dtype torch.uint8")
    if state.device.type == "meta":
        raise ValueError(f"{name} cannot be restored from a metadata-only tensor")
    try:
        normalized = state.detach().to(device="cpu", copy=True).contiguous()
    except (RuntimeError, TypeError) as exc:
        raise ValueError(f"Could not normalize {name} to CPU") from exc
    return _validate_cpu_rng_state(normalized, name)


@dataclass(frozen=True, slots=True)
class PhysicsTask:
    """One PDE instance and all functions needed for physics-only optimization.

    ``sample_batch`` must use only the passed explicit RNG. ``descriptor`` and the
    residual ``spec`` should be constructed from the same IR instance.
    """

    name: str
    spec: PDESpec
    descriptor: Descriptor
    sample_batch: BatchSampler
    initial_target: InitialTarget | None = None
    prediction_transform: PredictionTransform = identity_prediction
    residual_evaluator: ResidualEvaluator = evaluate_residuals

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("PhysicsTask.name must be non-empty")


@dataclass(frozen=True, slots=True)
class OptimizationConfig:
    """Explicit numerical optimization settings.

    Parameters are dimensionless optimizer controls. ``patience=None`` disables
    early stopping so exactly ``steps`` updates are executed.
    """

    steps: int
    learning_rate: float
    seed: int
    loss_weights: LossWeights = LossWeights()
    gradient_clip_norm: float | None = 10.0
    patience: int | None = None
    min_delta: float = 0.0
    report_every: int = 1

    def __post_init__(self) -> None:
        if self.steps <= 0 or self.learning_rate <= 0.0:
            raise ValueError("steps and learning_rate must be positive")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.gradient_clip_norm is not None and self.gradient_clip_norm <= 0.0:
            raise ValueError("gradient_clip_norm must be positive or None")
        if self.patience is not None and self.patience <= 0:
            raise ValueError("patience must be positive or None")
        if self.min_delta < 0.0 or self.report_every <= 0:
            raise ValueError("min_delta must be non-negative and report_every positive")


@dataclass(slots=True)
class TrainingHistory:
    """Serializable optimization trace and termination information."""

    total: list[float] = field(default_factory=list)
    residual: list[float] = field(default_factory=list)
    initial: list[float] = field(default_factory=list)
    periodic: list[float] = field(default_factory=list)
    orthogonality: list[float] = field(default_factory=list)
    task_names: list[str] = field(default_factory=list)
    task_groups: list[tuple[str, ...]] = field(default_factory=list)
    evaluations: list[dict[str, float | int]] = field(default_factory=list)
    steps_completed: int = 0
    termination: str = "not_started"


@dataclass(slots=True)
class DeploymentResult:
    """Adapted backbone, trainable codes, and the full deployment trace."""

    backbone: SharedFactorizedPINN
    codes: nn.Parameter
    history: TrainingHistory


@dataclass(slots=True)
class GroupedMetaCheckpoint:
    """Complete same-code state for one interrupted grouped meta-training run.

    State dictionaries and RNG tensors are snapshots, not live references.
    ``steps_completed`` counts optimizer updates. ``sampling_generator_state``
    controls both dynamic coefficient/task sampling and any collocation callbacks
    that obey :class:`PhysicsTask`'s explicit-RNG contract.
    """

    group_names: tuple[str, ...]
    steps_completed: int
    backbone_state: dict[str, Any]
    encoder_state: dict[str, Any]
    optimizer_state: dict[str, Any]
    sampling_generator_state: Tensor
    torch_rng_state: Tensor
    cuda_rng_state_all: tuple[Tensor, ...]
    history: TrainingHistory
    best: float
    stale_steps: int

    def __post_init__(self) -> None:
        if not self.group_names or len(set(self.group_names)) != len(self.group_names):
            raise ValueError("Checkpoint group_names must be non-empty and unique")
        if self.steps_completed < 0 or self.history.steps_completed != self.steps_completed:
            raise ValueError("Checkpoint step count and history are inconsistent")
        if self.stale_steps < 0:
            raise ValueError("Checkpoint stale_steps must be non-negative")
        _validate_cpu_rng_state(
            self.sampling_generator_state,
            "Grouped checkpoint sampling_generator_state",
        )
        _validate_cpu_rng_state(self.torch_rng_state, "Grouped checkpoint torch_rng_state")
        for index, state in enumerate(self.cuda_rng_state_all):
            _validate_cpu_rng_state(state, f"Grouped checkpoint cuda_rng_state_all[{index}]")


@dataclass(slots=True)
class DeploymentCheckpoint:
    """Complete state for exact continuation of one task deployment."""

    mode: Literal["full", "frozen_bases"]
    task_name: str
    steps_completed: int
    backbone_state: dict[str, Any]
    codes: Tensor
    optimizer_state: dict[str, Any]
    sampling_generator_state: Tensor
    torch_rng_state: Tensor
    cuda_rng_state_all: tuple[Tensor, ...]
    history: TrainingHistory
    best: float
    stale_steps: int

    def __post_init__(self) -> None:
        if self.mode not in {"full", "frozen_bases"} or not self.task_name:
            raise ValueError("Deployment checkpoint mode/task is invalid")
        if self.steps_completed < 0 or self.history.steps_completed != self.steps_completed:
            raise ValueError("Deployment checkpoint step count and history are inconsistent")
        if self.codes.ndim != 3 or not torch.isfinite(self.codes).all().item():
            raise ValueError("Deployment checkpoint codes must be finite [fields,layers,width]")
        if self.stale_steps < 0:
            raise ValueError("Deployment checkpoint stale_steps must be non-negative")
        _validate_cpu_rng_state(
            self.sampling_generator_state,
            "Deployment checkpoint sampling_generator_state",
        )
        _validate_cpu_rng_state(self.torch_rng_state, "Deployment checkpoint torch_rng_state")
        for index, state in enumerate(self.cuda_rng_state_all):
            _validate_cpu_rng_state(state, f"Deployment checkpoint cuda_rng_state_all[{index}]")


def _normalize_grouped_checkpoint_rng(checkpoint: GroupedMetaCheckpoint) -> None:
    """Normalize all grouped-checkpoint RNG tensors after device-mapped loading."""

    checkpoint.sampling_generator_state = _normalize_cpu_rng_state(
        checkpoint.sampling_generator_state,
        "Grouped checkpoint sampling_generator_state",
    )
    checkpoint.torch_rng_state = _normalize_cpu_rng_state(
        checkpoint.torch_rng_state,
        "Grouped checkpoint torch_rng_state",
    )
    checkpoint.cuda_rng_state_all = tuple(
        _normalize_cpu_rng_state(state, f"Grouped checkpoint cuda_rng_state_all[{index}]")
        for index, state in enumerate(checkpoint.cuda_rng_state_all)
    )
    checkpoint.__post_init__()


def _normalize_deployment_checkpoint_rng(checkpoint: DeploymentCheckpoint) -> None:
    """Normalize all deployment-checkpoint RNG tensors after mapped loading."""

    checkpoint.sampling_generator_state = _normalize_cpu_rng_state(
        checkpoint.sampling_generator_state,
        "Deployment checkpoint sampling_generator_state",
    )
    checkpoint.torch_rng_state = _normalize_cpu_rng_state(
        checkpoint.torch_rng_state,
        "Deployment checkpoint torch_rng_state",
    )
    checkpoint.cuda_rng_state_all = tuple(
        _normalize_cpu_rng_state(state, f"Deployment checkpoint cuda_rng_state_all[{index}]")
        for index, state in enumerate(checkpoint.cuda_rng_state_all)
    )
    checkpoint.__post_init__()


def encode_descriptor(encoder: DescriptorEncoder, task: PhysicsTask) -> Tensor:
    """Dispatch one validated descriptor through its matching encoder."""

    descriptor = task.descriptor
    if isinstance(encoder, CoefficientVectorEncoder) and isinstance(descriptor, Tensor):
        return encoder(descriptor, len(task.spec.fields))
    if isinstance(encoder, TermSetEncoder) and isinstance(descriptor, TermSetData):
        return encoder(descriptor)
    if isinstance(encoder, OperatorGraphEncoder) and isinstance(descriptor, OperatorGraphData):
        return encoder(descriptor)
    raise TypeError(
        f"Encoder {type(encoder).__name__} is incompatible with descriptor "
        f"{type(descriptor).__name__}"
    )


def _check_parameters_and_gradients(parameters: Sequence[nn.Parameter]) -> None:
    for parameter in parameters:
        if not torch.isfinite(parameter).all().item():
            raise FloatingPointError("Model parameter contains NaN or Inf")
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all().item():
            raise FloatingPointError("Gradient contains NaN or Inf")


def _append_history(history: TrainingHistory, loss: object, task_name: str) -> None:
    # ``loss`` is kept structurally typed to avoid a runtime import cycle in tools.
    history.total.append(float(loss.total.detach().cpu()))  # type: ignore[attr-defined]
    history.residual.append(float(loss.residual.detach().cpu()))  # type: ignore[attr-defined]
    history.initial.append(float(loss.initial.detach().cpu()))  # type: ignore[attr-defined]
    history.periodic.append(float(loss.periodic.detach().cpu()))  # type: ignore[attr-defined]
    history.orthogonality.append(float(loss.orthogonality.detach().cpu()))  # type: ignore[attr-defined]
    history.task_names.append(task_name)
    history.steps_completed += 1


def _append_grouped_history(
    history: TrainingHistory,
    loss: PhysicsLoss,
    tasks: Sequence[PhysicsTask],
) -> None:
    """Append one averaged grouped meta-update to a serializable history."""

    task_names = tuple(task.name for task in tasks)
    _append_history(history, loss, " | ".join(task_names))
    history.task_groups.append(task_names)


def _update_early_stopping(
    value: float,
    *,
    best: float,
    stale_steps: int,
    config: OptimizationConfig,
) -> tuple[float, int, bool]:
    if value < best - config.min_delta:
        return value, 0, False
    stale_steps += 1
    should_stop = config.patience is not None and stale_steps >= config.patience
    return best, stale_steps, should_stop


def _snapshot_grouped_checkpoint(
    *,
    group_names: tuple[str, ...],
    backbone: SharedFactorizedPINN,
    encoder: DescriptorEncoder,
    optimizer: torch.optim.Optimizer,
    generator: torch.Generator,
    history: TrainingHistory,
    best: float,
    stale_steps: int,
) -> GroupedMetaCheckpoint:
    """Clone every mutable state needed for exact same-code continuation."""

    cuda_states: tuple[Tensor, ...] = ()
    if torch.cuda.is_available():
        cuda_states = tuple(
            _normalize_cpu_rng_state(state, f"CUDA RNG state {index}")
            for index, state in enumerate(torch.cuda.get_rng_state_all())
        )
    return GroupedMetaCheckpoint(
        group_names=group_names,
        steps_completed=history.steps_completed,
        backbone_state=copy.deepcopy(backbone.state_dict()),
        encoder_state=copy.deepcopy(encoder.state_dict()),
        optimizer_state=copy.deepcopy(optimizer.state_dict()),
        sampling_generator_state=_normalize_cpu_rng_state(
            generator.get_state(), "Sampling generator state"
        ),
        torch_rng_state=_normalize_cpu_rng_state(torch.get_rng_state(), "PyTorch RNG state"),
        cuda_rng_state_all=cuda_states,
        history=copy.deepcopy(history),
        best=best,
        stale_steps=stale_steps,
    )


def atomic_save_grouped_checkpoint(
    path: Path,
    checkpoint: GroupedMetaCheckpoint,
    *,
    config_sha256: str,
    run_identity: str,
) -> None:
    """Atomically replace a named in-progress grouped-meta checkpoint.

    Replacing ``path`` is explicit in this API name and is appropriate for a
    rotating ``last.pt`` checkpoint. Final result artifacts should still use an
    exclusive writer and must not be silently overwritten.
    """

    if not config_sha256:
        raise ValueError("config_sha256 must be non-empty")
    identity = _require_run_identity(run_identity, "run_identity")
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    payload = {
        "schema_version": _CHECKPOINT_SCHEMA_VERSION,
        "config_sha256": config_sha256,
        "run_identity": identity,
        "checkpoint": checkpoint,
    }
    try:
        torch.save(payload, temporary)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_grouped_checkpoint(
    path: Path,
    *,
    expected_config_sha256: str,
    expected_run_identity: str,
    map_location: torch.device | str = "cpu",
) -> GroupedMetaCheckpoint:
    """Load a trusted checkpoint after schema, config, and identity checks.

    Model and optimizer tensors honor ``map_location``. CPU-generator, global
    PyTorch, and per-CUDA-generator RNG byte tensors are normalized back to CPU,
    as required by ``Generator.set_state`` and PyTorch RNG restoration APIs.
    """

    if not expected_config_sha256:
        raise ValueError("expected_config_sha256 must be non-empty")
    identity = _require_run_identity(expected_run_identity, "expected_run_identity")
    try:
        value = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # Compatibility with PyTorch versions before weights_only.
        value = torch.load(path, map_location=map_location)
    if not isinstance(value, dict) or value.get("schema_version") != _CHECKPOINT_SCHEMA_VERSION:
        raise ValueError("Unsupported or malformed grouped-meta checkpoint")
    if value.get("config_sha256") != expected_config_sha256:
        raise ValueError("Grouped-meta checkpoint configuration hash does not match")
    if value.get("run_identity") != identity:
        raise ValueError("Grouped-meta checkpoint run identity does not match")
    checkpoint = value.get("checkpoint")
    if not isinstance(checkpoint, GroupedMetaCheckpoint):
        raise TypeError("Checkpoint payload does not contain GroupedMetaCheckpoint")
    _normalize_grouped_checkpoint_rng(checkpoint)
    return cast(GroupedMetaCheckpoint, checkpoint)


def _snapshot_deployment_checkpoint(
    *,
    mode: Literal["full", "frozen_bases"],
    task_name: str,
    backbone: SharedFactorizedPINN,
    codes: nn.Parameter,
    optimizer: torch.optim.Optimizer,
    generator: torch.Generator,
    history: TrainingHistory,
    best: float,
    stale_steps: int,
) -> DeploymentCheckpoint:
    """Clone all state needed to resume a full or frozen deployment."""

    cuda_states: tuple[Tensor, ...] = ()
    if torch.cuda.is_available():
        cuda_states = tuple(
            _normalize_cpu_rng_state(state, f"CUDA RNG state {index}")
            for index, state in enumerate(torch.cuda.get_rng_state_all())
        )
    return DeploymentCheckpoint(
        mode=mode,
        task_name=task_name,
        steps_completed=history.steps_completed,
        backbone_state=copy.deepcopy(backbone.state_dict()),
        codes=codes.detach().clone(),
        optimizer_state=copy.deepcopy(optimizer.state_dict()),
        sampling_generator_state=_normalize_cpu_rng_state(
            generator.get_state(), "Sampling generator state"
        ),
        torch_rng_state=_normalize_cpu_rng_state(torch.get_rng_state(), "PyTorch RNG state"),
        cuda_rng_state_all=cuda_states,
        history=copy.deepcopy(history),
        best=best,
        stale_steps=stale_steps,
    )


def atomic_save_deployment_checkpoint(
    path: Path,
    checkpoint: DeploymentCheckpoint,
    *,
    config_sha256: str,
    run_identity: str,
) -> None:
    """Atomically replace a named in-progress deployment checkpoint."""

    if not config_sha256:
        raise ValueError("config_sha256 must be non-empty")
    identity = _require_run_identity(run_identity, "run_identity")
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    payload = {
        "schema_version": _CHECKPOINT_SCHEMA_VERSION,
        "config_sha256": config_sha256,
        "run_identity": identity,
        "checkpoint": checkpoint,
    }
    try:
        torch.save(payload, temporary)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_deployment_checkpoint(
    path: Path,
    *,
    expected_config_sha256: str,
    expected_run_identity: str,
    map_location: torch.device | str = "cpu",
) -> DeploymentCheckpoint:
    """Load a deployment checkpoint with config, identity, and RNG checks."""

    if not expected_config_sha256:
        raise ValueError("expected_config_sha256 must be non-empty")
    identity = _require_run_identity(expected_run_identity, "expected_run_identity")
    try:
        value = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # Compatibility with PyTorch versions before weights_only.
        value = torch.load(path, map_location=map_location)
    if not isinstance(value, dict) or value.get("schema_version") != _CHECKPOINT_SCHEMA_VERSION:
        raise ValueError("Unsupported or malformed deployment checkpoint")
    if value.get("config_sha256") != expected_config_sha256:
        raise ValueError("Deployment checkpoint configuration hash does not match")
    if value.get("run_identity") != identity:
        raise ValueError("Deployment checkpoint run identity does not match")
    checkpoint = value.get("checkpoint")
    if not isinstance(checkpoint, DeploymentCheckpoint):
        raise TypeError("Checkpoint payload does not contain DeploymentCheckpoint")
    _normalize_deployment_checkpoint_rng(checkpoint)
    return cast(DeploymentCheckpoint, checkpoint)


def _record_evaluation(
    history: TrainingHistory,
    evaluator: ModelEvaluator,
    backbone: SharedFactorizedPINN,
    codes: Tensor,
    step: int,
) -> None:
    """Validate and append one ground-truth diagnostic evaluation."""

    values = evaluator(backbone, codes)
    if not values:
        raise ValueError("Model evaluator must return at least one named metric")
    record: dict[str, float | int] = {"step": step}
    for name, value in values.items():
        if not isinstance(name, str) or not name or isinstance(value, bool):
            raise TypeError("Evaluation metrics require non-empty names and real values")
        numeric = float(value)
        if not torch.isfinite(torch.tensor(numeric)).item():
            raise FloatingPointError(f"Evaluation metric {name!r} is NaN or Inf")
        record[name] = numeric
    history.evaluations.append(record)


def meta_train(
    backbone: SharedFactorizedPINN,
    encoder: DescriptorEncoder,
    tasks: Sequence[PhysicsTask],
    config: OptimizationConfig,
) -> TrainingHistory:
    """Jointly optimize encoder and shared backbone from physics losses only.

    One task is sampled uniformly per update. This compact reference loop is not
    the manuscript's CDR grouped sampler (one task per structure averaged within a
    meta step); callers needing that exact grouping should construct a grouped
    loss externally.
    """

    if not tasks:
        raise ValueError("meta_train requires at least one task")
    torch.manual_seed(config.seed)
    generator = make_cpu_generator(config.seed)
    parameters = [
        parameter
        for parameter in (*backbone.parameters(), *encoder.parameters())
        if parameter.requires_grad
    ]
    optimizer = torch.optim.Adam(parameters, lr=config.learning_rate)
    history = TrainingHistory(termination="running")
    best = float("inf")
    stale_steps = 0

    for _step in range(config.steps):
        task_id = int(torch.randint(len(tasks), (), generator=generator).item())
        task = tasks[task_id]
        optimizer.zero_grad(set_to_none=True)
        codes = encode_descriptor(encoder, task)
        loss = physics_loss(
            backbone,
            codes,
            task.spec,
            task.sample_batch(generator),
            weights=config.loss_weights,
            initial_target=task.initial_target,
            prediction_transform=task.prediction_transform,
            residual_evaluator=task.residual_evaluator,
        )
        loss.total.backward()
        _check_parameters_and_gradients(parameters)
        if config.gradient_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                parameters, config.gradient_clip_norm, error_if_nonfinite=True
            )
        optimizer.step()
        _check_parameters_and_gradients(parameters)
        _append_history(history, loss, task.name)
        best, stale_steps, stop = _update_early_stopping(
            history.total[-1], best=best, stale_steps=stale_steps, config=config
        )
        if stop:
            history.termination = "early_stopping"
            break
    else:
        history.termination = "max_steps"
    return history


def meta_train_grouped(
    backbone: SharedFactorizedPINN,
    encoder: DescriptorEncoder,
    group_names: Sequence[str],
    sample_group: GroupedTaskSampler,
    config: OptimizationConfig,
    *,
    resume_from: GroupedMetaCheckpoint | None = None,
    checkpoint_every: int | None = None,
    checkpoint_callback: GroupedCheckpointCallback | None = None,
) -> TrainingHistory:
    """Meta-train on exactly one sampled task from every named group per step.

    This matches the manuscripts' CDR batching rule: one PDE instance is drawn
    from each training structure, their physics losses are averaged, the shared
    basis penalty is added once, and one optimizer update is taken.
    ``sample_group(step, generator)`` must return a mapping whose keys match
    ``group_names`` exactly. Dynamic coefficients and collocation points must use
    the supplied explicit CPU generator.

    Notes
    -----
    ``config.seed`` controls sampling in this function, but the models already
    exist when it is called. A multi-seed driver must seed before invoking a
    model factory and construct fresh objects for every independent seed; model
    instances must never be reused across seeds.
    """

    if (checkpoint_every is None) != (checkpoint_callback is None):
        raise ValueError("checkpoint_every and checkpoint_callback must be provided together")
    if checkpoint_every is not None and checkpoint_every <= 0:
        raise ValueError("checkpoint_every must be positive")
    expected_groups = tuple(group_names)
    if not expected_groups or len(set(expected_groups)) != len(expected_groups):
        raise ValueError("group_names must be non-empty and unique")
    torch.manual_seed(config.seed)
    generator = make_cpu_generator(config.seed)
    parameters = [
        parameter
        for parameter in (*backbone.parameters(), *encoder.parameters())
        if parameter.requires_grad
    ]
    if not parameters:
        raise ValueError("Grouped meta-training requires trainable parameters")
    optimizer = torch.optim.Adam(parameters, lr=config.learning_rate)
    start_step = 0
    if resume_from is None:
        history = TrainingHistory(termination="running")
        best = float("inf")
        stale_steps = 0
    else:
        if resume_from.group_names != expected_groups:
            raise ValueError("Checkpoint group names do not match this run")
        if resume_from.steps_completed > config.steps:
            raise ValueError("Checkpoint is beyond configured total steps")
        _normalize_grouped_checkpoint_rng(resume_from)
        backbone.load_state_dict(resume_from.backbone_state)
        encoder.load_state_dict(resume_from.encoder_state)
        optimizer.load_state_dict(resume_from.optimizer_state)
        generator.set_state(resume_from.sampling_generator_state)
        torch.set_rng_state(resume_from.torch_rng_state)
        if resume_from.cuda_rng_state_all:
            if not torch.cuda.is_available():
                raise RuntimeError("Checkpoint contains CUDA RNG state but CUDA is unavailable")
            torch.cuda.set_rng_state_all(list(resume_from.cuda_rng_state_all))
        history = copy.deepcopy(resume_from.history)
        history.termination = "running"
        best = resume_from.best
        stale_steps = resume_from.stale_steps
        start_step = resume_from.steps_completed
    data_weights = LossWeights(
        residual=config.loss_weights.residual,
        initial=config.loss_weights.initial,
        periodic=config.loss_weights.periodic,
        orthogonality=0.0,
        residual_equations=config.loss_weights.residual_equations,
    )

    for step in range(start_step, config.steps):
        sampled = sample_group(step, generator)
        if set(sampled) != set(expected_groups) or len(sampled) != len(expected_groups):
            missing = sorted(set(expected_groups) - set(sampled))
            extra = sorted(set(sampled) - set(expected_groups))
            raise ValueError(
                "Grouped sampler must return exactly one task per group; "
                f"missing={missing}, extra={extra}"
            )
        tasks = tuple(sampled[name] for name in expected_groups)
        if any(not isinstance(task, PhysicsTask) for task in tasks):
            raise TypeError("Grouped sampler values must be PhysicsTask instances")

        optimizer.zero_grad(set_to_none=True)
        task_losses: list[PhysicsLoss] = []
        for task in tasks:
            codes = encode_descriptor(encoder, task)
            task_losses.append(
                physics_loss(
                    backbone,
                    codes,
                    task.spec,
                    task.sample_batch(generator),
                    weights=data_weights,
                    initial_target=task.initial_target,
                    prediction_transform=task.prediction_transform,
                    residual_evaluator=task.residual_evaluator,
                )
            )
        orthogonality = backbone.orthogonality_penalty()
        residual = torch.stack([loss.residual for loss in task_losses]).mean()
        initial = torch.stack([loss.initial for loss in task_losses]).mean()
        periodic = torch.stack([loss.periodic for loss in task_losses]).mean()
        data_total = torch.stack([loss.total for loss in task_losses]).mean()
        total = data_total + config.loss_weights.orthogonality * orthogonality
        grouped_loss = PhysicsLoss(total, residual, initial, periodic, orthogonality)
        if not torch.isfinite(total).item():
            raise FloatingPointError("Grouped meta loss contains NaN or Inf")
        total.backward()
        _check_parameters_and_gradients(parameters)
        if config.gradient_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                parameters, config.gradient_clip_norm, error_if_nonfinite=True
            )
        optimizer.step()
        _check_parameters_and_gradients(parameters)
        _append_grouped_history(history, grouped_loss, tasks)
        best, stale_steps, stop = _update_early_stopping(
            history.total[-1], best=best, stale_steps=stale_steps, config=config
        )
        if stop:
            history.termination = "early_stopping"
        elif history.steps_completed == config.steps:
            history.termination = "max_steps"
        should_checkpoint = checkpoint_every is not None and (
            history.steps_completed % checkpoint_every == 0
            or stop
            or history.steps_completed == config.steps
        )
        if should_checkpoint:
            if checkpoint_callback is None:
                raise RuntimeError("Internal checkpoint callback invariant failed")
            checkpoint_callback(
                _snapshot_grouped_checkpoint(
                    group_names=expected_groups,
                    backbone=backbone,
                    encoder=encoder,
                    optimizer=optimizer,
                    generator=generator,
                    history=history,
                    best=best,
                    stale_steps=stale_steps,
                )
            )
        if stop:
            break
    if history.termination == "running":
        history.termination = "max_steps"
    return history


DeploymentMode = Literal["full", "frozen_bases"]


def deploy(
    trained_backbone: SharedFactorizedPINN,
    initial_codes: Tensor,
    task: PhysicsTask,
    config: OptimizationConfig,
    *,
    mode: DeploymentMode = "full",
    evaluator: ModelEvaluator | None = None,
    resume_from: DeploymentCheckpoint | None = None,
    checkpoint_every: int | None = None,
    checkpoint_callback: DeploymentCheckpointCallback | None = None,
) -> DeploymentResult:
    """Fine-tune a copied backbone and predicted codes on one deployment task.

    ``full`` adapts all copied backbone parameters and codes. ``frozen_bases``
    freezes only ``C,R`` while input/output layers and codes remain trainable,
    matching the manuscripts' code-plus-lightweight interpretation.
    """

    if mode not in {"full", "frozen_bases"}:
        raise ValueError(f"Unknown deployment mode {mode!r}")
    if (checkpoint_every is None) != (checkpoint_callback is None):
        raise ValueError("checkpoint_every and checkpoint_callback must be provided together")
    if checkpoint_every is not None and checkpoint_every <= 0:
        raise ValueError("checkpoint_every must be positive")
    torch.manual_seed(config.seed)
    generator = make_cpu_generator(config.seed)
    backbone = copy.deepcopy(trained_backbone)
    if mode == "frozen_bases":
        backbone.freeze_factor_bases()
    codes = nn.Parameter(initial_codes.detach().clone())
    parameters = [parameter for parameter in backbone.parameters() if parameter.requires_grad]
    parameters.append(codes)
    optimizer = torch.optim.Adam(parameters, lr=config.learning_rate)
    start_step = 0
    if resume_from is None:
        history = TrainingHistory(termination="running")
        best = float("inf")
        stale_steps = 0
        if evaluator is not None:
            _record_evaluation(history, evaluator, backbone, codes, 0)
    else:
        if resume_from.mode != mode or resume_from.task_name != task.name:
            raise ValueError("Deployment checkpoint mode/task does not match this run")
        if resume_from.steps_completed > config.steps:
            raise ValueError("Deployment checkpoint is beyond configured total steps")
        _normalize_deployment_checkpoint_rng(resume_from)
        backbone.load_state_dict(resume_from.backbone_state)
        codes.data.copy_(resume_from.codes)
        optimizer.load_state_dict(resume_from.optimizer_state)
        generator.set_state(resume_from.sampling_generator_state)
        torch.set_rng_state(resume_from.torch_rng_state)
        if resume_from.cuda_rng_state_all:
            if not torch.cuda.is_available():
                raise RuntimeError("Checkpoint contains CUDA RNG state but CUDA is unavailable")
            torch.cuda.set_rng_state_all(list(resume_from.cuda_rng_state_all))
        history = copy.deepcopy(resume_from.history)
        history.termination = "running"
        best = resume_from.best
        stale_steps = resume_from.stale_steps
        start_step = resume_from.steps_completed

    for _step in range(start_step, config.steps):
        optimizer.zero_grad(set_to_none=True)
        loss = physics_loss(
            backbone,
            codes,
            task.spec,
            task.sample_batch(generator),
            weights=config.loss_weights,
            initial_target=task.initial_target,
            prediction_transform=task.prediction_transform,
            residual_evaluator=task.residual_evaluator,
        )
        loss.total.backward()
        _check_parameters_and_gradients(parameters)
        if config.gradient_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                parameters, config.gradient_clip_norm, error_if_nonfinite=True
            )
        optimizer.step()
        _check_parameters_and_gradients(parameters)
        _append_history(history, loss, task.name)
        best, stale_steps, stop = _update_early_stopping(
            history.total[-1], best=best, stale_steps=stale_steps, config=config
        )
        should_evaluate = evaluator is not None and (
            history.steps_completed % config.report_every == 0
            or history.steps_completed == config.steps
        )
        if should_evaluate:
            if evaluator is None:
                raise RuntimeError("Internal evaluator invariant failed")
            _record_evaluation(
                history,
                evaluator,
                backbone,
                codes,
                history.steps_completed,
            )
        if stop:
            history.termination = "early_stopping"
        elif history.steps_completed == config.steps:
            history.termination = "max_steps"
        should_checkpoint = checkpoint_every is not None and (
            history.steps_completed % checkpoint_every == 0
            or stop
            or history.steps_completed == config.steps
        )
        if should_checkpoint:
            if checkpoint_callback is None:
                raise RuntimeError("Internal checkpoint callback invariant failed")
            checkpoint_callback(
                _snapshot_deployment_checkpoint(
                    mode=mode,
                    task_name=task.name,
                    backbone=backbone,
                    codes=codes,
                    optimizer=optimizer,
                    generator=generator,
                    history=history,
                    best=best,
                    stale_steps=stale_steps,
                )
            )
        if stop:
            break
    if history.termination == "running":
        history.termination = "max_steps"
    return DeploymentResult(backbone=backbone, codes=codes, history=history)
