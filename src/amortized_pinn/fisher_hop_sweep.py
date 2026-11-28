"""Paired Fisher graph-depth training and frozen-weight cross-depth evaluation.

Coordinates and fields follow the nondimensional Fisher protocol. Prediction
arrays have float64 shape [time, space, field], with field order (u, v).
Training uses CPU float32, identical graph-family initialization and sampling
seeds at every depth. References are evaluation-only. Outputs retain sparse
loss traces, all scheduled errors, final meta-models, and downsampled H1 fields.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import torch
from numpy.typing import NDArray
from torch import Tensor

from .backbone import SharedFactorizedPINN
from .encoders import OperatorGraphEncoder
from .fisher_experiments import (
    FisherExperimentConfig,
    FisherModelBundle,
    PreparedFisherReference,
    _optimization,
    _torch_runtime,
    build_fisher_model,
    load_fisher_config,
    prepare_fisher_references,
)
from .fisher_protocols import (
    FISHER_META_STRUCTURES,
    make_fisher_descriptor,
    make_fisher_hard_initial_transform,
    make_fisher_task,
    make_grouped_fisher_tasks,
    sample_grouped_fisher_draw,
)
from .fisher_reference import FisherReferenceSolution
from .metrics import fieldwise_relative_l2
from .replication import derive_seed
from .sampling import sample_xt_physics_batch
from .training import PhysicsTask, TrainingHistory, deploy, meta_train_grouped

DEPTHS = (1, 2, 3, 4, 5)
Progress = Callable[[str, int], None]


def build_hop_model(config: FisherExperimentConfig, seed: int, depth: int) -> FisherModelBundle:
    """Build an independent CPU model, changing only its recurrence count.

    Depth is in 1..5. All depths use the existing graph-paired model seed and have
    identical initial state tensors and parameter counts. No optimizer is run.
    """
    if isinstance(depth, bool) or not isinstance(depth, int) or depth not in DEPTHS:
        raise ValueError("Training depth must be an integer from 1 through 5")
    if config.dtype != "float32" or config.device != "cpu":
        raise ValueError("This paired sweep uses the CPU float32 protocol")
    bundle = build_fisher_model(config, "graph_m2", seed)
    assert bundle.descriptor_model is not None
    encoder = bundle.descriptor_model.encoder
    assert isinstance(encoder, OperatorGraphEncoder)
    encoder.message_passing_steps = depth
    return bundle


def predict_fields(
    backbone: SharedFactorizedPINN,
    codes: Tensor,
    x: NDArray[np.float64],
    t: NDArray[np.float64],
    batch_size: int,
) -> NDArray[np.float64]:
    """Evaluate hard-IC fields on x[space], t[time], without parameter updates.

    Returns float64 [time, space, 2] in (u, v) order; model arithmetic remains
    float32. Spatial points exclude the duplicate periodic endpoint. Non-finite
    predictions raise rather than being included in an error or saved field.
    """
    coordinates = torch.tensor(
        np.column_stack((np.tile(x, len(t)), np.repeat(t, len(x)))),
        dtype=codes.dtype,
        device=codes.device,
    )
    transform = make_fisher_hard_initial_transform()
    with torch.no_grad():
        values = torch.cat(
            [transform(backbone(batch, codes), batch) for batch in coordinates.split(batch_size)]
        )
    result = values.cpu().double().numpy().reshape(len(t), len(x), 2)
    if not np.isfinite(result).all():
        raise FloatingPointError("Non-finite predicted Fisher field")
    return result


def field_errors(
    prediction: NDArray[np.float64], reference: NDArray[np.float64]
) -> dict[str, float]:
    """Return equal-field mean and per-field relative L2 over time and space."""
    metric = fieldwise_relative_l2(prediction, reference, field_axis=-1)
    return {
        "relative_l2": metric.mean,
        "u_relative_l2": metric.per_field[0],
        "v_relative_l2": metric.per_field[1],
    }


def cross_depth_evaluations(
    bundle: FisherModelBundle,
    references: Sequence[PreparedFisherReference],
    batch_size: int,
    depths: Sequence[int] = DEPTHS,
) -> list[dict[str, Any]]:
    """Evaluate frozen weights at each read depth; restore training depth.

    Each row contains one inference depth and all held-case errors before any
    adaptation. Neither model parameters nor RNG state are changed. These rows
    measure finite-depth robustness, not convergence of an infinite iteration.
    """
    if not depths or any(
        isinstance(k, bool) or not isinstance(k, int) or k not in DEPTHS for k in depths
    ):
        raise ValueError("Read depths must be in 1..5")
    assert bundle.descriptor_model is not None
    encoder = bundle.descriptor_model.encoder
    assert isinstance(encoder, OperatorGraphEncoder)
    trained_depth = encoder.message_passing_steps
    rows = []
    try:
        for depth in depths:
            encoder.message_passing_steps = depth
            cases = []
            for index, prepared in enumerate(references, 1):
                graph = make_fisher_descriptor(prepared.task.specification(), "graph")
                with torch.no_grad():
                    codes = encoder(graph)
                solution = prepared.solution
                prediction = predict_fields(
                    bundle.backbone, codes, solution.x, solution.t, batch_size
                )
                cases.append({"case": f"H{index}", **field_errors(prediction, solution.fields)})
            rows.append(
                {
                    "read_depth": depth,
                    "cases": cases,
                    "mean_relative_l2": float(np.mean([c["relative_l2"] for c in cases])),
                }
            )
    finally:
        encoder.message_passing_steps = trained_depth
    return rows


def _write_json(path: Path, value: object, *, exclusive: bool = False) -> None:
    payload = json.dumps(value, indent=2, allow_nan=False) + "\n"
    if exclusive:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    else:
        temporary = path.with_suffix(".tmp")
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(path)


def _compact_history(history: TrainingHistory, stride: int) -> dict[str, Any]:
    indices = sorted(
        set(range(stride - 1, history.steps_completed, stride)) | {history.steps_completed - 1}
    )
    return {
        "steps_completed": history.steps_completed,
        "termination": history.termination,
        "loss": [
            {"step": i + 1, "total": history.total[i], "residual": history.residual[i]}
            for i in indices
            if i >= 0
        ],
        "evaluations": history.evaluations,
    }


def _meta_train(
    bundle: FisherModelBundle, config: FisherExperimentConfig, seed: int, progress: Progress
) -> TrainingHistory:
    assert bundle.descriptor_model is not None

    def sample_group(step: int, generator: torch.Generator) -> dict[str, PhysicsTask]:
        if step % config.meta_training.report_every == 0:
            progress("meta_training", step)
        draw = sample_grouped_fisher_draw(
            n_interior=config.meta_training.n_interior,
            generator=generator,
            dtype=torch.float32,
            device="cpu",
        )
        return make_grouped_fisher_tasks(draw, "graph", dtype=torch.float32, device="cpu")

    return meta_train_grouped(
        bundle.backbone,
        bundle.descriptor_model.encoder,
        tuple(structure.value for structure in FISHER_META_STRUCTURES),
        sample_group,
        _optimization(
            config.meta_training, seed=derive_seed(seed, "fisher-clean-room", "meta-stream")
        ),
    )


def _held_task(
    prepared: PreparedFisherReference,
    config: FisherExperimentConfig,
    case: str,
    progress: Progress,
) -> PhysicsTask:
    completed = 0

    def sample(generator: torch.Generator) -> Any:
        nonlocal completed
        if completed % config.deployment.report_every == 0:
            progress(f"adaptation_{case}", completed)
        batch = sample_xt_physics_batch(
            n_interior=config.deployment.n_interior,
            n_initial=0,
            n_periodic=0,
            x_bounds=(0.0, 1.0),
            t_bounds=(0.0, 1.0),
            generator=generator,
            dtype=torch.float32,
            device="cpu",
        )
        completed += 1
        return batch

    placeholder = sample_xt_physics_batch(
        n_interior=1,
        n_initial=0,
        n_periodic=0,
        x_bounds=(0.0, 1.0),
        t_bounds=(0.0, 1.0),
        generator=torch.Generator().manual_seed(0),
        dtype=torch.float32,
        device="cpu",
    )
    return replace(
        make_fisher_task(prepared.task, "graph", placeholder, dtype=torch.float32, device="cpu"),
        sample_batch=sample,
    )


def _run_depth(
    config: FisherExperimentConfig,
    references: Sequence[PreparedFisherReference],
    seed: int,
    depth: int,
    output: Path,
    progress: Progress,
) -> dict[str, Any]:
    started = time.perf_counter()
    bundle = build_hop_model(config, seed, depth)
    assert bundle.descriptor_model is not None
    encoder = bundle.descriptor_model.encoder
    meta = _meta_train(bundle, config, seed, progress)
    meta_seconds = time.perf_counter() - started
    if meta.steps_completed != config.meta_training.steps:
        raise RuntimeError("Meta-training did not complete its fixed budget")
    checkpoint = output / f"depth-{depth}-meta.pt"
    with checkpoint.open("xb") as stream:
        torch.save(
            {
                "train_depth": depth,
                "seed": seed,
                "config": config.as_dict(),
                "state_dict": bundle.descriptor_model.state_dict(),
            },
            stream,
        )
    progress("cross_depth_evaluation", 0)
    cross = cross_depth_evaluations(bundle, references, config.evaluation_batch_size)
    record = {
        "train_depth": depth,
        "seed": seed,
        "model_seed": bundle.model_seed,
        "parameter_report": bundle.parameter_report,
        "meta_training_seconds": meta_seconds,
        "meta_training": _compact_history(meta, config.meta_training.report_every),
        "cross_depth": cross,
        "deployments": [],
        "status": "running",
    }
    result_path = output / f"depth-{depth}.json"
    _write_json(result_path, record, exclusive=True)
    for index, prepared in enumerate(references, 1):
        case = f"H{index}"
        solution = prepared.solution
        task = _held_task(prepared, config, case, progress)
        with torch.no_grad():
            initial_codes = encoder(task.descriptor)

        def evaluate(
            backbone: SharedFactorizedPINN,
            codes: Tensor,
            solution: FisherReferenceSolution = solution,
        ) -> dict[str, float]:
            prediction = predict_fields(
                backbone, codes, solution.x, solution.t, config.evaluation_batch_size
            )
            return field_errors(prediction, solution.fields)

        initial_h1 = None
        if index == 1:
            initial_h1 = predict_fields(
                bundle.backbone,
                initial_codes,
                solution.x[::2],
                solution.t[::2],
                config.evaluation_batch_size,
            )
        adapt_start = time.perf_counter()
        adapted = deploy(
            bundle.backbone,
            initial_codes,
            task,
            _optimization(
                config.deployment,
                seed=derive_seed(
                    seed, "fisher-clean-room", "deployment-stream", prepared.task.task_id
                ),
            ),
            mode="full",
            evaluator=evaluate,
        )
        if adapted.history.steps_completed != config.deployment.steps:
            raise RuntimeError("Adaptation did not complete its fixed budget")
        diagonal = next(row for row in cross if row["read_depth"] == depth)["cases"][index - 1]
        for name in ("relative_l2", "u_relative_l2", "v_relative_l2"):
            if not np.isclose(
                adapted.history.evaluations[0][name], diagonal[name], rtol=1e-7, atol=1e-9
            ):
                raise RuntimeError("Cross-depth diagonal differs from adaptation initialization")
        record["deployments"].append(
            {
                "case": case,
                "adaptation_seconds": time.perf_counter() - adapt_start,
                **_compact_history(adapted.history, config.deployment.report_every),
            }
        )
        if index == 1:
            final = predict_fields(
                adapted.backbone,
                adapted.codes,
                solution.x[::2],
                solution.t[::2],
                config.evaluation_batch_size,
            )
            with (output / f"depth-{depth}-H1-fields.npz").open("xb") as stream:
                np.savez_compressed(
                    stream,
                    x=solution.x[::2],
                    t=solution.t[::2],
                    reference=solution.fields[::2, ::2].astype(np.float32),
                    initialized=initial_h1.astype(np.float32),
                    final=final.astype(np.float32),
                    train_depth=depth,
                    seed=seed,
                    adaptation_steps=config.deployment.steps,
                )
        _write_json(result_path, record)
    record.update(status="complete", elapsed_seconds=time.perf_counter() - started)
    _write_json(result_path, record)
    progress("depth_complete", config.deployment.steps)
    return record


def run_sweep(
    config: FisherExperimentConfig,
    output: Path,
    *,
    seed: int = 101,
    depths: Sequence[int] = DEPTHS,
    reference_cache: Path | None = None,
) -> dict[str, Any]:
    """Execute a bounded sequential sweep in a new, exclusive directory.

    The existing Fisher model, grouped sampler, loss and full-adaptation routines
    are reused. No input evidence is overwritten. Final weights support replay;
    the source snapshot and full config preserve uncommitted code provenance.
    Failures are recorded and raised; completed depth records remain available.
    """
    depths = tuple(depths)
    if (
        not depths
        or len(set(depths)) != len(depths)
        or any(isinstance(k, bool) or not isinstance(k, int) or k not in DEPTHS for k in depths)
    ):
        raise ValueError("Select distinct training depths from 1..5")
    if seed not in config.training_seeds:
        raise ValueError("Seed must be selected in the source config")
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    commit = (
        subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False
        ).stdout.strip()
        or None
    )
    manifest = {
        "experiment": "fisher_paired_hop_sweep",
        "seed": seed,
        "train_depths": depths,
        "read_depths": DEPTHS,
        "config": config.as_dict(),
        "git_commit": commit,
        "source_snapshot": "source.zip",
        "pid": os.getpid(),
        "started_at": datetime.now(UTC).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
        },
        "field_selection": "H1, initialized and fixed-budget final; every second x/t point",
        "metric": "mean of u/v relative L2; full reference grid; equal mean over H1-H4",
    }
    _write_json(output / "manifest.json", manifest, exclusive=True)
    with zipfile.ZipFile(output / "source.zip", "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(Path(__file__).parent.glob("*.py")):
            archive.write(path, arcname=f"src/amortized_pinn/{path.name}")
    records: list[dict[str, Any]] = []
    current_depth = 0
    start = time.perf_counter()

    def progress(stage: str, completed: int) -> None:
        status = {
            "status": "running",
            "stage": stage,
            "train_depth": current_depth,
            "steps_completed": completed,
            "completed_depths": [r["train_depth"] for r in records],
            "elapsed_seconds": time.perf_counter() - start,
            "updated_at": datetime.now(UTC).isoformat(),
        }
        _write_json(output / "status.json", status)
        print(json.dumps(status), flush=True)

    try:
        with _torch_runtime(config):
            progress("reference_preparation", 0)
            references = prepare_fisher_references(config, reference_cache or output / "references")
            _write_json(
                output / "reference_validation.json",
                [
                    {"case": f"H{i}", "refinement_per_field": item.refinement_per_field}
                    for i, item in enumerate(references, 1)
                ],
                exclusive=True,
            )
            for depth in depths:
                current_depth = depth
                records.append(_run_depth(config, references, seed, depth, output, progress))
        summary = {
            "status": "complete",
            "seed": seed,
            "train_depths": depths,
            "elapsed_seconds": time.perf_counter() - start,
            "results": records,
        }
        _write_json(output / "summary.json", summary, exclusive=True)
        _write_json(
            output / "status.json",
            {
                "status": "complete",
                "completed_depths": depths,
                "elapsed_seconds": summary["elapsed_seconds"],
                "updated_at": datetime.now(UTC).isoformat(),
            },
        )
        return summary
    except BaseException as exc:
        _write_json(
            output / "status.json",
            {
                "status": "failed",
                "train_depth": current_depth,
                "completed_depths": [r["train_depth"] for r in records],
                "exception": type(exc).__name__,
                "message": str(exc),
                "updated_at": datetime.now(UTC).isoformat(),
            },
        )
        raise


def main(argv: list[str] | None = None) -> int:
    """Run the CPU sweep using an existing Fisher config and a fresh output path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--depth", type=int, action="append", choices=DEPTHS)
    parser.add_argument("--reference-cache", type=Path)
    args = parser.parse_args(argv)
    result = run_sweep(
        load_fisher_config(args.config),
        args.output.resolve(),
        seed=args.seed,
        depths=args.depth or DEPTHS,
        reference_cache=args.reference_cache,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "output": str(args.output),
                "elapsed_seconds": result["elapsed_seconds"],
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
