"""Five-seed Fisher depth replication with matched training and inference rounds.

All coordinates and fields are nondimensional. CPU float32 training follows the
existing paired protocol. Full-grid relative L2 errors and fixed-grid residual
MSE are recorded separately. H1 display arrays have axes [step, time, space,
field], with fields (u, v); only steps 0, 500 and 3000 are retained in full runs.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import torch
from torch import Tensor

from .backbone import SharedFactorizedPINN
from .fisher_experiments import (
    FisherExperimentConfig,
    PreparedFisherReference,
    _optimization,
    _torch_runtime,
    load_fisher_config,
    prepare_fisher_references,
)
from .fisher_hop_sweep import (
    DEPTHS,
    Progress,
    _compact_history,
    _held_task,
    _meta_train,
    _write_json,
    build_hop_model,
    field_errors,
    predict_fields,
)
from .physics import LossWeights, PhysicsBatch, physics_loss
from .replication import derive_seed
from .training import ModelEvaluator, PhysicsTask, deploy

SEEDS = (101, 202, 303, 404, 505)
# A 32 x 32 midpoint grid on the nondimensional unit space-time square.
DIAGNOSTIC_GRID_SIDE = 32


def recorded_steps(config: FisherExperimentConfig) -> tuple[int, ...]:
    """Return fixed post-update checkpoints, including shorter smoke budgets."""
    return tuple(sorted({0, min(500, config.deployment.steps), config.deployment.steps}))


def diagnostic_batch() -> PhysicsBatch:
    """Return CPU float32 coordinates [1024, 2] in (x, t) order.

    Midpoints exclude the boundaries; no RNG state is consumed. This same grid
    is used for every case, seed, depth and checkpoint, only for evaluation.
    """
    points = (torch.arange(DIAGNOSTIC_GRID_SIDE, dtype=torch.float32) + 0.5) / (
        DIAGNOSTIC_GRID_SIDE
    )
    time_grid, space_grid = torch.meshgrid(points, points, indexing="ij")
    return PhysicsBatch(interior=torch.stack((space_grid.flatten(), time_grid.flatten()), dim=1))


def diagnostic_loss(backbone: SharedFactorizedPINN, codes: Tensor, task: PhysicsTask) -> float:
    """Measure mean squared residual over both equations on the fixed grid.

    Uses coordinate autograd, but neither backward nor optimizer updates.
    Parameter gradients, model weights and random streams are unchanged.
    Hard initial conditions and periodic encoding remain those of the task.
    """
    loss = physics_loss(
        backbone,
        codes,
        task.spec,
        diagnostic_batch(),
        weights=LossWeights(residual=1.0, initial=0.0, periodic=0.0, orthogonality=0.0),
        initial_target=task.initial_target,
        prediction_transform=task.prediction_transform,
        residual_evaluator=task.residual_evaluator,
    )
    return float(loss.residual.detach())


def checkpoint_evaluator(
    config: FisherExperimentConfig,
    prepared: PreparedFisherReference,
    task: PhysicsTask,
    *,
    keep_fields: bool,
) -> tuple[ModelEvaluator, dict[int, np.ndarray]]:
    """Create one case's scheduled diagnostics and optional H1 snapshot store.

    The returned evaluator follows deploy's initial/periodic/final call order.
    Snapshot values are float32 [time, space, field] arrays; scalar errors use
    the full grid. Each callback measures a model without updating it.
    """
    steps = recorded_steps(config)
    schedule = iter(
        sorted(
            {0, config.deployment.steps}
            | set(
                range(
                    config.deployment.report_every,
                    config.deployment.steps + 1,
                    config.deployment.report_every,
                )
            )
        )
    )
    solution = prepared.solution
    snapshots: dict[int, np.ndarray] = {}

    def evaluate(backbone: SharedFactorizedPINN, codes: Tensor) -> dict[str, float]:
        step = next(schedule)
        prediction = predict_fields(
            backbone, codes, solution.x, solution.t, config.evaluation_batch_size
        )
        values = field_errors(prediction, solution.fields)
        if step in steps:
            values["physics_loss"] = diagnostic_loss(backbone, codes, task)
            if keep_fields:
                snapshots[step] = prediction[::2, ::2].astype(np.float32)
        return values

    return evaluate, snapshots


def run_matched_depth(
    config: FisherExperimentConfig,
    references: tuple[PreparedFisherReference, ...],
    seed: int,
    depth: int,
    output: Path,
    progress: Progress,
    *,
    meta_source: Path | None = None,
) -> dict[str, Any]:
    """Train one depth or reuse its meta-model, then adapt all four held cases.

    Inference always uses the training depth. Each case adapts a fresh copied
    PINN and generated codes for the full fixed budget. A reused meta-model is
    checked against its recorded config/seed/depth; replayed relative errors
    must match its existing trajectory (rtol 1e-7, atol 1e-9).
    Writes one JSON, one small H1 NPZ, and a meta-model only when newly trained.
    """
    started = time.perf_counter()
    bundle = build_hop_model(config, seed, depth)
    assert bundle.descriptor_model is not None
    encoder = bundle.descriptor_model.encoder
    original = None
    if meta_source is None:
        history = _meta_train(bundle, config, seed, progress)
        if history.steps_completed != config.meta_training.steps:
            raise RuntimeError("Meta-training did not complete its fixed budget")
        meta_record = _compact_history(history, config.meta_training.report_every)
        with (output / f"depth-{depth}-meta.pt").open("xb") as stream:
            torch.save(
                {
                    "seed": seed,
                    "train_depth": depth,
                    "config": config.as_dict(),
                    "state_dict": bundle.descriptor_model.state_dict(),
                },
                stream,
            )
    else:
        checkpoint = torch.load(
            meta_source / f"depth-{depth}-meta.pt", map_location="cpu", weights_only=True
        )
        if (
            checkpoint["seed"] != seed
            or checkpoint["train_depth"] != depth
            or checkpoint["config"] != config.as_dict()
        ):
            raise ValueError("Saved meta-model does not match the replication protocol")
        bundle.descriptor_model.load_state_dict(checkpoint["state_dict"])
        original = json.loads((meta_source / f"depth-{depth}.json").read_text())
        if original["status"] != "complete":
            raise ValueError("Reuse requires a completed source experiment")
        meta_record = original["meta_training"]
    record: dict[str, Any] = {
        "seed": seed,
        "train_depth": depth,
        "read_depth": depth,
        "model_seed": bundle.model_seed,
        "parameter_report": bundle.parameter_report,
        "meta_source": str(meta_source) if meta_source else None,
        "meta_training": meta_record,
        "meta_stage_seconds": time.perf_counter() - started,
        "deployments": [],
        "status": "running",
    }
    result_path = output / f"depth-{depth}.json"
    _write_json(result_path, record, exclusive=True)
    steps = recorded_steps(config)
    for index, prepared in enumerate(references, 1):
        case = f"H{index}"
        task = _held_task(prepared, config, case, progress)
        solution = prepared.solution
        with torch.no_grad():
            initial_codes = encoder(task.descriptor)
        evaluate, snapshots = checkpoint_evaluator(config, prepared, task, keep_fields=index == 1)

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
        if original is not None:
            expected = original["deployments"][index - 1]["evaluations"]
            actual = adapted.history.evaluations
            for left, right in zip(expected, actual, strict=True):
                if left["step"] != right["step"] or any(
                    not np.isclose(left[name], right[name], rtol=1e-7, atol=1e-9)
                    for name in ("relative_l2", "u_relative_l2", "v_relative_l2")
                ):
                    raise RuntimeError("Replayed adaptation differs from the saved trajectory")
        case_record = {
            "case": case,
            "adaptation_seconds": time.perf_counter() - adapt_start,
            **_compact_history(adapted.history, config.deployment.report_every),
        }
        case_record["measurements"] = [
            row for row in adapted.history.evaluations if row["step"] in steps
        ]
        record["deployments"].append(case_record)
        if index == 1:
            with (output / f"depth-{depth}-H1-fields.npz").open("xb") as stream:
                np.savez_compressed(
                    stream,
                    steps=np.array(steps),
                    x=solution.x[::2],
                    t=solution.t[::2],
                    reference=solution.fields[::2, ::2].astype(np.float32),
                    predictions=np.stack([snapshots[step] for step in steps]),
                    seed=seed,
                    train_depth=depth,
                    read_depth=depth,
                )
        _write_json(result_path, record)
    record.update(status="complete", elapsed_seconds=time.perf_counter() - started)
    _write_json(result_path, record)
    progress("depth_complete", config.deployment.steps)
    return record


def run_seed(
    config: FisherExperimentConfig,
    output: Path,
    reference_cache: Path,
    seed: int,
    *,
    meta_source: Path | None = None,
) -> dict[str, Any]:
    """Run all five matched depths for one seed in an exclusive output folder."""
    if seed not in config.training_seeds:
        raise ValueError("Seed must be selected in the source config")
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    records: list[dict[str, Any]] = []
    depth = 0

    def progress(stage: str, completed: int) -> None:
        status = {
            "status": "running",
            "seed": seed,
            "train_depth": depth,
            "stage": stage,
            "steps_completed": completed,
            "completed_depths": [record["train_depth"] for record in records],
            "elapsed_seconds": time.perf_counter() - start,
            "updated_at": datetime.now(UTC).isoformat(),
        }
        _write_json(output / "status.json", status)
        print(json.dumps(status), flush=True)

    _write_json(
        output / "manifest.json",
        {
            "seed": seed,
            "train_depths": DEPTHS,
            "read_depth": "equals train_depth",
            "config": config.as_dict(),
            "pid": os.getpid(),
            "meta_source": str(meta_source) if meta_source else None,
            "started_at": datetime.now(UTC).isoformat(),
            "environment": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "platform": platform.platform(),
            },
            "diagnostic_grid": "32 x 32 midpoint grid on (0,1)^2; mean over both residuals",
            "recorded_steps": recorded_steps(config),
            "field_selection": "H1; all recorded steps; every second x/t point; fields u,v",
        },
        exclusive=True,
    )
    try:
        with _torch_runtime(config):
            progress("reference_preparation", 0)
            references = prepare_fisher_references(config, reference_cache)
            for depth in DEPTHS:
                records.append(
                    run_matched_depth(
                        config,
                        references,
                        seed,
                        depth,
                        output,
                        progress,
                        meta_source=meta_source,
                    )
                )
        summary = {
            "status": "complete",
            "seed": seed,
            "results": records,
            "elapsed_seconds": time.perf_counter() - start,
        }
        _write_json(output / "summary.json", summary, exclusive=True)
        _write_json(
            output / "status.json",
            {
                "status": "complete",
                "seed": seed,
                "completed_depths": DEPTHS,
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
                "seed": seed,
                "train_depth": depth,
                "completed_depths": [record["train_depth"] for record in records],
                "exception": type(exc).__name__,
                "message": str(exc),
                "updated_at": datetime.now(UTC).isoformat(),
            },
        )
        raise


def run_cohort(
    config_path: Path,
    output: Path,
    reference_cache: Path,
    source_seed101: Path,
    *,
    workers: int = 3,
    timeout_seconds: int = 10800,
) -> None:
    """Run five seed processes, reusing seed 101 meta-models, then render results.

    Each process retains the original four-thread CPU protocol. Subprocesses
    have explicit per-seed timeouts. References are prepared before workers to
    avoid concurrent cache creation. Results/logs never overwrite prior runs.
    """
    config = load_fisher_config(config_path)
    if workers not in (1, 2, 3) or timeout_seconds <= 0:
        raise ValueError("Use one to three workers and a positive per-seed timeout")
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    _write_json(output / "config.json", config.as_dict(), exclusive=True)
    with zipfile.ZipFile(output / "source.zip", "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(Path(__file__).parent.glob("*.py")):
            archive.write(path, arcname=f"src/amortized_pinn/{path.name}")
    root = Path(__file__).resolve().parents[2]
    commit = (
        subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False
        ).stdout.strip()
        or None
    )
    _write_json(
        output / "manifest.json",
        {
            "experiment": "fisher_five_seed_matched_depth",
            "seeds": SEEDS,
            "depths": DEPTHS,
            "recorded_steps": recorded_steps(config),
            "source_seed101": str(source_seed101),
            "source_snapshot": "source.zip",
            "git_commit": commit,
            "config": config.as_dict(),
            "workers": workers,
            "timeout_seconds_per_seed": timeout_seconds,
            "pid": os.getpid(),
            "started_at": datetime.now(UTC).isoformat(),
            "statistics": "Equal mean over H1-H4 and u/v within seed; then mean and sample SD",
            "field_maps": "H1 ground truth beside seed-mean absolute errors at each depth",
        },
        exclusive=True,
    )
    completed: list[int] = []

    def cohort_status(status: str, **extra: Any) -> None:
        _write_json(
            output / "status.json",
            {
                "status": status,
                "completed_seeds": sorted(completed),
                "elapsed_seconds": time.perf_counter() - start,
                "updated_at": datetime.now(UTC).isoformat(),
                **extra,
            },
        )

    def worker(seed: int) -> int:
        args = [
            sys.executable,
            "-m",
            "amortized_pinn.fisher_hop_replication",
            "seed",
            "--config",
            str(config_path),
            "--output",
            str(output / f"seed-{seed}"),
            "--reference-cache",
            str(reference_cache),
            "--seed",
            str(seed),
        ]
        if seed == 101:
            args.extend(["--meta-source", str(source_seed101)])
        with (output / f"seed-{seed}.log").open("x", encoding="utf-8") as log:
            result = subprocess.run(
                args, stdout=log, stderr=subprocess.STDOUT, timeout=timeout_seconds, check=False
            )
        if result.returncode:
            raise RuntimeError(f"Seed {seed} exited with status {result.returncode}")
        return seed

    try:
        cohort_status("running", stage="reference_preparation")
        prepare_fisher_references(config, reference_cache)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(worker, seed) for seed in SEEDS]
            for future in as_completed(futures):
                completed.append(future.result())
                cohort_status("running", stage="seed_replication")
        cohort_status("running", stage="rendering")
        from .fisher_hop_ensemble_plots import render_ensemble

        render_ensemble(output)
        cohort_status("complete", stage="complete")
    except BaseException as exc:
        cohort_status("failed", exception=type(exc).__name__, message=str(exc))
        raise


def main() -> None:
    """Execute a single seed or the bounded five-seed replication cohort."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("seed", "cohort"):
        child = subparsers.add_parser(name)
        child.add_argument("--config", type=Path, required=True)
        child.add_argument("--output", type=Path, required=True)
        child.add_argument("--reference-cache", type=Path, required=True)
        if name == "seed":
            child.add_argument("--seed", type=int, required=True)
            child.add_argument("--meta-source", type=Path)
        else:
            child.add_argument("--source-seed101", type=Path, required=True)
            child.add_argument("--workers", type=int, default=3)
            child.add_argument("--timeout-seconds", type=int, default=10800)
    args = parser.parse_args()
    if args.command == "seed":
        run_seed(
            load_fisher_config(args.config),
            args.output.resolve(),
            args.reference_cache.resolve(),
            args.seed,
            meta_source=args.meta_source,
        )
    else:
        run_cohort(
            args.config.resolve(),
            args.output.resolve(),
            args.reference_cache.resolve(),
            args.source_seed101.resolve(),
            workers=args.workers,
            timeout_seconds=args.timeout_seconds,
        )


if __name__ == "__main__":
    main()
