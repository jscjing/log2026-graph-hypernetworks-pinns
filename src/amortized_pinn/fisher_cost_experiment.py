"""Timed physics-only Fisher comparison: graph, scratch, and Iwata-style decoder.

Reuses the locked task distribution, reference checks, and CPU sampling streams.
Float32 compute runs on CPU or CUDA without AMP. Timing separates model setup,
meta-training, target encoding/copying, optimizer work, and reference evaluation.
References never select checkpoints or stop optimization. Output directories are
exclusive; only H1 fields at 0/500/final and one meta checkpoint are retained.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from .fisher_experiments import build_fisher_model, load_fisher_config, prepare_fisher_references
from .fisher_hop_sweep import field_errors
from .fisher_protocols import (
    FisherInstance,
    make_fisher_descriptor,
    make_fisher_hard_initial_transform,
    sample_grouped_fisher_draw,
)
from .ir import PDESpec
from .iwata_fisher import build_iwata, polynomial_coefficients
from .physics import evaluate_residuals
from .replication import derive_seed
from .sampling import sample_xt_physics_batch

ARMS = ("iwata", "graph_m2", "scratch")
THRESHOLDS = (0.1, 0.01, 0.005)


def synchronized_time(device: torch.device) -> float:
    """Return monotonic seconds after pending CUDA work has completed."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def residual_loss(model: nn.Module, latent: Tensor, spec: PDESpec, points: Tensor) -> Tensor:
    """Mean squared residual over points and both equations, with hard conditions.

    Points are float32 [n,2] in (x,t) order; the latent shape is model-specific.
    The scalar retains autograd for both model parameters and latent/encoder outputs.
    """
    coordinates = points.detach().clone().requires_grad_(True)
    fields = make_fisher_hard_initial_transform()(model(coordinates, latent), coordinates)
    value = evaluate_residuals(spec, coordinates, fields).square().mean()
    if not bool(torch.isfinite(value)):
        raise FloatingPointError("Non-finite Fisher physics loss")
    return value


def optimization_step(
    loss: Tensor, optimizer: torch.optim.Optimizer, parameters: list[Tensor]
) -> None:
    """Backpropagate and take one Adam step after checking all gradient norms."""
    loss.backward()
    nn.utils.clip_grad_norm_(parameters, 10.0, error_if_nonfinite=True)
    optimizer.step()


def predict(model: nn.Module, latent: Tensor, x: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Return float64 [time,space,2] predictions from float32 model arithmetic."""
    points = torch.tensor(
        np.column_stack((np.tile(x, len(t)), np.repeat(t, len(x)))),
        dtype=torch.float32,
        device=latent.device,
    )
    transform = make_fisher_hard_initial_transform()
    with torch.no_grad():
        fields = torch.cat([transform(model(p, latent), p) for p in points.split(32768)])
    values = fields.cpu().double().numpy().reshape(len(t), len(x), 2)
    if not np.isfinite(values).all():
        raise FloatingPointError("Non-finite predicted fields")
    return values


def write_record(path: Path, record: dict[str, Any]) -> None:
    """Atomically replace this run's finite JSON status/result file."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def threshold_times(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Return first scheduled hits, preserving failures as null rather than a budget hit."""
    result = {}
    for threshold in THRESHOLDS:
        hit = next((row for row in rows if row["relative_l2"] <= threshold), None)
        result[str(threshold)] = {
            "reached": hit is not None,
            "step": hit["step"] if hit is not None else None,
            "optimizer_seconds": hit["optimizer_seconds"] if hit is not None else None,
        }
    return result


def run_unit(
    config_path: Path,
    output: Path,
    reference_cache: Path,
    *,
    arm: str,
    seed: int,
    device_name: str,
    width: int = 82,
    steps: int | None = None,
    timeout_seconds: float = 10800,
) -> dict[str, Any]:
    """Run one seed and all H1--H4 cases with compact, exclusive outputs.

    ``steps`` bounds both phases for a timing pilot; None uses the locked 3000/3000
    budgets. A pilot is labeled and is not eligible as formal accuracy evidence.
    The timeout includes references and evaluation. Parameter initialization and all
    training draws have explicit, separate seeds. No warm-up updates alter the run.
    """
    if arm not in ARMS or (steps is not None and steps <= 0) or timeout_seconds <= 0:
        raise ValueError("Invalid arm, pilot steps, or timeout")
    config = load_fisher_config(config_path)
    if seed not in config.training_seeds:
        raise ValueError("Seed is outside the declared cohort")
    device = torch.device(device_name)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Use CPU or CUDA float32")
    torch.set_num_threads(config.torch_num_threads if device.type == "cpu" else 1)
    torch.use_deterministic_algorithms(True)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    output.mkdir(parents=True, exist_ok=False)
    start = synchronized_time(device)
    config_root = Path(__file__).resolve().parents[2]
    version = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=config_root, capture_output=True, text=True, check=False
    )
    record: dict[str, Any] = {
        "status": "running",
        "arm": arm,
        "seed": seed,
        "pilot": steps is not None,
        "config": config.as_dict(),
        "meta_steps": 0 if arm == "scratch" else (steps or config.meta_training.steps),
        "adaptation_steps": steps or config.deployment.steps,
        "thresholds": THRESHOLDS,
        "source_commit": version.stdout.strip() if version.returncode == 0 else None,
        "implementation_version": "fisher-iwata-cost-v1",
        "environment": {
            "platform": platform.platform(),
            "torch": torch.__version__,
            "device": str(device),
            "dtype": "float32",
            "threads": torch.get_num_threads(),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        },
        "pid": os.getpid(),
        "deployments": [],
    }

    def progress(stage: str, step: int) -> None:
        if time.perf_counter() - start > timeout_seconds:
            raise TimeoutError("Fisher experiment exceeded its declared wall-clock bound")
        record.update(stage=stage, step=step, elapsed_seconds=time.perf_counter() - start)
        write_record(output / "result.json", record)
        print(
            json.dumps(
                {key: record[key] for key in ("arm", "seed", "stage", "step", "elapsed_seconds")}
            ),
            flush=True,
        )

    try:
        progress("reference", 0)
        references = prepare_fisher_references(config, reference_cache)
        record["reference_seconds"] = synchronized_time(device) - start
        setup = synchronized_time(device)
        if arm == "iwata":
            model_seed = derive_seed(seed, "fisher-clean-room", "model", "iwata")
            model, encoder = build_iwata(width, model_seed, device)
            record["iwata_width"] = width
        else:
            bundle = build_fisher_model(config, arm, seed, device=device)
            model = bundle.backbone
            model_seed = bundle.model_seed
            encoder = bundle.descriptor_model.encoder if bundle.descriptor_model else None

        def descriptor(spec: PDESpec) -> Any:
            if arm == "iwata":
                return polynomial_coefficients(spec, device=device)
            return make_fisher_descriptor(spec, "graph", dtype=torch.float32, device=device)

        record["model_seed"] = model_seed
        record["parameters"] = {
            "solver": sum(p.numel() for p in model.parameters()),
            "encoder": sum(p.numel() for p in encoder.parameters()) if encoder else 0,
        }
        record["setup_seconds"] = synchronized_time(device) - setup
        record["meta_seconds"] = 0.0
        record["meta_trace"] = []
        if encoder is not None:
            parameters = list(model.parameters()) + list(encoder.parameters())
            optimizer = torch.optim.Adam(parameters, lr=config.meta_training.learning_rate)
            generator = torch.Generator().manual_seed(
                derive_seed(seed, "fisher-clean-room", "meta-stream")
            )
            segment = synchronized_time(device)
            for step in range(1, record["meta_steps"] + 1):
                draw = sample_grouped_fisher_draw(
                    n_interior=config.meta_training.n_interior,
                    generator=generator,
                    dtype=torch.float32,
                    device=device,
                )
                optimizer.zero_grad(set_to_none=True)
                losses = []
                for instance in draw.instances:
                    spec = instance.specification()
                    losses.append(
                        residual_loss(
                            model, encoder(descriptor(spec)), spec, draw.collocation.interior
                        )
                    )
                loss = torch.stack(losses).mean()
                optimization_step(loss, optimizer, parameters)
                if step % 100 == 0 or step == record["meta_steps"]:
                    record["meta_seconds"] += synchronized_time(device) - segment
                    record["meta_trace"].append(
                        {"step": step, "physics_loss": float(loss.detach())}
                    )
                    progress("meta_training", step)
                    segment = synchronized_time(device)
            with (output / "meta.pt").open("xb") as stream:
                torch.save(
                    {
                        "solver": model.state_dict(),
                        "encoder": encoder.state_dict(),
                        "arm": arm,
                        "seed": seed,
                        "width": width,
                    },
                    stream,
                )
        for case_index, prepared in enumerate(references, 1):
            task: FisherInstance = prepared.task
            spec = task.specification()
            solution = prepared.solution
            encode_start = synchronized_time(device)
            with torch.no_grad():
                initial = (
                    encoder(descriptor(spec))
                    if encoder
                    else torch.full(
                        (2, config.model.hidden_layers, config.model.backbone_width),
                        config.model.scratch_code_initial_value,
                        device=device,
                    )
                )
            encode_seconds = synchronized_time(device) - encode_start
            copy_start = synchronized_time(device)
            adapted = copy.deepcopy(model)
            latent = nn.Parameter(initial.detach().clone())
            parameters = list(adapted.parameters()) + [latent]
            optimizer = torch.optim.Adam(parameters, lr=config.deployment.learning_rate)
            copy_seconds = synchronized_time(device) - copy_start
            generator = torch.Generator().manual_seed(
                derive_seed(seed, "fisher-clean-room", "deployment-stream", task.task_id)
            )
            row: dict[str, Any] = {
                "case": f"H{case_index}",
                "task_id": task.task_id,
                "encode_seconds": encode_seconds,
                "copy_seconds": copy_seconds,
                "optimizer_seconds": 0.0,
                "evaluation_seconds": 0.0,
                "evaluations": [],
            }
            snapshots = []
            snapshot_steps = sorted(
                {0, min(500, record["adaptation_steps"]), record["adaptation_steps"]}
            )

            segment = synchronized_time(device)
            for step in range(record["adaptation_steps"] + 1):
                if step:
                    batch = sample_xt_physics_batch(
                        n_interior=config.deployment.n_interior,
                        n_initial=0,
                        n_periodic=0,
                        x_bounds=(0.0, 1.0),
                        t_bounds=(0.0, 1.0),
                        generator=generator,
                        dtype=torch.float32,
                        device=device,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    loss = residual_loss(adapted, latent, spec, batch.interior)
                    optimization_step(loss, optimizer, parameters)
                if step % 100 == 0 or step == record["adaptation_steps"]:
                    if step:
                        row["optimizer_seconds"] += synchronized_time(device) - segment
                    evaluation_start = synchronized_time(device)
                    fields = predict(adapted, latent, solution.x, solution.t)
                    metrics = field_errors(fields, solution.fields)
                    fixed = (torch.arange(32, dtype=torch.float32, device=device) + 0.5) / 32
                    tt, xx = torch.meshgrid(fixed, fixed, indexing="ij")
                    fixed_points = torch.stack((xx.flatten(), tt.flatten()), dim=1)
                    measured_loss = float(
                        residual_loss(adapted, latent, spec, fixed_points).detach()
                    )
                    row["evaluation_seconds"] += synchronized_time(device) - evaluation_start
                    row["evaluations"].append(
                        {
                            "step": step,
                            "optimizer_seconds": row["optimizer_seconds"],
                            "physics_loss": measured_loss,
                            **metrics,
                        }
                    )
                    if case_index == 1 and step in snapshot_steps:
                        snapshots.append(fields[::2, ::2].astype(np.float32))
                    row["thresholds"] = threshold_times(row["evaluations"])
                    record["current_case"] = row
                    progress(f"adaptation_H{case_index}", step)
                    segment = synchronized_time(device)
            row["thresholds"] = threshold_times(row["evaluations"])
            record["deployments"].append(row)
            record.pop("current_case", None)
            if case_index == 1:
                with (output / "H1-fields.npz").open("xb") as stream:
                    np.savez_compressed(
                        stream,
                        steps=snapshot_steps,
                        x=solution.x[::2],
                        t=solution.t[::2],
                        reference=solution.fields[::2, ::2].astype(np.float32),
                        predictions=np.stack(snapshots),
                    )
        record["status"] = "complete"
        progress("complete", record["adaptation_steps"])
        return record
    except BaseException as exc:
        record.update(status="failed", exception=type(exc).__name__, message=str(exc))
        write_record(output / "result.json", record)
        raise


def main() -> None:
    """CLI for one bounded run; filesystem locations are supplied by the caller."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-cache", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--width", type=int, default=82)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--timeout-seconds", type=float, default=10800)
    args = parser.parse_args()
    run_unit(
        args.config,
        args.output,
        args.reference_cache,
        arm=args.arm,
        seed=args.seed,
        device_name=args.device,
        width=args.width,
        steps=args.steps,
        timeout_seconds=args.timeout_seconds,
    )


if __name__ == "__main__":
    main()
