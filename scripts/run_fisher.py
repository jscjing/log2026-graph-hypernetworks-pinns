#!/usr/bin/env python3
"""Run Fisher--KPP experiments for selected methods and training seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from amortized_pinn.fisher_experiments import (
    FISHER_SUPPORTED_ARMS,
    build_fisher_run_plan,
    load_fisher_config,
    run_one_arm_seed,
)


def _parser() -> argparse.ArgumentParser:
    """Build the strict command-line parser shared by tests and execution."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="directory receiving one exclusive JSON file per arm/training seed",
    )
    parser.add_argument(
        "--arm",
        action="append",
        choices=FISHER_SUPPORTED_ARMS,
        help="configured arm to run; repeat to select more than one",
    )
    parser.add_argument(
        "--seed",
        action="append",
        type=int,
        help="configured independent training seed; repeat to select more than one",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "return completed units idempotently and retry failed/paused units from "
            "the start with identical seeds while preserving every prior attempt"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Validate filters and execute each selected arm/seed as one fresh run unit."""

    parser = _parser()
    arguments = parser.parse_args(argv)
    try:
        config = load_fisher_config(arguments.config)
        plan = build_fisher_run_plan(
            config,
            arms=arguments.arm,
            training_seeds=arguments.seed,
        )
        output_directory = arguments.output.resolve()
        if output_directory.exists() and not output_directory.is_dir():
            raise NotADirectoryError(f"Fisher output must be a directory: {output_directory}")
        output_directory.mkdir(parents=True, exist_ok=True)
        failures: list[dict[str, object]] = []
        for unit in plan:
            output_path = output_directory / unit.output_name
            try:
                result = run_one_arm_seed(
                    config,
                    unit.arm,
                    unit.training_seed,
                    output_path,
                    resume=arguments.resume,
                )
            except Exception as exc:  # The runner has already persisted failure details.
                failure = {
                    "arm": unit.arm,
                    "training_seed": unit.training_seed,
                    "output": str(output_path),
                    "status": "failed",
                    "exception_class": type(exc).__name__,
                    "message": str(exc),
                }
                failures.append(failure)
                print(json.dumps(failure, sort_keys=True, allow_nan=False))
                continue
            print(
                json.dumps(
                    {
                        "arm": unit.arm,
                        "training_seed": unit.training_seed,
                        "output": str(output_path),
                        "status": result["status"],
                        "result_sha256": result["result_sha256"],
                    },
                    sort_keys=True,
                    allow_nan=False,
                )
            )
        if failures:
            return 1
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
