#!/usr/bin/env python3
"""Run one CDR descriptor and training seed on a CPU or a single CUDA GPU."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import cast

from amortized_pinn.legacy_cdr_encoders import LegacyCDRArm
from amortized_pinn.legacy_cdr_meta_experiments import (
    LegacyCDRMetaExperimentConfig,
    load_legacy_cdr_meta_config,
    run_legacy_cdr_meta_unit,
)


def execution_config(path: Path, device: str) -> LegacyCDRMetaExperimentConfig:
    """Load a frozen CDR protocol and select its CPU or CUDA execution form.

    Scientific parameters, seed registries, sampling and update budgets are
    preserved. CUDA uses the execution profile recorded in the paper's CDR
    results. No files are written by this function.
    """
    config = load_legacy_cdr_meta_config(path)
    if device == "cpu":
        if config.device != "cpu":
            raise ValueError("Select a CPU source configuration for CPU execution")
        return config
    if device != "cuda":
        raise ValueError("Device must be cpu or cuda")
    if config.profile == "new_rebuttal_evidence":
        profile, suffix = "dgx_cuda_replication", "-dgx-cuda-replication"
    elif config.profile == "implementation_smoke":
        profile, suffix = "implementation_smoke", "-dgx-cuda-smoke"
    else:
        raise ValueError("CUDA execution requires a paper evidence or smoke configuration")
    return replace(
        config,
        profile=profile,
        device="cuda:0",
        experiment_name=config.experiment_name + suffix,
    )


def main() -> None:
    """Validate exact inputs, execute one unit, and print its identity."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--arm", choices=("vector", "set", "graph"), required=True)
    parser.add_argument("--training-seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    arguments = parser.parse_args()
    config = execution_config(arguments.config, arguments.device)
    result = run_legacy_cdr_meta_unit(
        config,
        cast(LegacyCDRArm, arguments.arm),
        arguments.training_seed,
        arguments.output,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "arm": result["arm"],
                "training_seed": result["training_seed"],
                "output": str(arguments.output),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
