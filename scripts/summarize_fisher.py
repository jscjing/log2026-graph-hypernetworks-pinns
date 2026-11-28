#!/usr/bin/env python3
"""Create a hierarchical seed-level summary from raw Fisher result JSON files."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from amortized_pinn.fisher_experiments import FISHER_ARMS, summarize_fisher_results


def _parser() -> argparse.ArgumentParser:
    """Build the strict result-selection command-line parser."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="directory containing raw <arm>--seed-<seed>.json files",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--arm",
        action="append",
        choices=FISHER_ARMS,
        help="include one arm; repeat to include more than one",
    )
    parser.add_argument(
        "--seed",
        action="append",
        type=int,
        help="include one independent training seed; repeat to include more than one",
    )
    return parser


def _load_records(
    directory: Path,
    *,
    arms: tuple[str, ...] | None,
    training_seeds: tuple[int, ...] | None,
) -> list[Mapping[str, object]]:
    """Read and filter complete raw records without mutating their directory."""

    if not directory.is_dir():
        raise NotADirectoryError(f"Fisher input must be a directory: {directory}")
    if arms is not None and (not arms or len(set(arms)) != len(arms)):
        raise ValueError("Arm filters must be non-empty and unique")
    if training_seeds is not None and (
        not training_seeds or len(set(training_seeds)) != len(training_seeds)
    ):
        raise ValueError("Seed filters must be non-empty and unique")

    candidates: list[Mapping[str, object]] = []
    available_arms: set[str] = set()
    available_seeds: set[int] = set()
    cohort: tuple[str, str, str, str] | None = None
    configured_arms: tuple[str, ...] | None = None
    configured_seeds: tuple[int, ...] | None = None
    held_task_ids: tuple[str, ...] | None = None
    for path in sorted(directory.glob("*--seed-*.json")):
        with path.open("r", encoding="utf-8") as stream:
            value = json.load(stream)
        if not isinstance(value, Mapping):
            raise TypeError(f"Raw Fisher result must be a JSON object: {path}")
        record = cast(Mapping[str, object], value)
        arm = record.get("arm")
        seed = record.get("training_seed")
        if not isinstance(arm, str) or isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError(f"Raw Fisher identity is malformed: {path}")
        if path.name != f"{arm}--seed-{seed}.json":
            raise ValueError(f"Filename and raw Fisher identity disagree: {path}")

        protocol_id = record.get("protocol_id")
        config_sha256 = record.get("config_sha256")
        reference_sha256 = record.get("reference_bank_sha256")
        code = record.get("code")
        config = record.get("config")
        if not all(
            isinstance(item, str) and item
            for item in (protocol_id, config_sha256, reference_sha256)
        ):
            raise TypeError(f"Raw Fisher cohort hashes are malformed: {path}")
        if not isinstance(code, Mapping) or not isinstance(code.get("sha256"), str):
            raise TypeError(f"Raw Fisher code identity is malformed: {path}")
        if not isinstance(config, Mapping):
            raise TypeError(f"Raw Fisher config is malformed: {path}")
        config_arm_values = config.get("arms")
        config_seed_values = config.get("training_seeds")
        if not isinstance(config_arm_values, list) or not all(
            isinstance(item, str) for item in config_arm_values
        ):
            raise TypeError(f"Raw Fisher configured arms are malformed: {path}")
        if not isinstance(config_seed_values, list) or not all(
            isinstance(item, int) and not isinstance(item, bool) for item in config_seed_values
        ):
            raise TypeError(f"Raw Fisher configured seeds are malformed: {path}")

        deployments = record.get("deployments")
        if not isinstance(deployments, list) or len(deployments) != 4:
            raise ValueError(f"Raw Fisher record must contain four held tasks: {path}")
        current_task_ids: list[str] = []
        for deployment in deployments:
            if not isinstance(deployment, Mapping) or not isinstance(
                deployment.get("task_id"), str
            ):
                raise TypeError(f"Raw Fisher held-task identity is malformed: {path}")
            current_task_ids.append(cast(str, deployment["task_id"]))

        current_cohort = (
            cast(str, protocol_id),
            cast(str, config_sha256),
            cast(str, reference_sha256),
            cast(str, code["sha256"]),
        )
        current_arms = tuple(cast(list[str], config_arm_values))
        current_seeds = tuple(cast(list[int], config_seed_values))
        current_tasks = tuple(current_task_ids)
        if cohort is None:
            cohort = current_cohort
            configured_arms = current_arms
            configured_seeds = current_seeds
            held_task_ids = current_tasks
        elif (
            current_cohort != cohort
            or current_arms != configured_arms
            or current_seeds != configured_seeds
            or current_tasks != held_task_ids
        ):
            raise ValueError(
                "Raw Fisher records mix configs, code revisions, references, or held tasks"
            )
        available_arms.add(arm)
        available_seeds.add(seed)
        candidates.append(record)
    if not candidates or configured_arms is None or configured_seeds is None:
        raise ValueError("No raw Fisher records were found")
    if arms is not None and not set(arms).issubset(available_arms):
        missing = sorted(set(arms) - available_arms)
        raise ValueError(f"Requested arms have no raw records: {missing}")
    if training_seeds is not None and not set(training_seeds).issubset(available_seeds):
        missing = sorted(set(training_seeds) - available_seeds)
        raise ValueError(f"Requested seeds have no raw records: {missing}")
    selected_arms = configured_arms if arms is None else arms
    selected_seeds = configured_seeds if training_seeds is None else training_seeds
    records = [
        record
        for record in candidates
        if record["arm"] in selected_arms and cast(int, record["training_seed"]) in selected_seeds
    ]
    if not records:
        raise ValueError("No raw Fisher records match the requested filters")
    actual_identities = {
        (cast(str, record["arm"]), cast(int, record["training_seed"])) for record in records
    }
    expected_identities = {(arm, seed) for arm in selected_arms for seed in selected_seeds}
    if actual_identities != expected_identities:
        missing = sorted(expected_identities - actual_identities)
        extra = sorted(actual_identities - expected_identities)
        raise ValueError(
            f"Filtered Fisher sweep is incomplete or duplicated: missing={missing}, extra={extra}"
        )
    return records


def _write_exclusive(path: Path, value: Mapping[str, object]) -> None:
    """Atomically create a finite JSON summary and refuse an existing target."""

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
                f"Refusing to overwrite existing summary: {destination}"
            ) from None
        temporary.unlink()
    finally:
        if temporary.exists():
            temporary.unlink()


def main(argv: list[str] | None = None) -> int:
    """Load filtered raw records and write one hierarchical JSON summary."""

    parser = _parser()
    arguments = parser.parse_args(argv)
    try:
        records = _load_records(
            arguments.input.resolve(),
            arms=None if arguments.arm is None else tuple(arguments.arm),
            training_seeds=(None if arguments.seed is None else tuple(arguments.seed)),
        )
        summary = summarize_fisher_results(records)
        _write_exclusive(arguments.output, summary)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
