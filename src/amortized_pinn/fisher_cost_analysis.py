"""Seed-level accuracy and censored steps-to-tau analysis for Fisher experiments.

Each independent training seed is a replication unit; its four held cases have
equal weight. Runtime comparisons use only runs on the same device/software
stack. Unattained accuracy targets remain censored rather than being imputed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

SEEDS = (101, 202, 303, 404, 505)
STEPS = (0, 500, 3000)
THRESHOLDS = (0.1, 0.01, 0.005)


def mean_sd(values: list[float]) -> dict[str, float]:
    """Return mean and sample SD of at least two finite independent seed values."""
    array = np.asarray(values, dtype=np.float64)
    if array.size < 2 or not np.isfinite(array).all():
        raise ValueError("Require at least two finite seed-level values")
    return {"mean": float(array.mean()), "sample_sd": float(array.std(ddof=1))}


def read_complete(path: Path) -> dict[str, Any]:
    """Read one completed full-budget unit; reject pilots and incomplete runs."""
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["status"] != "complete" or record.get("pilot", False):
        raise ValueError(f"Not completed formal evidence: {path}")
    if len(record["deployments"]) != 4:
        raise ValueError("Require all four held Fisher cases")
    return record


def accuracy_summary(
    root: Path, methods: tuple[str, ...] = ("scratch", "iwata", "graph_m2")
) -> dict[str, Any]:
    """Summarize complete five-seed arms from one hardware/software cohort."""
    result: dict[str, Any] = {}
    environment = None
    for method in methods:
        seed_rows = []
        for seed in SEEDS:
            record = read_complete(root / f"{method}-seed-{seed}" / "result.json")
            evaluations = [row["evaluations"] for row in record["deployments"]]
            if record["seed"] != seed or record["arm"] != method:
                raise ValueError("Method or seed does not match its directory")
            if environment is None:
                environment = record["environment"]
            if record["environment"] != environment:
                raise ValueError("Accuracy comparisons require the same hardware/software")
            if any(history[-1]["step"] != 3000 for history in evaluations):
                raise ValueError("Accuracy comparison requires 3000 completed target steps")
            row = {"seed": seed, "checkpoints": {}, "physics_checkpoints": {}}
            for step in STEPS:
                errors = [
                    next(x["relative_l2"] for x in history if x["step"] == step)
                    for history in evaluations
                ]
                row["checkpoints"][str(step)] = {
                    "case_errors": errors,
                    "mean": float(np.mean(errors)),
                }
                losses = [
                    next(x["physics_loss"] for x in history if x["step"] == step)
                    for history in evaluations
                ]
                row["physics_checkpoints"][str(step)] = {
                    "case_losses": losses,
                    "mean": float(np.mean(losses)),
                }
            row["steps_to_tau"] = {}
            for threshold in THRESHOLDS:
                hits = [
                    next((x["step"] for x in history if x["relative_l2"] <= threshold), None)
                    for history in evaluations
                ]
                successful = [step for step in hits if step is not None]
                row["steps_to_tau"][str(threshold)] = {
                    "case_steps": hits,
                    "reach_count": len(successful),
                    "median_successful_steps": float(np.median(successful)) if successful else None,
                }
            seed_rows.append(row)
        result[method] = {
            "seeds": seed_rows,
            "checkpoints": {
                str(step): mean_sd([r["checkpoints"][str(step)]["mean"] for r in seed_rows])
                for step in STEPS
            },
            "physics_checkpoints": {
                str(step): mean_sd([r["physics_checkpoints"][str(step)]["mean"] for r in seed_rows])
                for step in STEPS
            },
        }
    return result


def paired_break_even(
    method: dict[str, Any], scratch: dict[str, Any], threshold: float
) -> dict[str, Any]:
    """Calculate one seed's common-accuracy cost over four equally weighted cases.

    Both methods can retain a task-independent model template. Their one-time costs
    are model setup plus meta-training, and each query pays encoding, copying, and
    optimizer time. Diagnostic evaluations/reference generation are excluded and
    reported separately. A finite break-even needs all cases to hit and positive
    mean query-time savings. Times are seconds; the return value is a query count.
    """
    if method["seed"] != scratch["seed"] or method["environment"] != scratch["environment"]:
        raise ValueError("Pairing requires the same seed, hardware, precision, and software")
    key = str(threshold)
    if [d["task_id"] for d in method["deployments"]] != [
        d["task_id"] for d in scratch["deployments"]
    ]:
        raise ValueError("Pairing requires the same ordered held cases")
    counts = [
        sum(d["thresholds"][key]["reached"] for d in r["deployments"]) for r in (method, scratch)
    ]
    result: dict[str, Any] = {
        "seed": method["seed"],
        "reach_count": counts[0],
        "scratch_reach_count": counts[1],
        "break_even_queries": None,
    }
    if counts != [4, 4]:
        result["reason"] = "threshold_censored"
        return result
    query_times = []
    for record in (method, scratch):
        query_times.append(
            float(
                np.mean(
                    [
                        d["encode_seconds"]
                        + d["copy_seconds"]
                        + d["thresholds"][key]["optimizer_seconds"]
                        for d in record["deployments"]
                    ]
                )
            )
        )
    extra_offline = method["setup_seconds"] + method["meta_seconds"] - scratch["setup_seconds"]
    saving = query_times[1] - query_times[0]
    result.update(
        query_seconds=query_times[0],
        scratch_query_seconds=query_times[1],
        extra_offline_seconds=extra_offline,
        query_saving_seconds=saving,
    )
    if saving <= 0:
        result["reason"] = "no_positive_query_saving"
    else:
        # A one-ULP correction avoids rounding an integer quotient up after subtraction.
        ratio = math.nextafter(extra_offline / saving, -math.inf)
        result.update(break_even_queries=max(0, math.ceil(ratio)), reason="measured")
    return result


def timing_summary(root: Path) -> dict[str, Any]:
    """Aggregate a complete five-seed, three-arm isolated timing cohort."""
    records = {
        (arm, seed): read_complete(root / f"{arm}-seed-{seed}" / "result.json")
        for arm in ("iwata", "graph_m2", "scratch")
        for seed in SEEDS
    }
    for record in records.values():
        if record["adaptation_steps"] != 3000 or record["meta_steps"] not in (0, 3000):
            raise ValueError("Timing evidence must use the complete locked budgets")
    result: dict[str, Any] = {}
    for arm in ("iwata", "graph_m2", "scratch"):
        cohort = [records[arm, seed] for seed in SEEDS]
        entry: dict[str, Any] = {
            "environment": cohort[0]["environment"],
            "meta_seconds": mean_sd([r["meta_seconds"] for r in cohort]),
            "mean_final_error": mean_sd(
                [
                    float(np.mean([d["evaluations"][-1]["relative_l2"] for d in r["deployments"]]))
                    for r in cohort
                ]
            ),
            "thresholds": {},
        }
        for threshold in THRESHOLDS:
            seed_data = []
            for record in cohort:
                hit_rows = [
                    d for d in record["deployments"] if d["thresholds"][str(threshold)]["reached"]
                ]
                seed_data.append(
                    {
                        "seed": record["seed"],
                        "reach_count": len(hit_rows),
                        "median_successful_steps": float(
                            np.median([d["thresholds"][str(threshold)]["step"] for d in hit_rows])
                        )
                        if hit_rows
                        else None,
                    }
                )
            entry["thresholds"][str(threshold)] = {
                "reach_count": sum(row["reach_count"] for row in seed_data),
                "deployments": 20,
                "seeds": seed_data,
            }
            if arm != "scratch":
                entry["thresholds"][str(threshold)]["break_even_by_seed"] = [
                    paired_break_even(records[arm, seed], records["scratch", seed], threshold)
                    for seed in SEEDS
                ]
        result[arm] = entry
    return result


def main() -> None:
    """Write complete-cohort analysis to one new JSON file, never partial evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-root", type=Path)
    parser.add_argument("--timing-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {
        "accuracy": accuracy_summary(args.timing_root),
        "timing": timing_summary(args.timing_root),
        "seeds": SEEDS,
        "checkpoints": STEPS,
    }
    if args.cpu_root is not None:
        result["cpu_iwata"] = accuracy_summary(args.cpu_root, ("iwata",))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
