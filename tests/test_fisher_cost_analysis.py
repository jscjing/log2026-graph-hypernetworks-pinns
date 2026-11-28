"""Censoring and common-accuracy cost arithmetic tests."""

import copy
import json
from pathlib import Path

import pytest

from amortized_pinn.fisher_cost_analysis import accuracy_summary, mean_sd, paired_break_even


def example(meta: float, optimizer: float) -> dict:
    """Return four deterministic synthetic case timings with one complete seed."""
    return {
        "seed": 101,
        "environment": {"device": "cpu"},
        "setup_seconds": 1.0,
        "meta_seconds": meta,
        "deployments": [
            {
                "task_id": f"H{i}",
                "encode_seconds": 0.1,
                "copy_seconds": 0.1,
                "thresholds": {"0.1": {"reached": True, "optimizer_seconds": optimizer}},
            }
            for i in range(1, 5)
        ],
    }


def test_break_even_includes_setup_and_positive_saving() -> None:
    """100 seconds of extra pretraining / 5 saved seconds gives 20 queries."""
    result = paired_break_even(example(100, 5), example(0, 10), 0.1)
    assert result["break_even_queries"] == 20
    assert result["query_seconds"] == pytest.approx(5.2)


def test_censoring_does_not_impute_time() -> None:
    """One failed task blocks an unconditional repeated-query cost claim."""
    scratch = example(0, 10)
    scratch["deployments"][0]["thresholds"]["0.1"] = {"reached": False, "optimizer_seconds": None}
    result = paired_break_even(example(100, 5), scratch, 0.1)
    assert result["break_even_queries"] is None
    assert result["reason"] == "threshold_censored"


def test_slow_adaptation_has_no_positive_saving() -> None:
    result = paired_break_even(example(100, 11), example(0, 10), 0.1)
    assert result["break_even_queries"] is None
    assert result["reason"] == "no_positive_query_saving"


def test_wrong_hardware_is_not_pooled() -> None:
    scratch = copy.deepcopy(example(0, 10))
    scratch["environment"]["device"] = "cuda"
    with pytest.raises(ValueError, match="hardware"):
        paired_break_even(example(100, 5), scratch, 0.1)


def test_sample_sd_uses_independent_seed_means() -> None:
    assert mean_sd([1, 2, 3]) == {"mean": 2.0, "sample_sd": 1.0}


def test_accuracy_rejects_cross_version_pooling(tmp_path: Path) -> None:
    """A software change within the declared cohort prevents a direct comparison."""
    for seed, version in ((101, "2.4.1"), (202, "2.13.0")):
        record = {
            "arm": "iwata",
            "seed": seed,
            "status": "complete",
            "pilot": False,
            "environment": {"device": "cpu", "torch": version},
            "deployments": [
                {
                    "evaluations": [
                        {"step": step, "relative_l2": 0.01, "physics_loss": 1e-4}
                        for step in (0, 500, 3000)
                    ]
                }
                for _ in range(4)
            ],
        }
        directory = tmp_path / f"iwata-seed-{seed}"
        directory.mkdir()
        (directory / "result.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="hardware/software"):
        accuracy_summary(tmp_path, ("iwata",))
