"""Strict-boundary, RNG, execution, and reducer tests for legacy CDR meta runs."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import amortized_pinn.legacy_cdr_meta_experiments as legacy_meta
from amortized_pinn.legacy_cdr_backbone import (
    LegacyCDRBackbone,
    configure_legacy_cdr_deployment,
    legacy_cdr_deployment_codes,
)
from amortized_pinn.legacy_cdr_meta_experiments import (
    LegacyCDRMetaExperimentConfig,
    load_legacy_cdr_meta_config,
    preflight_legacy_cdr_matched_high_reaction,
    preflight_legacy_cdr_matched_pair,
    preflight_legacy_cdr_meta_config,
    preflight_legacy_cdr_reliable_five_to_two,
    run_legacy_cdr_meta_unit,
    summarize_legacy_cdr_meta_results,
)
from amortized_pinn.reference import CDRReferenceSolution

CONFIG_DIRECTORY = Path(__file__).parents[1] / "configs"
SMOKE_CONFIG = Path(__file__).parent / "configs/cdr_single_task.json"
HIGH_ALL7_EVIDENCE = CONFIG_DIRECTORY / "cdr_all_structures.json"
HIGH_FIVE_TO_TWO_EVIDENCE = CONFIG_DIRECTORY / "cdr_high_reaction.json"
RELIABLE_FIVE_TO_TWO_EVIDENCE = CONFIG_DIRECTORY / "cdr_low_reaction.json"
FIVE_TO_TWO_SMOKE = Path(__file__).parent / "configs/cdr_five_to_two.json"


def _raw(path: Path = SMOKE_CONFIG) -> dict[str, Any]:
    """Return a mutable independent JSON configuration mapping."""

    value = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def _fake_reference(
    _task: object,
    config: LegacyCDRMetaExperimentConfig,
) -> CDRReferenceSolution:
    """Return a deterministic nonzero exact-grid field for fast loop tests."""

    x = np.linspace(0.0, 1.0, config.reference_modes, endpoint=False, dtype=np.float64)
    t = np.linspace(0.0, 1.0, config.reference_times, dtype=np.float64)
    field = 1.0 + 0.1 * np.sin(2.0 * np.pi * x)[None, :] * np.exp(-t[:, None])
    return CDRReferenceSolution(
        x=x,
        t=t,
        u=np.asarray(field, dtype=np.float64),
        function_evaluations=0,
        jacobian_evaluations=0,
        lu_decompositions=0,
        message="test reference",
    )


def test_all_strict_submitted_configs_are_configuration_complete() -> None:
    expected = {
        "cdr_in_scope.json": ("in_scope", 9),
        "cdr_sampling_scheduled.json": ("scheduled", 9),
        "cdr_sampling_jitter.json": ("full_jitter", 9),
        "cdr_sampling_grid.json": ("grid_only", 15),
    }
    for filename, (protocol, unit_count) in expected.items():
        config = load_legacy_cdr_meta_config(CONFIG_DIRECTORY / filename)
        preflight = preflight_legacy_cdr_meta_config(config)
        assert config.protocol == protocol
        assert preflight["scientific_admission"] == "fresh_seed_replication"
        assert preflight["bitwise_historical_replay"] is False
        assert len(preflight["units"]) == unit_count
        assert config.task_limit is None

    smoke = load_legacy_cdr_meta_config(SMOKE_CONFIG)
    assert preflight_legacy_cdr_meta_config(smoke)["scientific_admission"] == (
        "implementation_only"
    )
    assert smoke.task_limit == 1


def test_strict_parser_rejects_scope_drift_and_unknown_fields() -> None:
    onset = _raw()
    onset["protocol"] = "onset"
    with pytest.raises(ValueError, match="onset, CCP, and Fisher are unavailable"):
        LegacyCDRMetaExperimentConfig.from_mapping(onset)

    unknown = _raw()
    unknown["model"]["mystery_layer"] = True
    with pytest.raises(ValueError, match="Unknown model key"):
        LegacyCDRMetaExperimentConfig.from_mapping(unknown)

    relu_in_layer = _raw()
    relu_in_layer["model"]["code_transform"] = "relu_in_coded_layer"
    with pytest.raises(ValueError, match="submitted_direct_code"):
        LegacyCDRMetaExperimentConfig.from_mapping(relu_in_layer)

    truncated_paper = _raw(CONFIG_DIRECTORY / "cdr_in_scope.json")
    truncated_paper["deployment"]["task_limit"] = 1
    with pytest.raises(ValueError, match="cannot truncate"):
        LegacyCDRMetaExperimentConfig.from_mapping(truncated_paper)


def test_deployment_registries_have_exact_16_and_19_tasks() -> None:
    in_scope = load_legacy_cdr_meta_config(CONFIG_DIRECTORY / "cdr_in_scope.json")
    scheduled = load_legacy_cdr_meta_config(CONFIG_DIRECTORY / "cdr_sampling_scheduled.json")
    in_scope_tasks = legacy_meta._deployment_tasks(in_scope)
    high_tasks = legacy_meta._deployment_tasks(scheduled)
    assert len(in_scope_tasks) == 16
    assert [group for group, _ in in_scope_tasks].count("seen_control") == 10
    assert [group for group, _ in in_scope_tasks].count("held_structure") == 6
    assert len(high_tasks) == 19
    assert [group for group, _ in high_tasks].count("high_reaction") == 12
    assert [group for group, _ in high_tasks].count("in_scope_control") == 7
    assert len({task.task_id for _, task in high_tasks}) == 19


def test_matched_cdr_configs_validate_declared_protocol() -> None:
    all_seven = load_legacy_cdr_meta_config(HIGH_ALL7_EVIDENCE)
    five_to_two = load_legacy_cdr_meta_config(HIGH_FIVE_TO_TWO_EVIDENCE)
    reliable = load_legacy_cdr_meta_config(RELIABLE_FIVE_TO_TWO_EVIDENCE)

    for config in (all_seven, five_to_two, reliable):
        preflight = preflight_legacy_cdr_meta_config(config)
        assert preflight["scientific_admission"] == "new_rebuttal_evidence"
        assert preflight["submitted_artifact"] is False
        assert preflight["evidence_lineage"] == "configured_protocol"
        assert len(preflight["units"]) == 30
        assert config.deployment_modes == ("full",)
        assert config.seeds_for("graph") == tuple(range(10))

    all_report = preflight_legacy_cdr_matched_high_reaction(all_seven)
    five_report = preflight_legacy_cdr_matched_high_reaction(five_to_two)
    pair = preflight_legacy_cdr_matched_pair(all_seven, five_to_two)
    assert all_report["training_structure_count"] == 7
    assert five_report["training_structure_count"] == 5
    assert all_report["deployment_contract"]["seen_structure_high_reaction_count"] == 4
    assert all_report["deployment_contract"]["held_structure_high_reaction_count"] == 8
    assert pair["identical_labelled_deployment_tasks"] is True
    assert pair["only_intended_difference"] == "meta_training_structure_coverage"

    smoke = load_legacy_cdr_meta_config(FIVE_TO_TWO_SMOKE)
    smoke_preflight = preflight_legacy_cdr_meta_config(smoke)
    assert smoke_preflight["scientific_admission"] == "implementation_only"
    assert smoke_preflight["evidence_lineage"] == "configured_protocol"
    assert smoke_preflight["historical_replay_applicable"] is False

    reliable_report = preflight_legacy_cdr_reliable_five_to_two(reliable)
    assert reliable_report["deployment_contract"]["seen_structure_reliable_range_count"] == 10
    assert reliable_report["deployment_contract"]["held_structure_reliable_range_count"] == 6

    drift = _raw(HIGH_FIVE_TO_TWO_EVIDENCE)
    drift["profile"] = "submitted_fresh_seed"
    with pytest.raises(ValueError, match="not-submitted profile"):
        LegacyCDRMetaExperimentConfig.from_mapping(drift)
    unpaired = _raw(HIGH_FIVE_TO_TWO_EVIDENCE)
    del unpaired["matched_pairing"]
    with pytest.raises(ValueError, match="pairing contract"):
        LegacyCDRMetaExperimentConfig.from_mapping(unpaired)


def test_matched_high_reaction_task_and_collocation_streams_are_step_paired() -> None:
    all_seven = load_legacy_cdr_meta_config(HIGH_ALL7_EVIDENCE)
    five_to_two = load_legacy_cdr_meta_config(HIGH_FIVE_TO_TWO_EVIDENCE)
    all_generator = np.random.default_rng(4)
    five_generator = np.random.default_rng(4)
    for step in (0, 8_000, 15_999, 23_999, 29_999):
        all_group = legacy_meta._meta_group(all_seven, step, all_generator)
        five_group = legacy_meta._meta_group(five_to_two, step, five_generator)
        assert five_group == all_group[:5]
        assert len(five_group) == 5
        assert all_generator.random() == five_generator.random()

    torch.manual_seed(17)
    for _ in range(7):
        legacy_meta._sample_batch(all_seven, torch.device("cpu"))
    all_state = torch.get_rng_state().clone()
    torch.manual_seed(17)
    for _ in range(5):
        legacy_meta._sample_batch(five_to_two, torch.device("cpu"))
    assert (
        legacy_meta._consume_matched_held_collocation_draws(
            five_to_two,
            torch.device("cpu"),
        )
        == 2
    )
    assert torch.equal(torch.get_rng_state(), all_state)

    all_tasks = legacy_meta._deployment_tasks(all_seven)
    five_tasks = legacy_meta._deployment_tasks(five_to_two)
    assert [(group, task.task_id) for group, task in all_tasks] == [
        (group, task.task_id) for group, task in five_tasks
    ]


def test_task_rng_is_arm_independent_and_curricula_consume_equal_draw_counts() -> None:
    in_scope = load_legacy_cdr_meta_config(CONFIG_DIRECTORY / "cdr_in_scope.json")
    first = legacy_meta._meta_group(in_scope, 0, np.random.default_rng(2))
    second = legacy_meta._meta_group(in_scope, 0, np.random.default_rng(2))
    assert [task.task_id for task in first] == [task.task_id for task in second]

    next_draws = []
    for filename in (
        "cdr_sampling_scheduled.json",
        "cdr_sampling_jitter.json",
        "cdr_sampling_grid.json",
    ):
        config = load_legacy_cdr_meta_config(CONFIG_DIRECTORY / filename)
        generator = np.random.default_rng(9)
        group = legacy_meta._meta_group(config, 0, generator)
        assert len(group) == 7
        next_draws.append(float(generator.random()))
    assert next_draws[0] == next_draws[1] == next_draws[2]


def test_full_and_frozen_deployment_parameter_counts_match_recovered_card() -> None:
    backbone = LegacyCDRBackbone()
    predicted = torch.ones(1, 3, 256, dtype=torch.float32)
    full_codes = legacy_cdr_deployment_codes(predicted, backbone)
    full = configure_legacy_cdr_deployment(backbone, full_codes, mode="full")
    assert sum(parameter.numel() for parameter in full) == 395_777

    frozen_backbone = LegacyCDRBackbone()
    frozen_codes = legacy_cdr_deployment_codes(predicted, frozen_backbone)
    frozen = configure_legacy_cdr_deployment(
        frozen_backbone,
        frozen_codes,
        mode="frozen_bases",
    )
    assert sum(parameter.numel() for parameter in frozen) == 1_793


def test_smoke_unit_seeds_once_continues_stream_and_never_overwrites(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_legacy_cdr_meta_config(SMOKE_CONFIG)
    output = tmp_path / "unit.json"
    original_manual_seed = torch.manual_seed
    calls: list[int] = []

    def recording_manual_seed(seed: int) -> torch.Generator:
        calls.append(seed)
        return original_manual_seed(seed)

    monkeypatch.setattr(torch, "manual_seed", recording_manual_seed)
    result = run_legacy_cdr_meta_unit(
        config,
        "vector",
        0,
        output,
        reference_callback=_fake_reference,
    )

    assert calls == [0]
    assert result["status"] == "complete"
    assert result["scientific_admission"] == "implementation_only"
    assert len(result["meta_trace"]) == 1
    assert len(result["deployments"]) == 2
    assert [row["deployment_mode"] for row in result["deployments"]] == [
        "full",
        "frozen_bases",
    ]
    for row in result["deployments"]:
        metrics = row["metrics"]
        assert "final" not in metrics
        assert "best_step" not in metrics
        assert metrics["n_tau"] in {0, 1}
        assert metrics["hit"] is metrics["reached"]
    assert json.loads(output.read_text(encoding="utf-8")) == result
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_legacy_cdr_meta_unit(
            config,
            "vector",
            0,
            output,
            reference_callback=_fake_reference,
        )


def test_paired_five_to_two_smoke_executes_without_training_held_structures(
    tmp_path: Path,
) -> None:
    config = load_legacy_cdr_meta_config(FIVE_TO_TWO_SMOKE)
    result = run_legacy_cdr_meta_unit(
        config,
        "vector",
        0,
        tmp_path / "five-to-two-smoke.json",
        reference_callback=_fake_reference,
    )
    assert result["scientific_admission"] == "implementation_only"
    assert result["submitted_artifact"] is False
    assert len(result["meta_trace"][0]["task_ids"]) == 5
    assert result["meta_trace"][0]["held_collocation_batches_consumed_without_loss"] == 2
    assert len(result["deployments"]) == 1
    assert (
        result["source_contract"]["held_collocation_batches_consumed_without_loss_per_meta_step"]
        == 2
    )


def test_interrupted_unit_leaves_no_authoritative_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_legacy_cdr_meta_config(SMOKE_CONFIG)
    output = tmp_path / "interrupted.json"

    def interrupt(*_args: object, **_kwargs: object) -> list[dict[str, object]]:
        raise RuntimeError("simulated interruption")

    monkeypatch.setattr(legacy_meta, "_train_meta", interrupt)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        run_legacy_cdr_meta_unit(
            config,
            "vector",
            0,
            output,
            reference_callback=_fake_reference,
        )
    assert not output.exists()


def _result(arm: str, seed: int, values: list[tuple[float, float, int, bool]]) -> dict[str, Any]:
    """Build a minimal complete synthetic unit for reducer arithmetic."""

    rows = []
    for index, (initial, best, n_tau, reached) in enumerate(values):
        rows.append(
            {
                "task": {
                    "task_id": f"task-{index}",
                    "group": "held_structure",
                    "structure": "adr",
                },
                "deployment_mode": "full",
                "metrics": {
                    "init_rel_l2": initial,
                    "best_rel_l2": best,
                    "n_tau": n_tau,
                    "reached": reached,
                    "hit": reached,
                    "threshold": 0.1,
                },
            }
        )
    return {
        "result_kind": "legacy_cdr_meta_unit_v1",
        "status": "complete",
        "arm": arm,
        "training_seed": seed,
        "protocol": "in_scope",
        "config_sha256": "same",
        "deployments": rows,
    }


def test_artifact_reducers_distinguish_hierarchy_pooling_and_reach_conditioning() -> None:
    results = [
        _result("graph", 0, [(0.4, 0.1, 200, True), (0.8, 0.3, 5000, False)]),
        _result("graph", 1, [(0.2, 0.05, 400, True), (0.2, 0.05, 600, True)]),
    ]
    summary = summarize_legacy_cdr_meta_results(results)
    headline = next(
        row for row in summary["headline_hierarchical"] if row["group"] == "held_structure"
    )
    pooled = next(row for row in summary["appendix_pooled"] if row["group"] == "held_structure")
    reach = next(row for row in summary["n_tau_reach_only"] if row["group"] == "held_structure")
    # Seed means are 0.2 and 0.05. Equal task counts make the two means equal,
    # while the seed-level and pooled uncertainty estimates remain distinct.
    assert headline["best_rel_l2"]["mean"] == pytest.approx(0.125)
    assert headline["best_rel_l2"]["population_standard_deviation"] == pytest.approx(0.075)
    assert pooled["best_rel_l2"]["mean"] == pytest.approx(0.125)
    assert (
        pooled["best_rel_l2"]["population_standard_deviation"]
        != headline["best_rel_l2"]["population_standard_deviation"]
    )
    assert (
        pooled["best_rel_l2"]["population_standard_deviation"]
        != pooled["best_rel_l2"]["sample_standard_deviation"]
    )
    assert reach["median_n_tau_among_reachers"] == 400.0
    assert reach["reached"] == 3
    assert reach["total"] == 4
    assert reach["reach_fraction"] == pytest.approx(0.75)

    with pytest.raises(ValueError, match="duplicate completed unit"):
        summarize_legacy_cdr_meta_results([results[0], copy.deepcopy(results[0])])
    invalid = copy.deepcopy(results[0])
    invalid["deployments"][0]["metrics"]["best_step"] = 1
    with pytest.raises(ValueError, match="must not fabricate"):
        summarize_legacy_cdr_meta_results([invalid])

    unbalanced = copy.deepcopy(results[1])
    unbalanced["training_seed"] = 2
    unbalanced["deployments"].pop()
    with pytest.raises(ValueError, match="unbalanced deployment rows"):
        summarize_legacy_cdr_meta_results([results[0], unbalanced])


def test_new_tiered_reducer_never_pools_seen_and_held_tasks() -> None:
    def tiered(
        seed: int,
        seen: float,
        held: float,
        *,
        arm: str = "graph",
        profile: str | None = None,
    ) -> dict[str, Any]:
        rows = []
        for task_id, group, value in (
            ("seen-r", "seen_structure_high_reaction", seen),
            ("held-ar", "held_structure_high_reaction", held),
        ):
            rows.append(
                {
                    "task": {
                        "task_id": task_id,
                        "group": group,
                        "structure": "reaction" if task_id == "seen-r" else "advection_reaction",
                    },
                    "deployment_mode": "full",
                    "metrics": {
                        "init_rel_l2": value + 0.1,
                        "best_rel_l2": value,
                        "n_tau": 200,
                        "reached": value <= 0.1,
                        "hit": value <= 0.1,
                        "threshold": 0.1,
                    },
                }
            )
        result: dict[str, Any] = {
            "result_kind": "legacy_cdr_meta_unit_v1",
            "status": "complete",
            "arm": arm,
            "training_seed": seed,
            "protocol": "high_reaction_5_to_2",
            "config_sha256": "same-tiered-config",
            "deployments": rows,
        }
        if profile is not None:
            result["profile"] = profile
        return result

    summary = summarize_legacy_cdr_meta_results(
        [tiered(0, seen=0.01, held=0.20), tiered(1, seen=0.03, held=0.40)]
    )
    groups = {row["group"] for row in summary["headline_hierarchical"]}
    assert "all" not in groups
    assert summary["metric_contract"]["cross_tier_pooling_forbidden"] is True
    assert summary["metric_contract"]["primary_group"] == "held_structure_high_reaction"
    primary = summary["primary_headline"]
    assert len(primary) == 1
    assert primary[0]["best_rel_l2"]["mean"] == pytest.approx(0.30)
    assert primary[0]["standard_deviation_default"] == "sample"
    assert primary[0]["best_rel_l2"]["sample_standard_deviation"] == pytest.approx(0.1414213562)

    with pytest.raises(ValueError, match="all 30 declared"):
        summarize_legacy_cdr_meta_results([tiered(0, 0.01, 0.20, profile="new_rebuttal_evidence")])
    complete = [
        tiered(
            seed,
            0.01 + 0.001 * seed,
            0.20 + 0.001 * seed,
            arm=arm,
            profile="new_rebuttal_evidence",
        )
        for arm in ("vector", "set", "graph")
        for seed in range(10)
    ]
    gated = summarize_legacy_cdr_meta_results(complete)
    assert gated["unit_count"] == 30
    assert gated["metric_contract"]["ten_seed_reporting_gate_satisfied"] is True
