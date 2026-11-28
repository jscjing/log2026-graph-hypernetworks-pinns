"""Focused outer-contract tests for the prospective CCP five-arm cohort."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import amortized_pinn.ccp_experiments as ccp_experiments_module
from amortized_pinn.ccp_cleanroom_model import build_ccp_model
from amortized_pinn.ccp_cleanroom_protocols import (
    CCP_ALL_CELL_INDICES,
    CCP_ARMS,
    CCP_PRIMARY_CELL_INDICES,
    CCP_TRAINING_SEEDS,
    ccp_random_tape_seeds,
    ccp_reference_cells,
)
from amortized_pinn.ccp_cleanroom_reference import (
    CCPReferenceValidation,
    build_ccp_reference_bank,
)
from amortized_pinn.ccp_experiments import (
    CCPExperimentConfig,
    _default_reference_bank_callback,
    _deploy_one,
    _meta_train,
    _validate_full_reference_bank,
    build_ccp_run_plan,
    ccp_reference_validation_path,
    ccp_structure_preflight,
    load_ccp_config,
    load_ccp_reference_validation_manifest,
    prepare_ccp_reference_artifacts,
    run_one_ccp_arm_seed,
    summarize_ccp_results,
)

CONFIG_DIRECTORY = Path(__file__).parents[1] / "configs"
EVIDENCE_CONFIG = CONFIG_DIRECTORY / "ccp.json"
SMOKE_CONFIG = CONFIG_DIRECTORY / "ccp_smoke.json"


def _raw_config(path: Path = SMOKE_CONFIG) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def _five_seed_smoke_config() -> CCPExperimentConfig:
    value = _raw_config()
    value["training_seeds"] = list(CCP_TRAINING_SEEDS)
    value["deployment"]["steps"] = 2
    return CCPExperimentConfig.from_mapping(value)


def _fake_validation(instance: Any, **kwargs: Any) -> CCPReferenceValidation:
    return CCPReferenceValidation(
        instance=instance,
        periodic_field_relative_l2=(0.0, 0.0),
        timestep_field_relative_l2=(0.0, 0.0),
        periodic_tolerance=float(kwargs["periodic_tolerance"]),
        timestep_tolerance=float(kwargs["timestep_tolerance"]),
        passed=True,
    )


@pytest.fixture(scope="module")
def five_seed_smoke_records(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, object]]:
    """Run the full rectangular micro-cohort against one shared reduced bank."""

    output = tmp_path_factory.mktemp("ccp-five-seed-smoke")
    config = _five_seed_smoke_config()
    records: list[dict[str, object]] = []
    for arm in config.arms:
        for seed in config.training_seeds:
            records.append(
                run_one_ccp_arm_seed(
                    config,
                    arm,
                    seed,
                    output / f"{arm}--seed-{seed}.json",
                )
            )
    return records


def test_evidence_config_locks_exact_prospective_cohort() -> None:
    config = load_ccp_config(EVIDENCE_CONFIG)
    assert config.experiment_name == "ccp_fixed_structure_graph_ablation_v1"
    assert config.arms == CCP_ARMS
    assert config.training_seeds == CCP_TRAINING_SEEDS
    assert config.primary_cell_indices == CCP_PRIMARY_CELL_INDICES
    assert config.zero_shot_cell_indices == CCP_ALL_CELL_INDICES
    assert config.model.coordinate_feature_contract == "clean_periodic_3d"
    assert config.model.coordinate_features == (
        "xi",
        "sin(2*pi*tau)",
        "cos(2*pi*tau)",
    )
    assert config.model.continuity_loss_weight == 0.003
    assert config.model.poisson_loss_weight == 0.997
    assert config.model.meta_orthogonality_weight == 1.0e-4
    assert config.reference.validation_cell_indices == (5, 6)
    assert config.reference.periodic_tolerance == 1.0e-10
    assert config.reference.timestep_tolerance == 2.0e-4
    assert len(build_ccp_run_plan(config)) == 25


def test_config_rejects_unknown_keys_and_prospective_drift() -> None:
    unknown = _raw_config(EVIDENCE_CONFIG)
    unknown["mystery"] = 1
    with pytest.raises(ValueError, match="unknown"):
        CCPExperimentConfig.from_mapping(unknown)

    drift = _raw_config(EVIDENCE_CONFIG)
    assert isinstance(drift["model"], dict)
    drift["model"]["coordinate_features"] = ["xi", "tau", "sin(2*pi*tau)"]
    with pytest.raises(ValueError, match="three-channel"):
        CCPExperimentConfig.from_mapping(drift)

    partial = _raw_config(EVIDENCE_CONFIG)
    partial["training_seeds"] = [0, 1, 2, 3]
    with pytest.raises(ValueError, match="training_seeds"):
        CCPExperimentConfig.from_mapping(partial)


def test_fixed_topology_and_permutation_preflight() -> None:
    seed = ccp_random_tape_seeds(0).model
    result = ccp_structure_preflight(seed)
    assert result["passed"] is True
    assert result["all_12_topology_and_normalized_adjacency_identical"] is True
    assert len(set(result["cell_topology_sha256"])) == 1
    differences = result["permutation_equivariance_max_abs_difference"]
    assert differences["graph_m0"] <= 1.0e-6
    assert differences["graph_m2"] <= 1.0e-6


def test_prepare_builds_bank_before_exclusive_hash_bound_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_ccp_config(SMOKE_CONFIG)

    def fail_bank(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("synthetic bank failure")

    monkeypatch.setattr(ccp_experiments_module, "build_ccp_reference_bank", fail_bank)
    with pytest.raises(RuntimeError, match="synthetic bank failure"):
        prepare_ccp_reference_artifacts(
            config,
            tmp_path,
            validator=_fake_validation,
        )
    assert not ccp_reference_validation_path(config, tmp_path).exists()


def test_prepare_manifest_binds_full_ordered_bank_and_environment(tmp_path: Path) -> None:
    config = load_ccp_config(SMOKE_CONFIG)
    manifest, bank = prepare_ccp_reference_artifacts(
        config,
        tmp_path,
        validator=_fake_validation,
    )
    loaded = load_ccp_reference_validation_manifest(config, tmp_path)
    assert loaded["manifest_sha256"] == manifest["manifest_sha256"]
    assert loaded["bank"]["bank_sha256"] == bank.bank_sha256
    assert loaded["bank"]["cell_indices"] == list(CCP_ALL_CELL_INDICES)
    assert loaded["bank"]["omitted_cell_indices"] == []
    assert len(loaded["bank"]["solution_sha256"]) == 12
    assert loaded["numeric_environment"]["numpy"] == np.__version__


def test_full_bank_gate_rejects_an_eleven_cell_bank(tmp_path: Path) -> None:
    config = load_ccp_config(SMOKE_CONFIG)
    partial = build_ccp_reference_bank(
        ccp_reference_cells()[:-1],
        config=config.reference.solver,
        cache_directory=tmp_path,
        apply_validity_screen=False,
        require_primary_cells=True,
    )
    with pytest.raises(ValueError, match="all 12 cells"):
        _validate_full_reference_bank(config, partial)


def test_crn_tapes_graph_pair_and_initialization_provenance(
    five_seed_smoke_records: list[dict[str, object]],
) -> None:
    records = {
        (record["arm"], record["training_seed"]): record for record in five_seed_smoke_records
    }
    for seed in CCP_TRAINING_SEEDS:
        meta_tapes = {
            (
                records[(arm, seed)]["meta_training"]["streams"]["task_tape_sha256"],
                records[(arm, seed)]["meta_training"]["streams"]["collocation_tape_sha256"],
            )
            for arm in ("vector", "set", "graph_m0", "graph_m2")
        }
        assert len(meta_tapes) == 1
        for deployment_position in range(2):
            deployment_tapes = {
                records[(arm, seed)]["deployments"][deployment_position]["collocation_tape_sha256"]
                for arm in CCP_ARMS
            }
            assert len(deployment_tapes) == 1
        assert records[("graph_m0", seed)]["graph_pair_initialization_identical"] is True
        assert records[("graph_m2", seed)]["graph_pair_initialization_identical"] is True
        for arm in ("vector", "set", "graph_m0", "graph_m2"):
            assert records[(arm, seed)]["deployments"][0]["deployment_initialization_seed"] is None
            assert (
                records[(arm, seed)]["deployments"][0]["initialization_source"]
                == "meta_checkpoint_and_encoder"
            )
        assert (
            records[("scratch", seed)]["deployments"][0]["deployment_initialization_seed"]
            is not None
        )


def test_full_deployment_does_not_mutate_meta_checkpoint_or_encoder(tmp_path: Path) -> None:
    config = load_ccp_config(SMOKE_CONFIG)
    bank = _default_reference_bank_callback(
        ccp_reference_cells(),
        config.reference,
        tmp_path,
    )
    seed = 0
    model = build_ccp_model("vector", ccp_random_tape_seeds(seed).model)
    _meta_train(model, config, seed)
    checkpoint = {name: value.detach().clone() for name, value in model.state_dict().items()}
    _deploy_one(
        "vector",
        model,
        config,
        seed,
        bank,
        ccp_reference_cells()[5],
    )
    assert checkpoint.keys() == model.state_dict().keys()
    for name, expected in checkpoint.items():
        assert torch.equal(expected, model.state_dict()[name]), name


def test_hierarchical_reducer_uses_sample_sd_and_marks_smoke_non_evidence(
    five_seed_smoke_records: list[dict[str, object]],
) -> None:
    summary = summarize_ccp_results(five_seed_smoke_records)
    assert summary["paper_admissible"] is False
    assert summary["smoke_not_paper"] is True
    assert summary["admission_audit"]["gates"] == {
        "evaluable": False,
        "reason": "not prospective full cohort",
    }
    for arm in CCP_ARMS:
        record_by_seed = {
            int(record["training_seed"]): record
            for record in five_seed_smoke_records
            if record["arm"] == arm
        }
        seed_values = np.asarray(
            [
                np.mean(
                    [
                        deployment["best_deployment_relative_l2"]
                        for deployment in record_by_seed[seed]["deployments"]
                    ]
                )
                for seed in CCP_TRAINING_SEEDS
            ],
            dtype=np.float64,
        )
        row = summary["public"]["arms"][arm]
        assert row["mean_best_deployment_relative_l2"] == pytest.approx(np.mean(seed_values))
        assert row["sample_std_best_deployment_relative_l2"] == pytest.approx(
            np.std(seed_values, ddof=1)
        )
    public_text = json.dumps(summary["public"], sort_keys=True).lower()
    assert "median" not in public_text
    assert "mean_final_deployment_relative_l2" in public_text
    assert "hit" not in public_text
    assert "n_tau" not in public_text


def test_final_summary_uses_last_step_and_cell_means_before_seed_sd(
    five_seed_smoke_records: list[dict[str, object]],
) -> None:
    """Separate a rising final error from the lower intermediate checkpoint."""

    records = copy.deepcopy(five_seed_smoke_records)
    for record in records:
        for position, deployment in enumerate(record["deployments"]):
            final_error = (int(record["training_seed"]) + 1) * (1.0 + 2.0 * position)
            for row, scale in zip(deployment["metric_trajectory"], (2.0, 0.25, 1.0), strict=True):
                error = final_error * scale
                row["relative_l2_per_field"] = [0.5 * error, 1.5 * error]
                row["mean_relative_l2"] = error
            best = deployment["metric_trajectory"][1]
            deployment["best_deployment_relative_l2"] = best["mean_relative_l2"]
            deployment["best_deployment_step"] = best["step"]
            deployment["best_deployment_per_field_relative_l2"] = best["relative_l2_per_field"]
        record.pop("result_sha256")
        record["result_sha256"] = ccp_experiments_module._canonical_hash(record)

    summary = summarize_ccp_results(records)
    # Cell means are [2, 4, 6, 8, 10], with sample variance 10.
    for row in summary["public"]["arms"].values():
        assert row["mean_final_deployment_relative_l2"] == pytest.approx(6.0, abs=1.0e-12)
        assert row["sample_std_final_deployment_relative_l2"] == pytest.approx(
            np.sqrt(10.0), abs=1.0e-12
        )
        assert row["mean_best_deployment_relative_l2"] == pytest.approx(1.5, abs=1.0e-12)
        assert row["sample_std_best_deployment_relative_l2"] == pytest.approx(
            np.sqrt(10.0) / 4.0, abs=1.0e-12
        )


def test_reducer_rejects_semantic_tampering_even_after_self_rehash(
    five_seed_smoke_records: list[dict[str, object]],
) -> None:
    tampered = copy.deepcopy(five_seed_smoke_records)
    target = tampered[0]
    target["deployments"][0]["metric_trajectory"] = target["deployments"][0]["metric_trajectory"][
        :-1
    ]
    target.pop("result_sha256")
    target["result_sha256"] = ccp_experiments_module._canonical_hash(target)
    with pytest.raises(ValueError, match="cadence"):
        summarize_ccp_results(tampered)


def test_saved_cohort_can_be_summarized_after_analyzer_update(
    five_seed_smoke_records: list[dict[str, object]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Read saved results independently of the installed analysis revision."""

    expected = summarize_ccp_results(five_seed_smoke_records)
    updated_files = {"ccp_experiments.py": "updated-analysis-revision"}
    updated_code = {
        "files": updated_files,
        "sha256": ccp_experiments_module._canonical_hash(updated_files),
    }
    monkeypatch.setattr(ccp_experiments_module, "_code_record", lambda: updated_code)
    actual = summarize_ccp_results(five_seed_smoke_records)
    assert actual["public"] == expected["public"]
    assert actual["code_sha256"] == expected["code_sha256"]
    assert actual["code_sha256"] != updated_code["sha256"]


def test_no_overwrite_and_complete_resume_is_idempotent(tmp_path: Path) -> None:
    config = load_ccp_config(SMOKE_CONFIG)
    path = tmp_path / "scratch--seed-0.json"
    first = run_one_ccp_arm_seed(config, "scratch", 0, path)
    with pytest.raises(FileExistsError, match="overwrite"):
        run_one_ccp_arm_seed(config, "scratch", 0, path)
    resumed = run_one_ccp_arm_seed(config, "scratch", 0, path, resume=True)
    assert resumed["result_sha256"] == first["result_sha256"]
    assert len(resumed["attempts"]) == 1
