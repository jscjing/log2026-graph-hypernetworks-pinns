"""Outer-contract tests for the prospective Fisher--KPP experiment sweep."""

from __future__ import annotations

import copy
import hashlib
import json
import runpy
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import amortized_pinn.fisher_experiments as fisher_experiments_module
from amortized_pinn.fisher_experiments import (
    FISHER_ARMS,
    FISHER_EVIDENCE_SEEDS,
    FISHER_REPLICATION_SEEDS,
    FisherExperimentConfig,
    build_fisher_model,
    build_fisher_run_plan,
    fisher_reference_solution_sha256,
    graph_pair_initialization_identical,
    load_fisher_config,
    prepare_fisher_references,
    run_one_arm_seed,
    summarize_fisher_results,
)
from amortized_pinn.fisher_protocols import (
    FisherInstance,
    fisher_initial_condition_numpy,
    held_two_way_fisher_instances,
)
from amortized_pinn.fisher_reference import (
    FisherReferenceConfig,
    FisherReferenceSolution,
)

CONFIG_DIRECTORY = Path(__file__).parents[1] / "configs"
EVIDENCE_CONFIG = CONFIG_DIRECTORY / "fisher.json"
REPLICATION_CONFIG = Path(__file__).parent / "configs/fisher_ten_seed.json"
SMOKE_CONFIG = CONFIG_DIRECTORY / "fisher_smoke.json"
SCRIPT_DIRECTORY = Path(__file__).parents[1] / "scripts"


def _raw_config(path: Path = SMOKE_CONFIG) -> dict[str, object]:
    """Return an independent mutable JSON object from one committed config."""

    value = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def _fake_reference(
    task: FisherInstance,
    solver_config: FisherReferenceConfig,
    times: np.ndarray,
) -> FisherReferenceSolution:
    """Return an analytic nested-grid reference without requiring SciPy.

    The time-constant fields are used only by the evaluator in this smoke test;
    no reference array enters either meta-training or deployment loss.
    """

    x = np.linspace(
        solver_config.x_start,
        solver_config.x_stop,
        solver_config.n_modes,
        endpoint=False,
        dtype=np.float64,
    )
    t = np.asarray(times, dtype=np.float64)
    initial = np.asarray(fisher_initial_condition_numpy(x), dtype=np.float64)
    fields = np.broadcast_to(initial[None, :, :], (t.size, x.size, 2)).copy()
    return FisherReferenceSolution(
        x=x,
        t=t,
        fields=fields,
        function_evaluations=0,
        jacobian_evaluations=0,
        lu_decompositions=0,
        solver_status=0,
        message="analytic nested-grid test reference",
        solution_sha256=fisher_reference_solution_sha256(
            task,
            solver_config,
            x,
            t,
            fields,
        ),
    )


def _assert_finite_json(value: object) -> None:
    """Recursively require every floating result scalar to be finite."""

    if isinstance(value, float):
        assert np.isfinite(value)
    elif isinstance(value, dict):
        for item in value.values():
            _assert_finite_json(item)
    elif isinstance(value, list):
        for item in value:
            _assert_finite_json(item)


def test_evidence_config_exactly_locks_protocol_scale_and_plan() -> None:
    """The evidence profile must encode the predeclared six-by-five sweep."""

    config = load_fisher_config(EVIDENCE_CONFIG)
    assert config.arms == FISHER_ARMS
    assert config.training_seeds == FISHER_EVIDENCE_SEEDS
    assert len(build_fisher_run_plan(config)) == 30
    assert config.model.backbone_width == 96
    assert config.model.hidden_layers == 3
    assert config.model.graph_encoder_width == 96
    assert config.model.coordinate_frequencies == (1.0, 2.0, 3.0, 4.0)
    assert config.model.activation == "tanh"
    assert config.model.basis_initialization == "orthogonal"
    assert config.meta_training.steps == config.deployment.steps == 3000
    assert config.meta_training.n_interior == config.deployment.n_interior == 1024
    assert config.meta_training.learning_rate == pytest.approx(5.0e-4)
    assert config.deployment.learning_rate == pytest.approx(2.0e-4)
    assert config.meta_training.report_every == config.deployment.report_every == 100
    assert config.meta_training.gradient_clip_norm == 10.0
    assert config.deployment.gradient_clip_norm == 10.0
    assert config.meta_training.orthogonality_weight == 0.0
    assert config.deployment.orthogonality_weight == 0.0
    assert config.reference.n_modes == 256
    assert config.reference.n_times == 101
    assert config.reference.refinement_n_modes == 128
    assert config.reference.relative_tolerance == pytest.approx(1.0e-9)
    assert config.reference.absolute_tolerance == pytest.approx(1.0e-11)
    assert config.reference.maximum_step == pytest.approx(0.02)


def test_replication_config_locks_same_method_with_exact_zero_to_nine_plan() -> None:
    """The independent replacement cohort changes only profile/name/seeds."""

    evidence = load_fisher_config(EVIDENCE_CONFIG)
    replication = load_fisher_config(REPLICATION_CONFIG)

    assert replication.profile == "replication"
    assert replication.training_seeds == FISHER_REPLICATION_SEEDS == tuple(range(10))
    assert replication.arms == evidence.arms == FISHER_ARMS
    assert len(build_fisher_run_plan(replication)) == 60
    assert build_fisher_run_plan(replication)[0].training_seed == 0
    evidence_method = evidence.as_dict()
    replication_method = replication.as_dict()
    for key in ("experiment_name", "profile", "training_seeds"):
        evidence_method.pop(key)
        replication_method.pop(key)
    assert replication_method == evidence_method

    for seeds in ([1, 0, *range(2, 10)], [0, 1, 2, 3, 4, 5, 6, 7, 8, 10]):
        drifted = _raw_config(REPLICATION_CONFIG)
        drifted["training_seeds"] = list(seeds)
        with pytest.raises(ValueError, match="Replication profile requires seeds"):
            FisherExperimentConfig.from_mapping(drifted)


def test_strict_config_rejects_unknown_keys_and_evidence_drift() -> None:
    """Unknown fields and edits to frozen evidence constants fail before running."""

    unknown = _raw_config()
    unknown["unpublished_guess"] = 1
    with pytest.raises(ValueError, match="unknown"):
        FisherExperimentConfig.from_mapping(unknown)

    drifted = _raw_config(EVIDENCE_CONFIG)
    model = drifted["model"]
    assert isinstance(model, dict)
    model["backbone_width"] = 95
    with pytest.raises(ValueError, match="Evidence profile requires"):
        FisherExperimentConfig.from_mapping(drifted)

    for section in ("meta_training", "deployment"):
        changed_penalty = _raw_config(EVIDENCE_CONFIG)
        optimization = changed_penalty[section]
        assert isinstance(optimization, dict)
        optimization["orthogonality_weight"] = 0.01
        with pytest.raises(ValueError, match="orthogonality weights"):
            FisherExperimentConfig.from_mapping(changed_penalty)

    duplicate_filter = build_fisher_run_plan(load_fisher_config(SMOKE_CONFIG))
    assert len(duplicate_filter) == len(FISHER_ARMS)
    with pytest.raises(ValueError, match="unique"):
        build_fisher_run_plan(
            load_fisher_config(SMOKE_CONFIG),
            arms=("graph_m2", "graph_m2"),
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        ("shift_x", "endpoint-excluded grid"),
        ("shift_t", "uniform output times"),
        ("failed_status", "solver status"),
        ("fabricated_hash", "solution_sha256"),
    ),
)
def test_reference_callback_rejects_misaligned_or_unbound_solution(
    tmp_path: Path,
    mutation: str,
    message: str,
) -> None:
    """Callback output must be successful and bound to exact task/config arrays."""

    config = load_fisher_config(SMOKE_CONFIG)

    def invalid_reference(
        task: FisherInstance,
        solver_config: FisherReferenceConfig,
        times: np.ndarray,
    ) -> FisherReferenceSolution:
        valid = _fake_reference(task, solver_config, times)
        x = valid.x.copy()
        t = valid.t.copy()
        status = valid.solver_status
        if mutation == "shift_x":
            x += 0.125 / solver_config.n_modes
        elif mutation == "shift_t":
            t += 1.0e-3
        elif mutation == "failed_status":
            status = -1
        digest = fisher_reference_solution_sha256(
            task,
            solver_config,
            x,
            t,
            valid.fields,
        )
        if mutation == "fabricated_hash":
            digest = "f" * 64
        return FisherReferenceSolution(
            x=x,
            t=t,
            fields=valid.fields,
            function_evaluations=valid.function_evaluations,
            jacobian_evaluations=valid.jacobian_evaluations,
            lu_decompositions=valid.lu_decompositions,
            solver_status=status,
            message=valid.message,
            solution_sha256=digest,
        )

    with pytest.raises((ValueError, RuntimeError), match=message):
        prepare_fisher_references(
            config,
            tmp_path / mutation,
            reference_callback=invalid_reference,
        )


def test_cached_reference_revalidates_content_hash(tmp_path: Path) -> None:
    """A content-addressed filename cannot make a tampered NPZ cache trustworthy."""

    config = load_fisher_config(SMOKE_CONFIG)
    cache = tmp_path / "cache"
    prepare_fisher_references(config, cache, reference_callback=_fake_reference)
    cache_path = next(cache.glob("*.npz"))
    with np.load(cache_path, allow_pickle=False) as stored:
        payload = {name: stored[name].copy() for name in stored.files}
    payload["solution_sha256"] = np.asarray("0" * 64)
    with cache_path.open("wb") as stream:
        np.savez_compressed(stream, **payload)

    with pytest.raises(ValueError, match="solution_sha256"):
        prepare_fisher_references(config, cache, reference_callback=_fake_reference)


def test_logical_reference_digest_ignores_npz_container_bytes(tmp_path: Path) -> None:
    """ZIP metadata changes cannot split equivalent reference-bank identities."""

    config = load_fisher_config(SMOKE_CONFIG)
    cache = tmp_path / "cache"
    first = prepare_fisher_references(config, cache, reference_callback=_fake_reference)
    cache_path = next(cache.glob("*.npz"))
    bytes_before = hashlib.sha256(cache_path.read_bytes()).hexdigest()
    with zipfile.ZipFile(cache_path, mode="a") as archive:
        archive.comment = b"container metadata deliberately changed"
    bytes_after = hashlib.sha256(cache_path.read_bytes()).hexdigest()
    assert bytes_before != bytes_after

    second = prepare_fisher_references(config, cache, reference_callback=_fake_reference)
    assert tuple(item.cache_sha256 for item in first) == tuple(item.cache_sha256 for item in second)


def test_code_record_hashes_complete_fisher_science_dependency_set() -> None:
    """The aggregate code digest binds every local module affecting Fisher results."""

    record = fisher_experiments_module._code_record()
    files = record["files"]
    assert isinstance(files, dict)
    expected = {
        "backbone.py",
        "descriptors.py",
        "encoders.py",
        "families.py",
        "fisher_experiments.py",
        "fisher_protocols.py",
        "fisher_reference.py",
        "ir.py",
        "metrics.py",
        "model_factory.py",
        "physics.py",
        "replication.py",
        "sampling.py",
        "training.py",
    }
    assert expected <= set(files)
    assert all(isinstance(digest, str) and len(digest) == 64 for digest in files.values())
    encoded = json.dumps(
        files,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")
    assert record["sha256"] == hashlib.sha256(encoded).hexdigest()


def test_all_descriptor_arms_match_graph_target_within_one_percent() -> None:
    """Exact scalar counts satisfy the locked fairness tolerance."""

    config = load_fisher_config(EVIDENCE_CONFIG)
    reports = {
        arm: build_fisher_model(config, arm, 101).parameter_report
        for arm in FISHER_ARMS
        if arm != "scratch"
    }
    target = reports["graph_m2"]["total_parameters"]
    assert isinstance(target, int)
    assert reports["graph_m0"]["total_parameters"] == target
    for report in reports.values():
        total = report["total_parameters"]
        assert isinstance(total, int)
        assert abs(total - target) / target <= 0.01


def test_graph_zero_and_two_have_bitwise_identical_initial_states() -> None:
    """Only message-use count changes in the paired graph mechanism control."""

    config = load_fisher_config(SMOKE_CONFIG)
    assert graph_pair_initialization_identical(config, 101)


def test_filtered_plan_preserves_requested_arm_and_seed_order() -> None:
    """Scheduler filters remain strict and yield explicit independent run units."""

    config = load_fisher_config(EVIDENCE_CONFIG)
    plan = build_fisher_run_plan(
        config,
        arms=("graph_m2", "scratch"),
        training_seeds=(303, 101),
    )
    assert [(unit.arm, unit.training_seed) for unit in plan] == [
        ("graph_m2", 303),
        ("graph_m2", 101),
        ("scratch", 303),
        ("scratch", 101),
    ]
    assert len({unit.output_name for unit in plan}) == len(plan)


def test_config_round_trip_is_canonical() -> None:
    """JSON input survives the typed representation without inferred values."""

    raw = _raw_config()
    parsed = FisherExperimentConfig.from_mapping(copy.deepcopy(raw))
    assert parsed.as_dict() == raw


def test_tiny_all_arm_run_has_paired_streams_no_overwrite_and_nested_summary(
    tmp_path: Path,
) -> None:
    """Every arm executes the same physics path with auditable common RNG tapes."""

    config = load_fisher_config(SMOKE_CONFIG)
    records: list[dict[str, object]] = []
    for unit in build_fisher_run_plan(config):
        output = tmp_path / unit.output_name
        record = run_one_arm_seed(
            config,
            unit.arm,
            unit.training_seed,
            output,
            reference_callback=_fake_reference,
        )
        assert output.is_file()
        assert record["status"] == "complete"
        deployments = record["deployments"]
        assert isinstance(deployments, list)
        assert len(deployments) == 4
        _assert_finite_json(record)
        records.append(record)

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_one_arm_seed(
            config,
            "vector_nomask",
            101,
            tmp_path / "vector_nomask--seed-101.json",
            reference_callback=_fake_reference,
        )
    completed_output = tmp_path / "vector_nomask--seed-101.json"
    completed_bytes = completed_output.read_bytes()
    resumed_complete = run_one_arm_seed(
        config,
        "vector_nomask",
        101,
        completed_output,
        resume=True,
        reference_callback=_fake_reference,
    )
    assert resumed_complete["status"] == "complete"
    assert completed_output.read_bytes() == completed_bytes

    amortized = [record for record in records if record["arm"] != "scratch"]
    assert (
        len(
            {
                str(record["meta_training"]["streams"]["task_tape_sha256"])  # type: ignore[index]
                for record in amortized
            }
        )
        == 1
    )
    assert (
        len(
            {
                str(record["meta_training"]["streams"]["collocation_tape_sha256"])  # type: ignore[index]
                for record in amortized
            }
        )
        == 1
    )
    deployment_tapes = {
        tuple(
            (
                deployment["deployment_seed"],
                deployment["collocation_tape_sha256"],
            )
            for deployment in record["deployments"]  # type: ignore[union-attr]
        )
        for record in records
    }
    assert len(deployment_tapes) == 1
    assert len({record["reference_bank_sha256"] for record in records}) == 1

    summary = summarize_fisher_results(records)
    arms = summary["arms"]
    assert isinstance(arms, dict)
    assert set(arms) == set(FISHER_ARMS)
    for arm_summary in arms.values():
        assert arm_summary["n_independent_training_seeds"] == 1
        assert arm_summary["n_nested_tasks_per_seed"] == 4
        assert arm_summary["hit_count"]["denominator"] == 4
        assert len(arm_summary["oracle_best"]["seed_values"]) == 1
    with pytest.raises(ValueError, match="Duplicate arm/seed"):
        summarize_fisher_results([records[0], records[0]])


def test_failure_record_survives_and_same_seed_retry_is_auditable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed attempt remains visible when an explicit retry later succeeds."""

    config = load_fisher_config(SMOKE_CONFIG)
    output = tmp_path / "scratch--seed-101.json"
    original_prepare = fisher_experiments_module.prepare_fisher_references

    def fail_reference(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("forced reference failure")

    monkeypatch.setattr(
        fisher_experiments_module,
        "prepare_fisher_references",
        fail_reference,
    )
    with pytest.raises(RuntimeError, match="forced reference failure"):
        run_one_arm_seed(
            config,
            "scratch",
            101,
            output,
            reference_callback=_fake_reference,
        )
    failed = json.loads(output.read_text(encoding="utf-8"))
    assert failed["status"] == "failed"
    assert failed["failure"] == {
        "stage": "reference_preparation",
        "exception_module": "builtins",
        "exception_class": "RuntimeError",
        "message": "forced reference failure",
    }
    assert failed["attempts"][0]["status"] == "failed"

    monkeypatch.setattr(
        fisher_experiments_module,
        "prepare_fisher_references",
        original_prepare,
    )
    completed = run_one_arm_seed(
        config,
        "scratch",
        101,
        output,
        resume=True,
        reference_callback=_fake_reference,
    )
    assert completed["status"] == "complete"
    assert [attempt["status"] for attempt in completed["attempts"]] == [
        "failed",
        "complete",
    ]
    assert completed["attempts"][1]["retry_of_attempt"] == 1
    assert completed["retry_contract"] == ("deterministic_same_seed_full_retry_no_checkpoint")


def test_interruption_pauses_and_retry_requires_identical_code(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An interruption is retained and retry refuses changed source identity."""

    config = load_fisher_config(SMOKE_CONFIG)
    output = tmp_path / "scratch--seed-101.json"
    original_prepare = fisher_experiments_module.prepare_fisher_references
    original_code_record = fisher_experiments_module._code_record

    def interrupt(*_args: object, **_kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(
        fisher_experiments_module,
        "prepare_fisher_references",
        interrupt,
    )
    with pytest.raises(KeyboardInterrupt):
        run_one_arm_seed(
            config,
            "scratch",
            101,
            output,
            reference_callback=_fake_reference,
        )
    paused = json.loads(output.read_text(encoding="utf-8"))
    assert paused["status"] == "paused"
    assert paused["attempts"][0]["failure"]["exception_class"] == ("KeyboardInterrupt")

    def changed_code() -> dict[str, object]:
        value = original_code_record()
        value["sha256"] = "f" * 64
        return value

    paused_bytes = output.read_bytes()
    monkeypatch.setattr(fisher_experiments_module, "_code_record", changed_code)
    with pytest.raises(ValueError, match="code hash"):
        run_one_arm_seed(
            config,
            "scratch",
            101,
            output,
            resume=True,
            reference_callback=_fake_reference,
        )
    assert output.read_bytes() == paused_bytes

    monkeypatch.setattr(
        fisher_experiments_module,
        "_code_record",
        original_code_record,
    )
    monkeypatch.setattr(
        fisher_experiments_module,
        "prepare_fisher_references",
        original_prepare,
    )
    completed = run_one_arm_seed(
        config,
        "scratch",
        101,
        output,
        resume=True,
        reference_callback=_fake_reference,
    )
    assert [attempt["status"] for attempt in completed["attempts"]] == [
        "paused",
        "complete",
    ]


def test_run_cli_strictly_filters_arm_seed_and_passes_resume(tmp_path: Path) -> None:
    """The scheduler CLI selects only declared units and preserves resume intent."""

    namespace = runpy.run_path(str(SCRIPT_DIRECTORY / "run_fisher.py"))
    calls: list[tuple[str, int, Path, bool]] = []

    def fake_run(
        _config: FisherExperimentConfig,
        arm: str,
        seed: int,
        output: Path,
        *,
        resume: bool,
    ) -> dict[str, str]:
        calls.append((arm, seed, output, resume))
        return {"status": "complete", "result_sha256": "0" * 64}

    main = namespace["main"]
    assert callable(main)
    main.__globals__["run_one_arm_seed"] = fake_run
    assert (
        main(
            [
                "--config",
                str(EVIDENCE_CONFIG),
                "--output",
                str(tmp_path / "runs"),
                "--arm",
                "graph_m2",
                "--seed",
                "303",
                "--resume",
            ]
        )
        == 0
    )
    assert calls == [
        (
            "graph_m2",
            303,
            (tmp_path / "runs" / "graph_m2--seed-303.json").resolve(),
            True,
        )
    ]

    with pytest.raises(SystemExit) as error:
        main(
            [
                "--config",
                str(EVIDENCE_CONFIG),
                "--output",
                str(tmp_path / "duplicate"),
                "--arm",
                "graph_m2",
                "--arm",
                "graph_m2",
            ]
        )
    assert error.value.code == 2


def test_run_cli_continues_after_one_unit_failure(tmp_path: Path) -> None:
    """One persisted unit failure must not erase later selected run attempts."""

    namespace = runpy.run_path(str(SCRIPT_DIRECTORY / "run_fisher.py"))
    calls: list[str] = []

    def fake_run(
        _config: FisherExperimentConfig,
        arm: str,
        _seed: int,
        _output: Path,
        *,
        resume: bool,
    ) -> dict[str, str]:
        assert not resume
        calls.append(arm)
        if arm == "vector_nomask":
            raise RuntimeError("forced unit failure")
        return {"status": "complete", "result_sha256": "0" * 64}

    main = namespace["main"]
    main.__globals__["run_one_arm_seed"] = fake_run
    status = main(
        [
            "--config",
            str(SMOKE_CONFIG),
            "--output",
            str(tmp_path / "runs"),
            "--arm",
            "vector_nomask",
            "--arm",
            "term_set",
            "--seed",
            "101",
        ]
    )
    assert status == 1
    assert calls == ["vector_nomask", "term_set"]


def _synthetic_record(arm: str, seed: int, value: float) -> dict[str, Any]:
    """Build one minimal complete raw record for summary-CLI tests."""

    deployments = [
        {
            "task_id": f"held-task-{index + 1}",
            "metrics": {
                "oracle_best": value + index * 0.01,
                "final": value + index * 0.02,
                "hit": index % 2 == 0,
            },
        }
        for index in range(4)
    ]
    return {
        "kind": "fisher_clean_room_arm_seed",
        "status": "complete",
        "arm": arm,
        "training_seed": seed,
        "protocol_id": "fisher-kpp-clean-room-v1-not-paper",
        "config_sha256": "1" * 64,
        "reference_bank_sha256": "2" * 64,
        "code": {"sha256": "3" * 64},
        "config": {
            "arms": ["graph_m2", "term_set"],
            "training_seeds": [101, 202],
        },
        "deployments": deployments,
    }


def _canonical_digest(value: object) -> str:
    """Hash one finite JSON-compatible test payload as the runner does."""

    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _text_digest(value: str) -> str:
    """Return a stable lowercase digest for opaque synthetic tape content."""

    return hashlib.sha256(value.encode("ascii")).hexdigest()


def _rehash_record(record: dict[str, Any]) -> None:
    """Refresh one synthetic record digest after an intentional valid mutation."""

    record.pop("result_sha256", None)
    record["result_sha256"] = _canonical_digest(record)


def _locked_records(
    config_path: Path,
    *,
    graph_loss_seeds: frozenset[int],
) -> tuple[dict[str, Any], ...]:
    """Construct one complete authenticated locked Fisher cohort."""

    config = load_fisher_config(config_path)
    config_value = config.as_dict()
    config_digest = _canonical_digest(config_value)
    task_ids = tuple(instance.task_id for instance in held_two_way_fisher_instances())
    reference_rows = [
        {
            "solution_sha256": _text_digest(f"fine-solution-H{index}"),
            "cache_sha256": _text_digest(f"fine-coarse-cache-H{index}"),
            "refinement_per_field": [0.0, 0.0],
        }
        for index in range(1, 5)
    ]
    reference_bank_digest = _canonical_digest(reference_rows)
    code_files = {
        "fisher_experiments.py": _text_digest("fisher-experiments-code-v1"),
        "fisher_protocols.py": _text_digest("fisher-protocol-code-v1"),
    }
    code = {
        "git_commit": None,
        "files": code_files,
        "sha256": _canonical_digest(code_files),
    }
    parameter_reports = {
        arm: copy.deepcopy(
            build_fisher_model(config, arm, config.training_seeds[0]).parameter_report
        )
        for arm in FISHER_ARMS
    }
    graph_values = dict.fromkeys(config.training_seeds, 0.4)
    term_values = dict.fromkeys(config.training_seeds, 0.6)
    graph_zero_values = dict.fromkeys(config.training_seeds, 0.55)
    for seed in graph_loss_seeds:
        if seed not in graph_values:
            raise ValueError(f"Synthetic graph-loss seed {seed} is outside the config")
        graph_values[seed] = 0.9
        term_values[seed] = 0.8
        graph_zero_values[seed] = 0.85
    values_by_arm: dict[str, dict[int, float]] = {
        "vector_nomask": dict.fromkeys(config.training_seeds, 0.7),
        "vector_mask": dict.fromkeys(config.training_seeds, 0.65),
        "term_set": term_values,
        "graph_m0": graph_zero_values,
        "graph_m2": graph_values,
        "scratch": dict.fromkeys(config.training_seeds, 0.75),
    }

    records: list[dict[str, Any]] = []
    for arm in FISHER_ARMS:
        for seed in config.training_seeds:
            deployments = []
            for task_index, (task_id, reference) in enumerate(
                zip(task_ids, reference_rows, strict=True),
                start=1,
            ):
                metric = values_by_arm[arm][seed]
                deployments.append(
                    {
                        "task_id": task_id,
                        "task_index": task_index,
                        "deployment_seed": seed * 100 + task_index,
                        "deployment_mode": "full",
                        "collocation_tape_sha256": _text_digest(f"deploy-{seed}-H{task_index}"),
                        "collocation_batches_hashed": config.deployment.steps,
                        "reference": copy.deepcopy(reference),
                        "metrics": {
                            "oracle_best": metric,
                            "final": metric + 0.05,
                            "hit": metric <= config.threshold,
                        },
                    }
                )
            streams = (
                {
                    "sampler_seed": None,
                    "task_tape_sha256": None,
                    "collocation_tape_sha256": None,
                    "steps_hashed": 0,
                }
                if arm == "scratch"
                else {
                    "sampler_seed": seed * 1000 + 7,
                    "task_tape_sha256": _text_digest(f"meta-task-{seed}"),
                    "collocation_tape_sha256": _text_digest(f"meta-collocation-{seed}"),
                    "steps_hashed": config.meta_training.steps,
                }
            )
            record: dict[str, Any] = {
                "schema_version": 1,
                "kind": "fisher_clean_room_arm_seed",
                "status": "complete",
                "completed_at_utc": "2026-08-28T00:00:00+00:00",
                "protocol_id": config.protocol_id,
                "config": copy.deepcopy(config_value),
                "config_sha256": config_digest,
                "arm": arm,
                "training_seed": seed,
                "model_seed": seed + 1,
                "parameter_report": copy.deepcopy(parameter_reports[arm]),
                "graph_pair_initialization_identical": (
                    True if arm in {"graph_m0", "graph_m2"} else None
                ),
                "meta_training": {
                    "status": "not_applicable" if arm == "scratch" else "complete",
                    "streams": streams,
                },
                "deployments": deployments,
                "reference_bank_sha256": reference_bank_digest,
                "code": copy.deepcopy(code),
                "environment": {"test_fixture": True},
            }
            _rehash_record(record)
            records.append(record)
    return tuple(records)


def _evidence_records() -> tuple[dict[str, Any], ...]:
    """Construct the original exact four-of-five admission fixture."""

    return _locked_records(EVIDENCE_CONFIG, graph_loss_seeds=frozenset({505}))


def _replication_records() -> tuple[dict[str, Any], ...]:
    """Construct the independent exact eight-of-ten admission fixture."""

    return _locked_records(REPLICATION_CONFIG, graph_loss_seeds=frozenset({8, 9}))


@pytest.fixture(scope="module")
def evidence_records() -> tuple[dict[str, Any], ...]:
    """Provide one complete frozen-profile cohort for admission tests."""

    return _evidence_records()


@pytest.fixture(scope="module")
def replication_records() -> tuple[dict[str, Any], ...]:
    """Provide one complete ten-seed replacement cohort for gate tests."""

    return _replication_records()


def test_original_five_seed_admission_behavior_is_unchanged(
    evidence_records: tuple[dict[str, Any], ...],
) -> None:
    """The historical evidence gate remains exactly four paired wins of five."""

    summary = summarize_fisher_results(evidence_records)

    assert summary["arms"]["graph_m2"]["n_independent_training_seeds"] == 5
    assert summary["admission"]["profile"] == "evidence"
    assert summary["admission"]["admitted"] is True
    for comparison in summary["admission"]["comparisons"].values():
        assert comparison["paired_seed_wins"] == 4
        assert comparison["paired_seed_total"] == 5
        assert comparison["required_paired_seed_wins"] == 4
        assert comparison["required_median_relative_improvement"] == pytest.approx(0.2)


def test_ten_seed_replication_requires_exact_sixty_units_and_eight_wins(
    replication_records: tuple[dict[str, Any], ...],
) -> None:
    """The replacement gate uses ten independent seeds without task pooling."""

    assert len(replication_records) == 60
    summary = summarize_fisher_results(replication_records)

    assert summary["admission"]["profile"] == "replication"
    assert summary["admission"]["admitted"] is True
    for arm in FISHER_ARMS:
        arm_summary = summary["arms"][arm]
        assert arm_summary["n_independent_training_seeds"] == 10
        assert arm_summary["n_nested_tasks_per_seed"] == 4
        assert len(arm_summary["oracle_best"]["seed_values"]) == 10
        expected = np.std(arm_summary["oracle_best"]["seed_values"], ddof=1)
        assert arm_summary["oracle_best"]["sample_std"] == pytest.approx(expected)
    for comparison in summary["admission"]["comparisons"].values():
        assert comparison["paired_seed_wins"] == 8
        assert comparison["paired_seed_total"] == 10
        assert comparison["required_paired_seed_wins"] == 8
        assert comparison["required_median_relative_improvement"] == pytest.approx(0.2)

    with pytest.raises(ValueError, match="same independent training-seed set"):
        summarize_fisher_results(replication_records[:-1])


def test_seven_of_ten_replication_result_is_reported_as_not_admitted(
    replication_records: tuple[dict[str, Any], ...],
) -> None:
    """The gate cannot be weakened after one more paired loss is observed."""

    records = copy.deepcopy(replication_records)
    graph_seed_seven = next(
        record for record in records if record["arm"] == "graph_m2" and record["training_seed"] == 7
    )
    for deployment in graph_seed_seven["deployments"]:
        deployment["metrics"]["oracle_best"] = 0.9
        deployment["metrics"]["final"] = 0.95
    _rehash_record(graph_seed_seven)

    summary = summarize_fisher_results(records)

    assert summary["admission"]["admitted"] is False
    assert summary["admission"]["verdict"] == "mixed"
    for comparison in summary["admission"]["comparisons"].values():
        assert comparison["paired_seed_wins"] == 7
        assert comparison["paired_win_gate_passed"] is False
        assert comparison["median_improvement_gate_passed"] is True


def test_original_and_replication_cohorts_cannot_be_combined(
    evidence_records: tuple[dict[str, Any], ...],
    replication_records: tuple[dict[str, Any], ...],
) -> None:
    """Different config hashes fail before any cross-cohort aggregate is formed."""

    with pytest.raises(ValueError, match="mixed protocol, config, or reference"):
        summarize_fisher_results((evidence_records[0], replication_records[0]))


def test_core_summary_rejects_mixed_cohorts_tasks_and_unbalanced_seeds() -> None:
    """Core aggregation accepts only a paired, scientifically coherent cohort."""

    graph_101 = _synthetic_record("graph_m2", 101, 0.2)
    graph_202 = _synthetic_record("graph_m2", 202, 0.3)
    term_101 = _synthetic_record("term_set", 101, 0.5)
    term_202 = _synthetic_record("term_set", 202, 0.6)

    single_arm = summarize_fisher_results([graph_101, graph_202])
    assert set(single_arm["arms"]) == {"graph_m2"}
    assert single_arm["arms"]["graph_m2"]["n_independent_training_seeds"] == 2

    mixed_config = copy.deepcopy(term_101)
    mixed_config["config_sha256"] = "9" * 64
    with pytest.raises(ValueError, match="mixed protocol, config, or reference"):
        summarize_fisher_results([graph_101, mixed_config])

    reordered_tasks = copy.deepcopy(term_101)
    deployments = reordered_tasks["deployments"]
    assert isinstance(deployments, list)
    deployments.reverse()
    with pytest.raises(ValueError, match="Ordered held task IDs differ"):
        summarize_fisher_results([graph_101, reordered_tasks])

    with pytest.raises(ValueError, match="same independent training-seed set"):
        summarize_fisher_results([graph_101, graph_202, term_101])

    paired = summarize_fisher_results([graph_101, graph_202, term_101, term_202])
    assert set(paired["arms"]) == {"graph_m2", "term_set"}


def test_summary_cli_filters_and_never_overwrites(tmp_path: Path) -> None:
    """Summary output retains hierarchy and is created exclusively."""

    raw_directory = tmp_path / "raw"
    raw_directory.mkdir()
    records = (
        _synthetic_record("graph_m2", 101, 0.2),
        _synthetic_record("graph_m2", 202, 0.3),
        _synthetic_record("term_set", 101, 0.5),
    )
    for record in records:
        path = raw_directory / (f"{record['arm']}--seed-{record['training_seed']}.json")
        path.write_text(json.dumps(record), encoding="utf-8")

    namespace = runpy.run_path(str(SCRIPT_DIRECTORY / "summarize_fisher.py"))
    main = namespace["main"]
    assert callable(main)
    output = tmp_path / "summary.json"
    arguments = [
        "--input",
        str(raw_directory),
        "--output",
        str(output),
        "--arm",
        "graph_m2",
    ]
    assert main(arguments) == 0
    summary = json.loads(output.read_text(encoding="utf-8"))
    assert set(summary["arms"]) == {"graph_m2"}
    assert summary["arms"]["graph_m2"]["n_independent_training_seeds"] == 2
    assert len(summary["arms"]["graph_m2"]["oracle_best"]["seed_values"]) == 2

    original = output.read_bytes()
    with pytest.raises(SystemExit) as error:
        main(arguments)
    assert error.value.code == 2
    assert output.read_bytes() == original
