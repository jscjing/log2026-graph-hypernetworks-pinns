"""Exact interruption/resume tests for grouped meta-training."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

import amortized_pinn.training as training_module
from amortized_pinn.backbone import CoordinateEncoding, SharedFactorizedPINN
from amortized_pinn.descriptors import GraphFeatureSchema, operator_graph_data
from amortized_pinn.encoders import OperatorGraphEncoder
from amortized_pinn.families import CDRCoefficients, build_cdr_spec, cdr_initial_condition
from amortized_pinn.sampling import sample_xt_physics_batch
from amortized_pinn.training import (
    DeploymentCheckpoint,
    GroupedMetaCheckpoint,
    OptimizationConfig,
    PhysicsTask,
    TrainingHistory,
    atomic_save_deployment_checkpoint,
    atomic_save_grouped_checkpoint,
    deploy,
    encode_descriptor,
    load_deployment_checkpoint,
    load_grouped_checkpoint,
    meta_train_grouped,
)


def _components(seed: int):
    """Build fresh deterministic model objects and a two-structure sampler."""

    torch.manual_seed(seed)
    dtype = torch.float64
    schema = GraphFeatureSchema(max_fields=1, n_coordinates=2)
    backbone = SharedFactorizedPINN(
        CoordinateEncoding(2, periodic_axes=(0,)),
        max_fields=1,
        width=6,
        hidden_layers=1,
    ).to(dtype=dtype)
    encoder = OperatorGraphEncoder(
        schema.node_feature_dimension,
        hidden_width=8,
        n_layers=1,
        code_width=6,
        message_passing_steps=1,
    ).to(dtype=dtype)

    def make_task(name: str, coefficients: CDRCoefficients) -> PhysicsTask:
        spec = build_cdr_spec(coefficients)

        def sampler(generator: torch.Generator):
            return sample_xt_physics_batch(
                n_interior=8,
                n_initial=5,
                n_periodic=4,
                x_bounds=(0.0, 1.0),
                t_bounds=(0.0, 1.0),
                generator=generator,
                dtype=dtype,
                device="cpu",
            )

        return PhysicsTask(
            name,
            spec,
            operator_graph_data(spec, schema, dtype=dtype),
            sampler,
            lambda coordinates: cdr_initial_condition(coordinates[:, 0]),
        )

    tasks = {
        "heat": make_task("heat-draw", CDRCoefficients(diffusion=0.03)),
        "reaction": make_task("reaction-draw", CDRCoefficients(reaction=2.0)),
    }
    return backbone, encoder, lambda _step, _generator: tasks


def _state_equal(first: torch.nn.Module, second: torch.nn.Module) -> bool:
    return all(
        torch.equal(first.state_dict()[name], second.state_dict()[name])
        for name in first.state_dict()
    )


def test_grouped_meta_resume_matches_uninterrupted_training_exactly(tmp_path: Path) -> None:
    full_backbone, full_encoder, full_sampler = _components(7)
    full_history = meta_train_grouped(
        full_backbone,
        full_encoder,
        ("heat", "reaction"),
        full_sampler,
        OptimizationConfig(steps=4, learning_rate=2e-4, seed=91),
    )

    partial_backbone, partial_encoder, partial_sampler = _components(7)
    checkpoints: list[GroupedMetaCheckpoint] = []
    partial_history = meta_train_grouped(
        partial_backbone,
        partial_encoder,
        ("heat", "reaction"),
        partial_sampler,
        OptimizationConfig(steps=2, learning_rate=2e-4, seed=91),
        checkpoint_every=2,
        checkpoint_callback=checkpoints.append,
    )
    assert partial_history.steps_completed == 2
    assert len(checkpoints) == 1

    checkpoint_path = tmp_path / "last.pt"
    atomic_save_grouped_checkpoint(
        checkpoint_path,
        checkpoints[0],
        config_sha256="same-science-config",
        run_identity="meta::graph::training-seed=7",
    )
    resumed_state = load_grouped_checkpoint(
        checkpoint_path,
        expected_config_sha256="same-science-config",
        expected_run_identity="meta::graph::training-seed=7",
    )
    resumed_backbone, resumed_encoder, resumed_sampler = _components(999)
    resumed_history = meta_train_grouped(
        resumed_backbone,
        resumed_encoder,
        ("heat", "reaction"),
        resumed_sampler,
        OptimizationConfig(steps=4, learning_rate=2e-4, seed=91),
        resume_from=resumed_state,
    )

    assert resumed_history == full_history
    assert _state_equal(resumed_backbone, full_backbone)
    assert _state_equal(resumed_encoder, full_encoder)


def test_grouped_checkpoint_rejects_config_and_group_mismatch(tmp_path: Path) -> None:
    backbone, encoder, sampler = _components(4)
    checkpoints: list[GroupedMetaCheckpoint] = []
    meta_train_grouped(
        backbone,
        encoder,
        ("heat", "reaction"),
        sampler,
        OptimizationConfig(steps=1, learning_rate=1e-4, seed=3),
        checkpoint_every=1,
        checkpoint_callback=checkpoints.append,
    )
    path = tmp_path / "last.pt"
    atomic_save_grouped_checkpoint(
        path,
        checkpoints[0],
        config_sha256="expected",
        run_identity="meta::identity-check",
    )
    try:
        load_grouped_checkpoint(
            path,
            expected_config_sha256="different",
            expected_run_identity="meta::identity-check",
        )
    except ValueError as error:
        assert "configuration hash" in str(error)
    else:
        raise AssertionError("Expected a configuration mismatch")

    fresh_backbone, fresh_encoder, fresh_sampler = _components(8)
    try:
        meta_train_grouped(
            fresh_backbone,
            fresh_encoder,
            ("reaction", "heat"),
            fresh_sampler,
            OptimizationConfig(steps=2, learning_rate=1e-4, seed=3),
            resume_from=checkpoints[0],
        )
    except ValueError as error:
        assert "group names" in str(error)
    else:
        raise AssertionError("Expected a group-order mismatch")


def test_evaluated_deployment_resume_matches_uninterrupted_exactly(tmp_path: Path) -> None:
    full_backbone, full_encoder, full_sampler = _components(12)
    task = full_sampler(0, torch.Generator())["heat"]
    with torch.no_grad():
        full_codes = encode_descriptor(full_encoder, task)
    coordinates = torch.tensor([[0.1, 0.2], [0.6, 0.8]], dtype=torch.float64)

    def evaluator(model, codes):
        with torch.no_grad():
            return {"prediction_rms": float(model(coordinates, codes).square().mean().sqrt())}

    configuration = OptimizationConfig(steps=4, learning_rate=2e-4, seed=14, report_every=1)
    full = deploy(
        full_backbone,
        full_codes,
        task,
        configuration,
        mode="full",
        evaluator=evaluator,
    )

    partial_backbone, partial_encoder, partial_sampler = _components(12)
    partial_task = partial_sampler(0, torch.Generator())["heat"]
    with torch.no_grad():
        partial_codes = encode_descriptor(partial_encoder, partial_task)
    checkpoints: list[DeploymentCheckpoint] = []
    partial = deploy(
        partial_backbone,
        partial_codes,
        partial_task,
        OptimizationConfig(steps=2, learning_rate=2e-4, seed=14, report_every=1),
        evaluator=evaluator,
        checkpoint_every=2,
        checkpoint_callback=checkpoints.append,
    )
    assert partial.history.steps_completed == 2
    assert [item["step"] for item in partial.history.evaluations] == [0, 1, 2]

    path = tmp_path / "deploy-last.pt"
    atomic_save_deployment_checkpoint(
        path,
        checkpoints[0],
        config_sha256="deploy-config",
        run_identity="deploy::heat::seed=14",
    )
    checkpoint = load_deployment_checkpoint(
        path,
        expected_config_sha256="deploy-config",
        expected_run_identity="deploy::heat::seed=14",
    )
    resumed_backbone, resumed_encoder, resumed_sampler = _components(999)
    resumed_task = resumed_sampler(0, torch.Generator())["heat"]
    with torch.no_grad():
        resumed_codes = encode_descriptor(resumed_encoder, resumed_task)
    resumed = deploy(
        resumed_backbone,
        resumed_codes,
        resumed_task,
        configuration,
        evaluator=evaluator,
        resume_from=checkpoint,
    )

    assert resumed.history == full.history
    assert torch.equal(resumed.codes, full.codes)
    assert _state_equal(resumed.backbone, full.backbone)


def test_checkpoint_load_rejects_wrong_identity_and_legacy_schema(tmp_path: Path) -> None:
    """A same-config checkpoint from another run and schema-v1 file fail early."""

    backbone, encoder, sampler = _components(21)
    checkpoints: list[GroupedMetaCheckpoint] = []
    meta_train_grouped(
        backbone,
        encoder,
        ("heat", "reaction"),
        sampler,
        OptimizationConfig(steps=1, learning_rate=1e-4, seed=6),
        checkpoint_every=1,
        checkpoint_callback=checkpoints.append,
    )
    path = tmp_path / "identity.pt"
    atomic_save_grouped_checkpoint(
        path,
        checkpoints[0],
        config_sha256="same-config",
        run_identity="meta::arm=graph::training-seed=21",
    )
    with pytest.raises(ValueError, match="run identity"):
        load_grouped_checkpoint(
            path,
            expected_config_sha256="same-config",
            expected_run_identity="meta::arm=set::training-seed=21",
        )

    legacy_path = tmp_path / "legacy-v1.pt"
    torch.save(
        {
            "schema_version": 1,
            "config_sha256": "same-config",
            "checkpoint": checkpoints[0],
        },
        legacy_path,
    )
    with pytest.raises(ValueError, match="Unsupported or malformed"):
        load_grouped_checkpoint(
            legacy_path,
            expected_config_sha256="same-config",
            expected_run_identity="meta::arm=graph::training-seed=21",
        )


def test_accelerator_mapped_load_normalizes_all_rng_states_to_cpu(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """CPU-only CI exercises accelerator map requests through a mocked loader."""

    generator_state = torch.Generator(device="cpu").manual_seed(3).get_state()
    global_state = torch.get_rng_state()
    simulated_cuda_state = torch.arange(32, dtype=torch.uint8)
    grouped = GroupedMetaCheckpoint(
        group_names=("heat",),
        steps_completed=0,
        backbone_state={},
        encoder_state={},
        optimizer_state={},
        sampling_generator_state=generator_state,
        torch_rng_state=global_state,
        cuda_rng_state_all=(simulated_cuda_state,),
        history=TrainingHistory(steps_completed=0),
        best=float("inf"),
        stale_steps=0,
    )
    deployment = DeploymentCheckpoint(
        mode="full",
        task_name="heat",
        steps_completed=0,
        backbone_state={},
        codes=torch.zeros((1, 1, 1)),
        optimizer_state={},
        sampling_generator_state=generator_state,
        torch_rng_state=global_state,
        cuda_rng_state_all=(simulated_cuda_state,),
        history=TrainingHistory(steps_completed=0),
        best=float("inf"),
        stale_steps=0,
    )
    original_grouped_pointer = grouped.sampling_generator_state.data_ptr()
    original_deployment_pointer = deployment.sampling_generator_state.data_ptr()
    payloads = {
        "grouped.pt": {
            "schema_version": 2,
            "config_sha256": "config",
            "run_identity": "meta::run",
            "checkpoint": grouped,
        },
        "deployment.pt": {
            "schema_version": 2,
            "config_sha256": "config",
            "run_identity": "deploy::run",
            "checkpoint": deployment,
        },
    }

    def fake_load(path: Path, *, map_location: object, weights_only: bool) -> object:
        assert str(map_location) == "cuda:7"
        assert weights_only is False
        return payloads[Path(path).name]

    monkeypatch.setattr(training_module.torch, "load", fake_load)
    loaded_grouped = load_grouped_checkpoint(
        tmp_path / "grouped.pt",
        expected_config_sha256="config",
        expected_run_identity="meta::run",
        map_location="cuda:7",
    )
    loaded_deployment = load_deployment_checkpoint(
        tmp_path / "deployment.pt",
        expected_config_sha256="config",
        expected_run_identity="deploy::run",
        map_location="cuda:7",
    )

    assert loaded_grouped.sampling_generator_state.data_ptr() != original_grouped_pointer
    assert loaded_deployment.sampling_generator_state.data_ptr() != original_deployment_pointer
    for checkpoint in (loaded_grouped, loaded_deployment):
        states = (
            checkpoint.sampling_generator_state,
            checkpoint.torch_rng_state,
            *checkpoint.cuda_rng_state_all,
        )
        assert all(state.device.type == "cpu" for state in states)
        assert all(state.dtype == torch.uint8 for state in states)
        assert torch.equal(checkpoint.cuda_rng_state_all[0], simulated_cuda_state)
