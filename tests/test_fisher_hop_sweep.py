"""Paired initialization, immutable cross-depth reads and protocol equivalence."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

import amortized_pinn.fisher_hop_sweep as sweep
from amortized_pinn.fisher_experiments import (
    _deploy_one,
    _meta_train_bundle,
    _torch_runtime,
    load_fisher_config,
    prepare_fisher_references,
)

CONFIG = Path(__file__).parents[1] / "configs" / "fisher_smoke.json"


def test_all_depths_have_identical_initial_tensors_and_parameter_counts() -> None:
    """Changing the recurrence count must not change model construction or RNG."""
    config = load_fisher_config(CONFIG)
    models = [sweep.build_hop_model(config, 101, depth) for depth in sweep.DEPTHS]
    initial = models[0].descriptor_model.state_dict()
    for depth, model in zip(sweep.DEPTHS, models, strict=True):
        assert model.descriptor_model.encoder.message_passing_steps == depth
        assert model.parameter_report == models[0].parameter_report
        assert model.model_seed == models[0].model_seed
        assert all(
            torch.equal(value, model.descriptor_model.state_dict()[name])
            for name, value in initial.items()
        )


@pytest.mark.parametrize("depth", [0, 6, -1, True, 1.0])
def test_invalid_depth_rejected(depth: object) -> None:
    """Unsupported depth values must not silently construct another experiment."""
    with pytest.raises(ValueError, match="depth"):
        sweep.build_hop_model(load_fisher_config(CONFIG), 101, depth)


def test_cross_depth_preserves_weights_rng_and_training_depth(tmp_path: Path) -> None:
    """Only the recurrence count changes temporarily during diagnostic reads."""
    config = load_fisher_config(CONFIG)
    with _torch_runtime(config):
        references = prepare_fisher_references(config, tmp_path / "references")
        model = sweep.build_hop_model(config, 101, 3)
        state = {
            name: tensor.clone() for name, tensor in model.descriptor_model.state_dict().items()
        }
        rng = torch.get_rng_state().clone()
        rows = sweep.cross_depth_evaluations(model, references, config.evaluation_batch_size)
        assert [row["read_depth"] for row in rows] == list(sweep.DEPTHS)
        assert all(len(row["cases"]) == 4 for row in rows)
        assert model.descriptor_model.encoder.message_passing_steps == 3
        assert torch.equal(rng, torch.get_rng_state())
        assert all(
            torch.equal(value, model.descriptor_model.state_dict()[name])
            for name, value in state.items()
        )


def test_cross_depth_restores_depth_on_nonfinite_prediction(tmp_path: Path) -> None:
    """A failed forward evaluation must raise and restore the model's depth."""
    config = load_fisher_config(CONFIG)
    with _torch_runtime(config):
        references = prepare_fisher_references(config, tmp_path / "references")
        model = sweep.build_hop_model(config, 101, 3)
        with torch.no_grad():
            next(model.backbone.parameters()).fill_(float("nan"))
        with pytest.raises((FloatingPointError, ValueError)):
            sweep.cross_depth_evaluations(model, references, config.evaluation_batch_size)
        assert model.descriptor_model.encoder.message_passing_steps == 3


def test_two_hop_training_and_adaptation_match_existing_runner(tmp_path: Path) -> None:
    """The original two-hop arm must keep its exact CPU losses and evaluations."""
    config = load_fisher_config(CONFIG)
    config = replace(
        config,
        meta_training=replace(config.meta_training, steps=3),
        deployment=replace(config.deployment, steps=3),
    )
    with _torch_runtime(config):
        references = prepare_fisher_references(config, tmp_path / "references")
        original = sweep.build_hop_model(config, 101, 2)
        history, _ = _meta_train_bundle(original, config, 101, dtype=torch.float32)
        expected = _deploy_one(config, original, references[0], 101, dtype=torch.float32)
        result = sweep._run_depth(
            config, references, 101, 2, tmp_path, lambda stage, completed: None
        )
    assert [row["total"] for row in result["meta_training"]["loss"]] == history.total
    assert result["deployments"][0]["evaluations"] == expected["history"]["evaluations"]
    assert result["status"] == "complete"
    with np.load(tmp_path / "depth-2-H1-fields.npz") as fields:
        assert fields["final"].shape == fields["reference"].shape == (2, 8, 2)
        assert np.isfinite(fields["final"]).all()
        np.testing.assert_array_equal(fields["final"][0], fields["initialized"][0])
        # Float32 trigonometric IC evaluation differs slightly from the float64 reference.
        np.testing.assert_allclose(fields["final"][0], fields["reference"][0], rtol=0, atol=2e-7)


def test_existing_output_directory_is_not_overwritten(tmp_path: Path) -> None:
    """An output collision is an error, including a complete earlier sweep."""
    with pytest.raises(FileExistsError):
        sweep.run_sweep(load_fisher_config(CONFIG), tmp_path)
