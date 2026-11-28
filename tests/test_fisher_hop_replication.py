"""Matched-depth protocol, observer invariance, replay and seed aggregation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from amortized_pinn.fisher_experiments import (
    _torch_runtime,
    load_fisher_config,
    prepare_fisher_references,
)
from amortized_pinn.fisher_hop_ensemble_plots import mean_absolute_errors, summarize_metric
from amortized_pinn.fisher_hop_replication import (
    SEEDS,
    diagnostic_batch,
    diagnostic_loss,
    run_cohort,
    run_matched_depth,
)
from amortized_pinn.fisher_hop_sweep import (
    _held_task,
    _run_depth,
    _write_json,
    build_hop_model,
    run_sweep,
)

CONFIG = Path(__file__).parents[1] / "configs" / "fisher_smoke.json"


def test_diagnostic_grid_has_explicit_axes_and_consumes_no_rng() -> None:
    """The common 32 x 32 grid uses interior (x,t) midpoints in time-major order."""
    rng = torch.get_rng_state().clone()
    batch = diagnostic_batch()
    assert batch.interior.shape == (1024, 2)
    assert batch.interior.dtype == torch.float32
    assert torch.equal(rng, torch.get_rng_state())
    assert torch.all((batch.interior > 0) & (batch.interior < 1))
    torch.testing.assert_close(batch.interior[0], torch.tensor([1 / 64, 1 / 64]), rtol=0, atol=0)
    torch.testing.assert_close(batch.interior[31], torch.tensor([63 / 64, 1 / 64]), rtol=0, atol=0)


def test_physics_diagnostic_does_not_modify_model_gradients_or_rng(tmp_path: Path) -> None:
    """Evaluation must not consume training randomness or accumulate gradients."""
    config = load_fisher_config(CONFIG)
    with _torch_runtime(config):
        reference = prepare_fisher_references(config, tmp_path / "references")[0]
        model = build_hop_model(config, 101, 2)
        task = _held_task(reference, config, "H1", lambda *_: None)
        codes = model.descriptor_model.encoder(task.descriptor)
        state = {
            name: tensor.clone() for name, tensor in model.descriptor_model.state_dict().items()
        }
        for parameter in model.descriptor_model.parameters():
            parameter.grad = torch.ones_like(parameter)
        rng = torch.get_rng_state().clone()
        loss = diagnostic_loss(model.backbone, codes, task)
        assert np.isfinite(loss) and loss >= 0
        assert torch.equal(rng, torch.get_rng_state())
        for name, tensor in model.descriptor_model.state_dict().items():
            assert torch.equal(tensor, state[name])
        assert all(
            torch.all(parameter.grad == 1) for parameter in model.descriptor_model.parameters()
        )


def test_matched_training_and_replay_equal_existing_protocol(tmp_path: Path) -> None:
    """Extra diagnostics and stored fields must preserve the complete trajectory."""
    config = load_fisher_config(CONFIG)
    config = replace(
        config,
        meta_training=replace(config.meta_training, steps=3),
        deployment=replace(config.deployment, steps=3),
    )
    original_dir, matched_dir, replay_dir = (
        tmp_path / name for name in ("original", "matched", "replay")
    )
    for path in (original_dir, matched_dir, replay_dir):
        path.mkdir()
    with _torch_runtime(config):
        references = prepare_fisher_references(config, tmp_path / "references")
        original = _run_depth(config, references, 101, 2, original_dir, lambda *_: None)
        matched = run_matched_depth(config, references, 101, 2, matched_dir, lambda *_: None)
        replay = run_matched_depth(
            config, references, 101, 2, replay_dir, lambda *_: None, meta_source=original_dir
        )
    assert "cross_depth" not in matched
    assert matched["train_depth"] == matched["read_depth"] == 2
    assert matched["meta_training"] == original["meta_training"] == replay["meta_training"]
    for expected, result, repeated in zip(
        original["deployments"], matched["deployments"], replay["deployments"], strict=True
    ):
        assert expected["loss"] == result["loss"] == repeated["loss"]
        for old, new in zip(expected["evaluations"], result["evaluations"], strict=True):
            assert all(new[key] == value for key, value in old.items())
        assert result["evaluations"] == repeated["evaluations"]
        assert [row["step"] for row in result["measurements"]] == [0, 3]
        assert all(np.isfinite(row["physics_loss"]) for row in result["measurements"])
    with np.load(matched_dir / "depth-2-H1-fields.npz") as fields:
        assert fields["predictions"].shape == (2, 2, 8, 2)
        assert fields["predictions"].dtype == np.float32
        np.testing.assert_array_equal(fields["predictions"][0, 0], fields["predictions"][1, 0])
    assert not (replay_dir / "depth-2-meta.pt").exists()


def test_statistics_use_seeds_and_sample_sd() -> None:
    """Five seeds are the replication axis; paired differences retain seed identity."""
    values = np.arange(5, dtype=np.float64)[:, None, None] + np.ones((5, 5, 3))
    summary = summarize_metric(values)
    np.testing.assert_allclose(summary["mean"], 3.0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(summary["sample_sd"], np.sqrt(2.5), rtol=0, atol=1e-14)
    np.testing.assert_allclose(summary["paired_improvement_over_depth2_mean"], 0, rtol=0, atol=0)


def test_error_maps_average_absolute_errors_before_seeds() -> None:
    """Equal positive and negative prediction errors must not cancel in the maps."""
    reference = np.zeros((3, 4, 2), dtype=np.float32)
    predictions = np.ones((2, 5, 3, 3, 4, 2), dtype=np.float32)
    predictions[1] *= -1
    errors = mean_absolute_errors(predictions, reference)
    assert errors.shape == (5, 3, 3, 4, 2)
    np.testing.assert_array_equal(errors, np.ones_like(errors))
    predictions[0, 0, 0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        mean_absolute_errors(predictions, reference)


def test_five_seed_subprocess_pipeline_renders_complete_smoke(tmp_path: Path) -> None:
    """Exercise child commands, checkpoint reuse, cohort aggregation and rendering."""
    config = load_fisher_config(CONFIG)
    config = replace(config, training_seeds=SEEDS)
    config_path = tmp_path / "config.json"
    _write_json(config_path, config.as_dict(), exclusive=True)
    references = tmp_path / "references"
    original = tmp_path / "source-seed101"
    run_sweep(config, original, reference_cache=references)
    output = tmp_path / "cohort"
    run_cohort(config_path, output, references, original, workers=3, timeout_seconds=300)
    assert (output / "figures" / "accuracy.png").is_file()
    assert (output / "figures" / "H1_seed101_final_fields.pdf").is_file()
    assert len(list((output / "figures").glob("*.png"))) == 5
