"""Scientific interface tests for the bounded two-field Iwata comparison."""

import numpy as np
import pytest
import torch

from amortized_pinn.fisher_cost_experiment import residual_loss, threshold_times
from amortized_pinn.fisher_protocols import (
    fisher_initial_target_torch,
    make_fisher_hard_initial_transform,
    sample_grouped_fisher_draw,
)
from amortized_pinn.iwata_fisher import JET, MONOMIALS, build_iwata, polynomial_coefficients
from amortized_pinn.physics import LossWeights, physics_loss


def test_dictionary_evaluates_same_polynomial() -> None:
    """Signs, powers, and residual ownership must reproduce every term exactly."""
    draw = sample_grouped_fisher_draw(
        n_interior=8, generator=torch.Generator().manual_seed(19), dtype=torch.float32, device="cpu"
    )
    jet = np.random.default_rng(14).normal(size=12)
    monomials = np.array([np.prod(jet[list(indices)]) for indices in MONOMIALS])
    for task in draw.instances:
        spec = task.specification()
        coefficients = polynomial_coefficients(spec, device="cpu").reshape(2, 91).double().numpy()
        expected = []
        for equation in spec.equations:
            expected.append(
                sum(
                    term.coefficient
                    * np.prod(
                        [
                            jet[JET.index((factor.field, factor.derivative_orders))]
                            for factor in term.factors
                        ]
                    )
                    for term in equation.terms
                )
            )
        np.testing.assert_allclose(coefficients @ monomials, expected, rtol=2e-7, atol=2e-7)
    uncoupled = polynomial_coefficients(draw.instances[0].specification(), device="cpu")
    one_way = polynomial_coefficients(draw.instances[1].specification(), device="cpu")
    assert torch.count_nonzero(one_way - uncoupled) == 1


def test_conditions_and_gradients() -> None:
    """Hard IC/periodicity hold, and both encoder and decoder receive physics gradients."""
    model, encoder = build_iwata(8, 101, "cpu")
    draw = sample_grouped_fisher_draw(
        n_interior=8, generator=torch.Generator().manual_seed(20), dtype=torch.float32, device="cpu"
    )
    spec = draw.instances[1].specification()
    latent = encoder(polynomial_coefficients(spec, device="cpu"))
    transform = make_fisher_hard_initial_transform()
    initial = torch.tensor([[0.1, 0.0], [0.7, 0.0]])
    torch.testing.assert_close(
        transform(model(initial, latent), initial),
        fisher_initial_target_torch(initial),
        rtol=0,
        atol=0,
    )
    boundary = torch.tensor([[0.0, 0.4], [1.0, 0.4]])
    values = transform(model(boundary, latent), boundary)
    torch.testing.assert_close(values[0], values[1], rtol=2e-6, atol=2e-6)
    loss = residual_loss(model, latent, spec, draw.collocation.interior)
    loss.backward()
    for module in (model, encoder):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
        assert sum(float(p.grad.abs().sum()) for p in module.parameters()) > 0


def test_adaptation_keeps_encoder_fixed() -> None:
    """Target refinement updates z and decoder, without gradients through the encoder."""
    model, encoder = build_iwata(8, 202, "cpu")
    draw = sample_grouped_fisher_draw(
        n_interior=8, generator=torch.Generator().manual_seed(2), dtype=torch.float32, device="cpu"
    )
    spec = draw.instances[2].specification()
    with torch.no_grad():
        latent = torch.nn.Parameter(encoder(polynomial_coefficients(spec, device="cpu")).clone())
    before = latent.detach().clone()
    optimizer = torch.optim.Adam([*model.parameters(), latent], lr=2e-4)
    residual_loss(model, latent, spec, draw.collocation.interior).backward()
    optimizer.step()
    assert not torch.equal(latent, before)
    assert all(p.grad is None for p in encoder.parameters())


def test_shared_graph_objective() -> None:
    """The timing runner's residual mean equals the existing graph training objective."""
    from amortized_pinn.backbone import CoordinateEncoding, SharedFactorizedPINN

    torch.manual_seed(4)
    model = SharedFactorizedPINN(
        CoordinateEncoding(2, (0,), (1.0, 2.0, 3.0, 4.0)),
        max_fields=2,
        width=8,
        hidden_layers=3,
        activation="tanh",
    )
    codes = torch.ones(2, 3, 8, requires_grad=True)
    draw = sample_grouped_fisher_draw(
        n_interior=8, generator=torch.Generator().manual_seed(3), dtype=torch.float32, device="cpu"
    )
    spec = draw.instances[1].specification()
    actual = residual_loss(model, codes, spec, draw.collocation.interior)
    expected = physics_loss(
        model,
        codes,
        spec,
        draw.collocation,
        weights=LossWeights(residual=1, initial=0, periodic=0, orthogonality=0),
        prediction_transform=make_fisher_hard_initial_transform(),
    ).total
    torch.testing.assert_close(actual, expected, rtol=1e-7, atol=1e-7)


def test_thresholds_keep_failed_runs_and_zero_step_hits() -> None:
    """A missed target stays censored; initial successes cost zero optimizer steps."""
    result = threshold_times(
        [
            {"step": 0, "relative_l2": 0.09, "optimizer_seconds": 0.0},
            {"step": 100, "relative_l2": 0.009, "optimizer_seconds": 1.2},
        ]
    )
    assert result["0.1"]["step"] == 0
    assert result["0.01"]["step"] == 100
    assert result["0.005"] == {"reached": False, "step": None, "optimizer_seconds": None}


def test_invalid_latent_shape() -> None:
    """Reject misaligned representations rather than broadcasting across fields."""
    model, _ = build_iwata(8, 101, "cpu")
    with pytest.raises(ValueError, match="Latent shape"):
        model(torch.rand(4, 2), torch.rand(2, 8))
