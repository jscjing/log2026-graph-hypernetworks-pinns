"""Autograd residual, backbone, meta-training, and deployment tests."""

from __future__ import annotations

import math
from copy import deepcopy

import pytest
import torch

from amortized_pinn.backbone import CoordinateEncoding, SharedFactorizedPINN
from amortized_pinn.descriptors import GraphFeatureSchema, operator_graph_data
from amortized_pinn.encoders import OperatorGraphEncoder
from amortized_pinn.families import (
    CDRCoefficients,
    FisherKPPCoefficients,
    build_cdr_spec,
    build_fisher_kpp_spec,
    cdr_initial_condition,
)
from amortized_pinn.physics import LossWeights, PhysicsBatch, evaluate_residuals, physics_loss
from amortized_pinn.sampling import sample_xt_physics_batch
from amortized_pinn.training import (
    OptimizationConfig,
    PhysicsTask,
    deploy,
    encode_descriptor,
    meta_train,
    meta_train_grouped,
)


def test_analytic_advection_wave_has_near_zero_residual() -> None:
    speed = 2.5
    spec = build_cdr_spec(CDRCoefficients(advection=speed))
    coordinates = torch.rand(40, 2, dtype=torch.float64, requires_grad=True)
    x, t = coordinates[:, 0], coordinates[:, 1]
    predictions = torch.sin(2.0 * torch.pi * (x - speed * t))[:, None]
    residual = evaluate_residuals(spec, coordinates, predictions)
    assert residual.shape == (40, 1)
    assert float(residual.detach().abs().max()) < 1e-10


def _tiny_components() -> (
    tuple[SharedFactorizedPINN, OperatorGraphEncoder, PhysicsTask, torch.dtype]
):
    dtype = torch.float64
    spec = build_cdr_spec(CDRCoefficients(diffusion=0.03, reaction=1.0))
    schema = GraphFeatureSchema(max_fields=1, n_coordinates=2)
    graph = operator_graph_data(spec, schema, dtype=dtype)
    backbone = SharedFactorizedPINN(
        CoordinateEncoding(2, periodic_axes=(0,), frequencies=(1.0,)),
        max_fields=1,
        width=8,
        hidden_layers=1,
    ).to(dtype=dtype)
    encoder = OperatorGraphEncoder(
        schema.node_feature_dimension,
        hidden_width=10,
        n_layers=1,
        code_width=8,
        message_passing_steps=2,
    ).to(dtype=dtype)

    def sampler(generator: torch.Generator):
        return sample_xt_physics_batch(
            n_interior=12,
            n_initial=8,
            n_periodic=8,
            x_bounds=(0.0, 1.0),
            t_bounds=(0.0, 1.0),
            generator=generator,
            dtype=dtype,
            device="cpu",
        )

    def initial_target(coordinates: torch.Tensor) -> torch.Tensor:
        return cdr_initial_condition(coordinates[:, 0])

    task = PhysicsTask(spec.name, spec, graph, sampler, initial_target)
    return backbone, encoder, task, dtype


def test_backbone_shape_and_code_gradients() -> None:
    backbone, _encoder, _task, dtype = _tiny_components()
    coordinates = torch.rand(9, 2, dtype=dtype)
    codes = torch.ones(1, 1, 8, dtype=dtype, requires_grad=True)
    prediction = backbone(coordinates, codes)
    assert prediction.shape == (9, 1)
    prediction.square().mean().backward()
    assert codes.grad is not None
    assert torch.isfinite(codes.grad).all()


def test_public_backbone_aligned_activation_and_initialization_are_explicit() -> None:
    """The public-code-aligned variant must be deterministic and bounded."""

    torch.manual_seed(31)
    backbone = SharedFactorizedPINN(
        CoordinateEncoding(2),
        max_fields=1,
        width=6,
        hidden_layers=2,
        activation="tanh",
        basis_initialization="uniform_scaled",
    ).to(dtype=torch.float64)
    for basis in (*backbone.left_bases, *backbone.right_bases):
        assert float(basis.detach().min()) >= 0.0
        assert float(basis.detach().max()) <= 1.0 / 6.0
    coordinates = torch.rand(7, 2, dtype=torch.float64)
    codes = torch.ones(1, 2, 6, dtype=torch.float64, requires_grad=True)
    predictions = backbone(coordinates, codes)
    predictions.square().mean().backward()
    assert predictions.shape == (7, 1)
    assert codes.grad is not None
    assert torch.isfinite(codes.grad).all()


def test_meta_train_and_frozen_deploy_are_finite_and_respect_step_count() -> None:
    backbone, encoder, task, _dtype = _tiny_components()
    configuration = OptimizationConfig(
        steps=3,
        learning_rate=5e-4,
        seed=12,
        loss_weights=LossWeights(residual=1.0, initial=1.0, periodic=1.0, orthogonality=1e-4),
        gradient_clip_norm=5.0,
    )
    history = meta_train(backbone, encoder, (task,), configuration)
    assert history.steps_completed == 3
    assert history.termination == "max_steps"
    assert all(math.isfinite(value) for value in history.total)

    with torch.no_grad():
        initial_codes = encode_descriptor(encoder, task)
    original_bases = (*backbone.left_bases, *backbone.right_bases)
    bases_before = [parameter.detach().clone() for parameter in original_bases]
    deployed = deploy(backbone, initial_codes, task, configuration, mode="frozen_bases")
    adapted_bases = (*deployed.backbone.left_bases, *deployed.backbone.right_bases)
    bases_after = [parameter.detach() for parameter in adapted_bases]
    assert deployed.history.steps_completed == 3
    pairs = zip(bases_before, bases_after, strict=True)
    assert all(torch.equal(before, after) for before, after in pairs)
    assert all(math.isfinite(value) for value in deployed.history.total)


def test_sampling_repeats_exactly_for_equal_seed() -> None:
    kwargs = dict(
        n_interior=5,
        n_initial=4,
        n_periodic=3,
        x_bounds=(0.0, 1.0),
        t_bounds=(0.0, 1.0),
        dtype=torch.float64,
        device="cpu",
    )
    first = sample_xt_physics_batch(generator=torch.Generator().manual_seed(99), **kwargs)
    second = sample_xt_physics_batch(generator=torch.Generator().manual_seed(99), **kwargs)
    assert torch.equal(first.interior, second.interior)
    assert torch.equal(first.initial, second.initial)
    assert torch.equal(first.periodic_left, second.periodic_left)
    assert torch.equal(first.periodic_right, second.periodic_right)


def test_grouped_meta_step_averages_one_task_per_named_structure() -> None:
    backbone, encoder, first_task, dtype = _tiny_components()
    second_spec = build_cdr_spec(CDRCoefficients(advection=2.0))
    second_graph = operator_graph_data(
        second_spec, GraphFeatureSchema(max_fields=1, n_coordinates=2), dtype=dtype
    )
    fixed_batch = sample_xt_physics_batch(
        n_interior=9,
        n_initial=7,
        n_periodic=6,
        x_bounds=(0.0, 1.0),
        t_bounds=(0.0, 1.0),
        generator=torch.Generator().manual_seed(4),
        dtype=dtype,
        device="cpu",
    )

    def fixed_sampler(_generator: torch.Generator) -> PhysicsBatch:
        return fixed_batch

    second_task = PhysicsTask(
        "convection-draw",
        second_spec,
        second_graph,
        fixed_sampler,
        lambda coordinates: cdr_initial_condition(coordinates[:, 0]),
    )
    first_fixed = PhysicsTask(
        "fisher-draw",
        first_task.spec,
        first_task.descriptor,
        fixed_sampler,
        first_task.initial_target,
    )
    backbone_before = deepcopy(backbone)
    encoder_before = deepcopy(encoder)
    data_weights = LossWeights(residual=1.0, initial=1.0, periodic=1.0)
    expected_losses = []
    for task in (first_fixed, second_task):
        expected_losses.append(
            physics_loss(
                backbone_before,
                encode_descriptor(encoder_before, task),
                task.spec,
                fixed_batch,
                weights=data_weights,
                initial_target=task.initial_target,
            ).total
        )
    expected = float(torch.stack(expected_losses).mean().detach())

    history = meta_train_grouped(
        backbone,
        encoder,
        ("fisher", "convection"),
        lambda _step, _generator: {"fisher": first_fixed, "convection": second_task},
        OptimizationConfig(steps=1, learning_rate=1e-4, seed=17, loss_weights=data_weights),
    )
    assert history.total == pytest.approx([expected])
    assert history.task_groups == [("fisher-draw", "convection-draw")]
    assert history.steps_completed == 1


def test_grouped_meta_sampler_rejects_missing_structure() -> None:
    backbone, encoder, task, _dtype = _tiny_components()
    with pytest.raises(ValueError, match="exactly one task per group"):
        meta_train_grouped(
            backbone,
            encoder,
            ("heat", "reaction"),
            lambda _step, _generator: {"heat": task},
            OptimizationConfig(steps=1, learning_rate=1e-4, seed=1),
        )


def test_per_equation_residual_weights_match_manual_coupled_loss() -> None:
    dtype = torch.float64
    spec = build_fisher_kpp_spec(FisherKPPCoefficients(0.1, 1.0, 2.0, 0.2, 1.5, 2.5, None, None))
    backbone = SharedFactorizedPINN(
        CoordinateEncoding(2), max_fields=2, width=4, hidden_layers=1
    ).to(dtype=dtype)
    codes = torch.ones(2, 1, 4, dtype=dtype)
    batch = PhysicsBatch(torch.rand(5, 2, dtype=dtype))

    def residuals(_spec, coordinates, _predictions):
        return torch.stack(
            (torch.ones(coordinates.shape[0]), 2.0 * torch.ones(coordinates.shape[0])), dim=1
        ).to(dtype=dtype)

    loss = physics_loss(
        backbone,
        codes,
        spec,
        batch,
        weights=LossWeights(residual_equations=(0.003, 0.997)),
        residual_evaluator=residuals,
    )
    assert float(loss.residual) == pytest.approx(0.003 * 1.0 + 0.997 * 4.0)
