"""Tests for the fail-closed CDR_CORE_CARD_V3 compatibility layer."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from amortized_pinn.families import CDRCoefficients, build_cdr_spec
from amortized_pinn.legacy_cdr_backbone import (
    LEGACY_CDR_BACKBONE_PARAMETERS,
    LegacyCDRBackbone,
    configure_legacy_cdr_deployment,
    legacy_cdr_backbone_parameter_ledger,
    legacy_cdr_deployment_codes,
    legacy_cdr_scratch_codes,
)
from amortized_pinn.legacy_cdr_descriptors import (
    LEGACY_CDR_GRAPH_DERIVATIVE_SLICE,
    LEGACY_CDR_GRAPH_FEATURE_WIDTH,
    LEGACY_CDR_GRAPH_FIELD_SLICE,
    LEGACY_CDR_GRAPH_KIND_SLICE,
    LEGACY_CDR_GRAPH_TERM_SLICE,
    LegacyCDRGraphConventions,
    legacy_cdr_coefficient_vector,
    legacy_cdr_high_reaction_statistics,
    legacy_cdr_in_scope_statistics,
    legacy_cdr_onset_statistics,
    legacy_cdr_operator_graph_data,
    legacy_cdr_symmetric_row_normalized_adjacency,
    legacy_cdr_term_set_data,
)
from amortized_pinn.legacy_cdr_encoders import (
    LegacyCDRParameterMismatchError,
    build_submitted_exact_legacy_cdr_encoder,
    legacy_cdr_encoder_ledger,
    legacy_cdr_graph_encoder_count,
    legacy_cdr_set_encoder_count,
    legacy_cdr_vector_encoder_count,
    validate_legacy_cdr_encoder_parameter_inventory,
)
from amortized_pinn.legacy_cdr_loss import (
    LegacyCDRLossContract,
    legacy_cdr_deploy_objective,
    legacy_cdr_meta_objective,
)


def _count_parameters(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


def _submitted_backbone(
    *,
    width: int = 256,
    coded_layers: int = 3,
) -> LegacyCDRBackbone:
    """Construct the recovered raw-code submitted backbone."""

    return LegacyCDRBackbone(
        width=width,
        coded_layers=coded_layers,
        code_transform="submitted_direct_code",
    )


def test_backbone_parameter_formula_reconciles_exact_v3_total() -> None:
    ledger = legacy_cdr_backbone_parameter_ledger()
    assert ledger.input_affine == 768
    assert ledger.output_affine == 257
    assert ledger.factor_bases == 393_216
    assert ledger.coded_layer_biases == 768
    assert ledger.total == LEGACY_CDR_BACKBONE_PARAMETERS == 395_009

    small = legacy_cdr_backbone_parameter_ledger(width=4, coded_layers=2)
    assert small.total == 2 * 2 * 4**2 + 2 * 4 + (2 * 4 + 4) + (4 + 1)


def test_backbone_registers_layer_biases_and_recovered_initialization() -> None:
    torch.manual_seed(10)
    backbone = _submitted_backbone()
    assert _count_parameters(backbone) == 395_009
    assert sum(bias.numel() for bias in backbone.layer_biases) == 768
    assert all(torch.equal(bias, torch.zeros_like(bias)) for bias in backbone.layer_biases)

    identity = torch.eye(256)
    for left, right in zip(backbone.left_bases, backbone.right_bases, strict=True):
        assert torch.allclose(left.T @ left, identity, atol=2e-5, rtol=2e-5)
        assert torch.allclose(right @ right.T, identity, atol=2e-5, rtol=2e-5)

    input_bound = 1.0 / math.sqrt(2.0)
    output_bound = 1.0 / math.sqrt(256.0)
    assert float(backbone.input_layer.weight.abs().max()) <= input_bound
    assert float(backbone.input_layer.bias.abs().max()) <= input_bound
    assert float(backbone.output_layer.weight.abs().max()) <= output_bound
    assert float(backbone.output_layer.bias.abs().max()) <= output_bound


def test_backbone_construction_consumes_submitted_seed_order() -> None:
    seed = 314
    width = 4
    coded_layers = 2
    torch.manual_seed(seed)
    expected_input = nn.Linear(2, width, dtype=torch.float32)
    expected_left: list[torch.Tensor] = []
    expected_right: list[torch.Tensor] = []
    for _ in range(coded_layers):
        left = torch.empty(width, width, dtype=torch.float32)
        right = torch.empty(width, width, dtype=torch.float32)
        nn.init.orthogonal_(left, gain=1.0)
        nn.init.orthogonal_(right, gain=1.0)
        expected_left.append(left)
        expected_right.append(right)
    expected_output = nn.Linear(width, 1, dtype=torch.float32)

    torch.manual_seed(seed)
    actual = _submitted_backbone(width=width, coded_layers=coded_layers)
    assert torch.equal(actual.input_layer.weight, expected_input.weight)
    assert torch.equal(actual.input_layer.bias, expected_input.bias)
    for observed, expected in zip(actual.left_bases, expected_left, strict=True):
        assert torch.equal(observed, expected)
    for observed, expected in zip(actual.right_bases, expected_right, strict=True):
        assert torch.equal(observed, expected)
    assert torch.equal(actual.output_layer.weight, expected_output.weight)
    assert torch.equal(actual.output_layer.bias, expected_output.bias)


def test_backbone_forward_shape_dtype_and_code_contract() -> None:
    torch.manual_seed(2)
    backbone = _submitted_backbone(width=5, coded_layers=2)
    coordinates = torch.rand(7, 2, dtype=torch.float32)
    codes = torch.ones(1, 2, 5, dtype=torch.float32, requires_grad=True)
    predictions = backbone(coordinates, codes)
    assert predictions.shape == (7, 1)
    assert torch.isfinite(predictions).all()
    predictions.square().mean().backward()
    assert codes.grad is not None and torch.isfinite(codes.grad).all()

    with pytest.raises(TypeError, match="torch.float32"):
        backbone(coordinates.to(torch.float64), codes.to(torch.float64))
    with pytest.raises(ValueError, match="codes must have shape"):
        backbone(coordinates, torch.ones(2, 5))
    with pytest.raises(TypeError, match="torch.Tensor objects"):
        backbone([[0.0, 0.0]], codes)  # type: ignore[arg-type]


def test_backbone_defaults_to_direct_codes_and_rejects_old_candidates() -> None:
    backbone = LegacyCDRBackbone(width=2, coded_layers=1)
    with torch.no_grad():
        backbone.input_layer.weight.fill_(1.0)
        backbone.input_layer.bias.zero_()
        backbone.left_bases[0].copy_(torch.eye(2))
        backbone.right_bases[0].copy_(torch.eye(2))
        backbone.layer_biases[0].zero_()
        backbone.output_layer.weight.fill_(1.0)
        backbone.output_layer.bias.zero_()
    coordinates = torch.ones(1, 2, dtype=torch.float32)
    negative_codes = -torch.ones(1, 1, 2, dtype=torch.float32)
    assert not torch.equal(backbone(coordinates, negative_codes), torch.zeros(1, 1))
    assert backbone.artifact_equivalence_recovered is True
    with pytest.raises(ValueError, match="submitted_direct_code"):
        LegacyCDRBackbone(  # type: ignore[arg-type]
            width=2,
            coded_layers=1,
            code_transform="card_v3_candidate_relu_in_layer",
        )


def test_orthogonality_is_summed_frobenius_not_normalized_mean() -> None:
    backbone = _submitted_backbone(width=2, coded_layers=1)
    with torch.no_grad():
        backbone.left_bases[0].copy_(2.0 * torch.eye(2))
        backbone.right_bases[0].copy_(torch.eye(2))
    # ||(2I)^T(2I)-I||_F^2 = ||3I||_F^2 = 18.
    assert float(backbone.orthogonality_penalty()) == pytest.approx(18.0)

    residual = torch.ones(5, dtype=torch.float32)
    initial = 2.0 * torch.ones(5, dtype=torch.float32)
    periodic = 3.0 * torch.ones(5, dtype=torch.float32)
    objective = legacy_cdr_meta_objective(residual, initial, periodic, backbone)
    assert float(objective) == pytest.approx(6.0 + 1e-4 * 18.0, rel=1e-6)


def test_loss_contracts_reject_periodic_derivative_and_wrong_scale() -> None:
    assert LegacyCDRLossContract.meta().orthogonality == 1e-4
    assert LegacyCDRLossContract.deploy().orthogonality == 0.0
    with pytest.raises(ValueError, match="do not match"):
        LegacyCDRLossContract("meta", 1.0, 1.0, 1.0, 0.0, 0.0)

    scalar = torch.tensor(1.0, dtype=torch.float32)
    assert float(legacy_cdr_deploy_objective(scalar, scalar, scalar)) == pytest.approx(3.0)
    with pytest.raises(ValueError, match="no periodic-derivative"):
        legacy_cdr_deploy_objective(scalar, scalar, scalar, periodic_dx_loss=scalar)

    backbone = _submitted_backbone(width=2, coded_layers=1)
    five = torch.ones(5, dtype=torch.float32)
    with pytest.raises(ValueError, match="no periodic-derivative"):
        legacy_cdr_meta_objective(five, five, five, backbone, periodic_dx_losses=five)
    with pytest.raises(ValueError, match="exactly 5 or 7"):
        legacy_cdr_meta_objective(torch.ones(6), torch.ones(6), torch.ones(6), backbone)
    with pytest.raises(TypeError, match="residual_losses must be a torch.Tensor"):
        legacy_cdr_meta_objective([1.0] * 5, five, five, backbone)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="negative mean-squared"):
        legacy_cdr_meta_objective(-five, five, five, backbone)
    with pytest.raises(ValueError, match="negative mean-squared"):
        legacy_cdr_deploy_objective(-scalar, scalar, scalar)
    with pytest.raises(TypeError, match="parameters must remain torch.float32"):
        legacy_cdr_meta_objective(
            five,
            five,
            five,
            _submitted_backbone(width=2, coded_layers=1).double(),
        )


def test_deployment_code_detach_and_full_frozen_parameter_sets() -> None:
    backbone = _submitted_backbone(width=4, coded_layers=2)
    source = torch.ones(1, 2, 4, dtype=torch.float32, requires_grad=True) * 2.0
    codes = legacy_cdr_deployment_codes(source, backbone)
    assert codes.is_leaf and codes.requires_grad
    assert codes.grad_fn is None

    full = configure_legacy_cdr_deployment(backbone, codes, mode="full")
    assert codes in full
    assert all(parameter.requires_grad for parameter in backbone.parameters())

    frozen = configure_legacy_cdr_deployment(backbone, codes, mode="frozen_bases")
    assert codes in frozen
    assert all(parameter.requires_grad for parameter in backbone.input_layer.parameters())
    assert all(parameter.requires_grad for parameter in backbone.output_layer.parameters())
    assert not any(
        parameter.requires_grad
        for parameter in (*backbone.left_bases, *backbone.right_bases, *backbone.layer_biases)
    )

    scratch = legacy_cdr_scratch_codes(backbone)
    assert torch.equal(scratch, torch.ones(1, 2, 4))
    with pytest.raises(ValueError, match="nonnegative"):
        legacy_cdr_deployment_codes(-torch.ones(1, 2, 4), backbone)


def test_deployment_validation_precedes_trainability_mutation() -> None:
    backbone = _submitted_backbone(width=3, coded_layers=1)
    backbone.freeze_factor_bases()
    trainability_before = {
        name: parameter.requires_grad for name, parameter in backbone.named_parameters()
    }

    wrong_dtype = nn.Parameter(torch.ones(1, 1, 3, dtype=torch.float64))
    with pytest.raises(TypeError, match="torch.float32"):
        configure_legacy_cdr_deployment(backbone, wrong_dtype, mode="full")
    assert trainability_before == {
        name: parameter.requires_grad for name, parameter in backbone.named_parameters()
    }

    nonfinite = nn.Parameter(torch.full((1, 1, 3), float("nan"), dtype=torch.float32))
    with pytest.raises(FloatingPointError, match="NaN or Inf"):
        configure_legacy_cdr_deployment(backbone, nonfinite, mode="full")
    assert trainability_before == {
        name: parameter.requires_grad for name, parameter in backbone.named_parameters()
    }

    with pytest.raises(ValueError, match="share one device"):
        legacy_cdr_scratch_codes(backbone, device="meta")
    meta_codes = torch.ones(1, 1, 3, dtype=torch.float32, device="meta")
    with pytest.raises(ValueError, match="share one device"):
        legacy_cdr_deployment_codes(meta_codes, backbone)

    double_backbone = _submitted_backbone(width=3, coded_layers=1).double()
    double_backbone.freeze_factor_bases()
    double_trainability = {
        name: parameter.requires_grad for name, parameter in double_backbone.named_parameters()
    }
    float_codes = nn.Parameter(torch.ones(1, 1, 3, dtype=torch.float32))
    with pytest.raises(TypeError, match="parameters must remain torch.float32"):
        configure_legacy_cdr_deployment(double_backbone, float_codes, mode="full")
    assert double_trainability == {
        name: parameter.requires_grad for name, parameter in double_backbone.named_parameters()
    }
    with pytest.raises(TypeError, match="parameters must remain torch.float32"):
        legacy_cdr_scratch_codes(double_backbone)
    with pytest.raises(TypeError, match="parameters must remain torch.float32"):
        legacy_cdr_deployment_codes(float_codes, double_backbone)

    corrupted_backbone = _submitted_backbone(width=3, coded_layers=1)
    corrupted_backbone.freeze_factor_bases()
    corrupted_trainability = {
        name: parameter.requires_grad for name, parameter in corrupted_backbone.named_parameters()
    }
    with torch.no_grad():
        next(corrupted_backbone.parameters()).view(-1)[0] = float("inf")
    with pytest.raises(FloatingPointError, match="NaN or Inf"):
        configure_legacy_cdr_deployment(corrupted_backbone, float_codes, mode="full")
    assert corrupted_trainability == {
        name: parameter.requires_grad for name, parameter in corrupted_backbone.named_parameters()
    }


def test_vector_uses_recovered_high_reaction_stats_and_absent_zero() -> None:
    statistics = legacy_cdr_high_reaction_statistics()
    assert statistics["a"].mean == 7.0
    assert statistics["a"].standard_deviation == 3.5355339159327377
    assert statistics["D"].mean == -2.0
    assert statistics["D"].standard_deviation == 0.7071067911865476
    assert statistics["r"].mean == 5.5
    assert statistics["r"].standard_deviation == 3.1819805253394637

    spec = build_cdr_spec(CDRCoefficients(advection=9.5, diffusion=0.01))
    descriptor = legacy_cdr_coefficient_vector(spec, statistics)
    assert descriptor.shape == (3,)
    assert descriptor[0].item() == pytest.approx(1.0 / math.sqrt(2.0))
    assert descriptor[1].item() == pytest.approx(0.0)
    assert descriptor[2].item() == 0.0

    with pytest.raises(ValueError, match="exactly the protocol-level keys"):
        legacy_cdr_coefficient_vector(spec, {"a": statistics["a"], "D": statistics["D"]})
    with pytest.raises(ValueError, match="exactly the protocol-level keys"):
        legacy_cdr_coefficient_vector(spec, {**statistics, "unused": statistics["a"]})
    with pytest.raises(TypeError, match="torch.float32"):
        legacy_cdr_coefficient_vector(spec, statistics, dtype=torch.float64)

    in_scope = legacy_cdr_in_scope_statistics()
    assert (in_scope["a"].mean, in_scope["a"].standard_deviation) == pytest.approx(
        (3.0124400442557753, 0.583799449362337)
    )
    assert (in_scope["D"].mean, in_scope["D"].standard_deviation) == pytest.approx(
        (-2.0029146396976452, 0.5737164428233179)
    )
    assert (in_scope["r"].mean, in_scope["r"].standard_deviation) == pytest.approx(
        (2.4841420400017262, 0.8637593023122397)
    )
    onset = legacy_cdr_onset_statistics()
    assert (onset["a"].mean, onset["a"].standard_deviation) == (
        7.215358895673637,
        3.1149932332330947,
    )


def test_term_set_has_exact_five_columns_and_card_epsilons() -> None:
    spec = build_cdr_spec(CDRCoefficients(advection=4.0, diffusion=0.03, reaction=3.0))
    descriptor = legacy_cdr_term_set_data(spec)
    features = descriptor.features
    assert features.shape == (5, 5)
    assert torch.allclose(
        features[0],
        torch.tensor(
            [1.0, math.log10(1.0 + 1e-8), 0.0, 1.0, 1.0],
            dtype=torch.float32,
        ),
        atol=1e-7,
        rtol=0.0,
    )
    assert features[1, 2:].tolist() == [1.0, 0.0, 1.0]
    assert features[2, 0].item() == -1.0
    assert features[2, 2:].tolist() == [2.0, 0.0, 1.0]
    assert features[3, 0].item() == -1.0
    assert features[4, 0].item() == 1.0
    assert features[4, 4].item() == 2.0
    with pytest.raises(TypeError, match="torch.float32"):
        legacy_cdr_term_set_data(spec, dtype=torch.float64)


def test_graph_materializes_recovered_submitted_topology() -> None:
    spec = build_cdr_spec(CDRCoefficients(advection=4.0, diffusion=0.03, reaction=3.0))
    conventions = LegacyCDRGraphConventions.submitted()
    graph = legacy_cdr_operator_graph_data(spec, conventions)
    assert graph.artifact_equivalence_recovered is True
    assert conventions.repeated_factor_policy == "multiedge_dense_collapse"
    assert conventions.global_node_policy == "append_isolated_then_drop"
    assert graph.all_node_features.shape == (11, LEGACY_CDR_GRAPH_FEATURE_WIDTH)
    assert graph.node_features.shape == (10, LEGACY_CDR_GRAPH_FEATURE_WIDTH)
    assert graph.global_node_index == 10
    assert graph.all_node_features[-1, LEGACY_CDR_GRAPH_KIND_SLICE].tolist() == [
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    ]
    assert "global" not in graph.node_kinds
    assert int(graph.pooled_node_mask.sum()) == 6  # one field plus five terms
    assert graph.edge_index.shape == (2, 14)
    assert graph.edge_roles.shape == (14,)

    field_row = graph.node_features[0]
    assert field_row[LEGACY_CDR_GRAPH_FIELD_SLICE].tolist() == [1.0] + [0.0] * 7
    derivative_rows = graph.node_features[1:4, LEGACY_CDR_GRAPH_DERIVATIVE_SLICE]
    assert {tuple(row.tolist()) for row in derivative_rows} == {
        (0.0, 1.0, 0.0),
        (1.0, 0.0, 0.0),
        (2.0, 0.0, 0.0),
    }
    term_rows = graph.node_features[graph.pooled_node_mask][1:]
    assert all(row[LEGACY_CDR_GRAPH_TERM_SLICE].numel() == 3 for row in term_rows)

    adjacency = legacy_cdr_symmetric_row_normalized_adjacency(graph)
    assert adjacency.shape == (10, 10)
    assert torch.allclose(adjacency.sum(dim=1), torch.ones(10, dtype=torch.float32))
    support = adjacency > 0
    assert torch.equal(support, support.T)
    with pytest.raises(TypeError, match="torch.float32"):
        legacy_cdr_operator_graph_data(spec, conventions, dtype=torch.float64)


def test_encoder_ledgers_and_exact_builds_match_recovered_counts() -> None:
    expected = {
        "vector": (390, 606_828, 0, 1_001_837),
        "set": (338, 606_126, 0, 1_001_135),
        "graph": (219, 607_399, 220, 1_002_408),
    }
    assert legacy_cdr_vector_encoder_count() == 606_828
    assert legacy_cdr_set_encoder_count() == 606_126
    assert legacy_cdr_graph_encoder_count() == 607_399
    assert legacy_cdr_graph_encoder_count(include_unused_attention=False) == 607_179

    for arm, values in expected.items():
        hidden, encoder, unused, total = values
        ledger = legacy_cdr_encoder_ledger(arm)  # type: ignore[arg-type]
        assert ledger.hidden_width == hidden
        assert ledger.registered_parameters == encoder
        assert ledger.allocated_unused_parameters == unused
        assert ledger.arm_total_parameters == total
        assert ledger.artifact_equivalence_recovered is True
        module = build_submitted_exact_legacy_cdr_encoder(arm)  # type: ignore[arg-type]
        assert _count_parameters(module) == encoder

    spec = build_cdr_spec(CDRCoefficients(advection=4.0, diffusion=0.03, reaction=3.0))
    descriptors = {
        "vector": legacy_cdr_coefficient_vector(
            spec,
            legacy_cdr_high_reaction_statistics(),
        ),
        "set": legacy_cdr_term_set_data(spec),
        "graph": legacy_cdr_operator_graph_data(spec),
    }
    for arm, descriptor in descriptors.items():
        module = build_submitted_exact_legacy_cdr_encoder(arm)  # type: ignore[arg-type]
        codes = module(descriptor)  # type: ignore[arg-type]
        assert codes.shape == (1, 3, 256)
        assert torch.isfinite(codes).all()
        assert torch.all(codes >= 0.0)


def test_count_validation_does_not_mutate_or_certify_arbitrary_module() -> None:
    class CountOnlyCandidate(nn.Module):
        def __init__(self, count: int) -> None:
            super().__init__()
            self.payload = nn.Parameter(torch.zeros(count))

    candidate = CountOnlyCandidate(606_828)
    ledger = validate_legacy_cdr_encoder_parameter_inventory(candidate, "vector")
    assert ledger.registered_parameters == 606_828
    assert not hasattr(candidate, "artifact_equivalence_recovered")

    with pytest.raises(LegacyCDRParameterMismatchError, match="observed 2"):
        validate_legacy_cdr_encoder_parameter_inventory(nn.Linear(1, 1), "vector")
