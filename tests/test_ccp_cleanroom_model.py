"""Focused scientific-contract tests for the prospective CCP model stack."""

from __future__ import annotations

from dataclasses import replace
from math import log10

import pytest
import torch

from amortized_pinn.ccp_cleanroom_model import (
    CCP_EDGE_ROLE_TO_INDEX,
    CCP_GRAPH_TARGET_PARAMETERS,
    CCP_SOURCE_ZONES,
    CCP_VECTOR_ACTIVE_INDICES,
    CCP_VECTOR_SLOTS,
    CCPCleanroomBackbone,
    CCPGraphEncoder,
    CCPParameterReport,
    CCPVectorEncoder,
    build_ccp_model,
    ccp_coefficient_vector,
    ccp_coordinate_features,
    ccp_deployment_codes,
    ccp_graph_pair_initialization_identical,
    ccp_hard_ansatz,
    ccp_operator_graph_data,
    ccp_physics_loss,
    ccp_residuals,
    ccp_source_indicator,
    ccp_term_set_data,
    make_ccp_descriptor,
)
from amortized_pinn.ccp_cleanroom_protocols import CCPDescriptorCoefficients, ccp_reference_cells


def _coefficients(
    diffusion: float = 0.2,
    mobility: float = 0.7,
    poisson_coupling: float = 1.3,
    source_rate: float = 0.4,
) -> CCPDescriptorCoefficients:
    """Return a small nondimensional coefficient fixture."""

    return CCPDescriptorCoefficients(
        diffusion=diffusion,
        mobility=mobility,
        poisson_coupling=poisson_coupling,
        source_rate=source_rate,
    )


def test_clean_periodic_coordinate_map_and_hard_ansatz() -> None:
    coordinates = torch.tensor(
        [[0.0, 0.0], [1.0, 0.25], [0.35, 0.0], [0.35, 1.0]],
        dtype=torch.float32,
    )
    features = ccp_coordinate_features(coordinates)
    assert features.shape == (4, 3)
    assert torch.allclose(features[2], features[3], atol=2.0e-6, rtol=0.0)

    raw = torch.tensor(
        [[2.0, -3.0], [-1.0, 4.0], [0.2, -0.1], [0.2, -0.1]],
        dtype=torch.float32,
    )
    fields = ccp_hard_ansatz(raw, coordinates)
    assert fields[0, 0].item() == 0.0
    assert fields[1, 0].item() == 0.0
    assert fields[0, 1].item() == 0.0
    assert fields[1, 1].item() == pytest.approx(1.0)
    assert fields[2, 0].item() > 0.0
    assert torch.allclose(fields[2], fields[3], atol=2.0e-6, rtol=0.0)


def test_vector_and_term_set_retain_recovered_descriptor_contract() -> None:
    coefficients = _coefficients()
    vector = ccp_coefficient_vector(coefficients)
    assert vector.shape == (17,)
    assert len(CCP_VECTOR_SLOTS) == 17
    assert torch.count_nonzero(vector).item() == 4
    for slot, value in (
        ("a_D", coefficients.diffusion),
        ("a_mu", coefficients.mobility),
        ("beta", coefficients.poisson_coupling),
        ("S", coefficients.source_rate),
    ):
        assert vector[CCP_VECTOR_ACTIVE_INDICES[slot]].item() == pytest.approx(
            log10(value + 1.0e-8), abs=1.0e-7
        )

    term_set = ccp_term_set_data(coefficients)
    assert term_set.features.shape == (8, 5)
    assert torch.equal(
        torch.bincount(term_set.equation_index), torch.tensor([5, 3], dtype=torch.long)
    )
    assert torch.equal(term_set.features[:, 2:4].sum(dim=0), torch.tensor([8.0, 1.0]))


def test_graph_tokens_topology_and_symmetric_source_encoding() -> None:
    graph = ccp_operator_graph_data(_coefficients())
    assert graph.all_node_features.shape == (18, 22)
    assert graph.node_features.shape == (17, 22)
    assert graph.edge_index.shape == (2, 21)
    assert graph.global_node_index == 17
    assert tuple(graph.node_kinds).count("field") == 2
    assert tuple(graph.node_kinds).count("derivative") == 5
    assert tuple(graph.node_kinds).count("term") == 8
    assert tuple(graph.node_kinds).count("root") == 2
    assert graph.pooled_node_mask.sum().item() == 10

    term_indices = torch.tensor(
        [index for index, kind in enumerate(graph.node_kinds) if kind == "term"],
        dtype=torch.long,
    )
    term_features = graph.node_features[term_indices, 16:22]
    source_rows = term_features[term_features[:, 3] == 1.0]
    assert source_rows.shape == (1, 6)
    assert torch.equal(source_rows[0, 4:6], torch.tensor(CCP_SOURCE_ZONES[0], dtype=torch.float32))
    mirrored = (1.0 - source_rows[0, 5], 1.0 - source_rows[0, 4])
    assert float(mirrored[0]) == pytest.approx(CCP_SOURCE_ZONES[1][0])
    assert float(mirrored[1]) == pytest.approx(CCP_SOURCE_ZONES[1][1])
    assert (term_features[:, 2] == 0.0).sum().item() == 2
    assert source_rows[0, 2].item() == 0.0


def test_graph_topology_is_coefficient_invariant_and_graph_zero_ignores_edges() -> None:
    first = ccp_operator_graph_data(_coefficients())
    second = ccp_operator_graph_data(_coefficients(0.8, 1.2, 2.0, 0.9))
    assert first.node_kinds == second.node_kinds
    assert torch.equal(first.edge_index, second.edge_index)
    assert torch.equal(first.edge_roles, second.edge_roles)
    assert not torch.equal(first.node_features, second.node_features)

    encoder = CCPGraphEncoder(0)
    original_codes = encoder(first)
    no_edges = replace(
        first,
        edge_index=torch.empty((2, 0), dtype=torch.long),
        edge_roles=torch.empty((0,), dtype=torch.long),
        edge_signs=torch.empty((0,), dtype=torch.float32),
    )
    changed_codes = encoder(no_edges)
    assert torch.equal(original_codes, changed_codes)


def test_graph_pair_is_bitwise_matched_but_uses_fresh_objects() -> None:
    graph_zero = build_ccp_model("graph_m0", 7)
    graph_two = build_ccp_model("graph_m2", 7)
    assert graph_zero is not graph_two
    assert graph_zero.backbone is not graph_two.backbone
    assert graph_zero.encoder is not graph_two.encoder
    assert graph_zero.state_dict().keys() == graph_two.state_dict().keys()
    for name, zero_tensor in graph_zero.state_dict().items():
        assert torch.equal(zero_tensor, graph_two.state_dict()[name]), name
        assert zero_tensor.data_ptr() != graph_two.state_dict()[name].data_ptr()
    assert ccp_graph_pair_initialization_identical(7)


def test_all_amortized_parameter_counts_match_graph_within_one_percent() -> None:
    reports: dict[str, CCPParameterReport] = {
        arm: build_ccp_model(arm, 0).parameter_report
        for arm in ("vector", "set", "graph_m0", "graph_m2")
    }
    assert reports["graph_m0"].total_parameters == CCP_GRAPH_TARGET_PARAMETERS == 151_297
    assert reports["graph_m2"].total_parameters == CCP_GRAPH_TARGET_PARAMETERS
    assert reports["vector"].total_parameters == 151_217
    assert reports["set"].total_parameters == 151_123
    assert reports["vector"].relative_mismatch == pytest.approx(80 / 151_297)
    assert reports["set"].relative_mismatch == pytest.approx(174 / 151_297)
    assert all(report.relative_mismatch < 0.01 for report in reports.values())


def test_encoder_shapes_broadcast_and_fresh_deployment_codes() -> None:
    coefficients = _coefficients()
    for arm in ("vector", "set", "graph_m0", "graph_m2"):
        model = build_ccp_model(arm, 3)
        descriptor = make_ccp_descriptor(arm, coefficients)
        assert descriptor is not None
        codes = model.encode_descriptor(descriptor)
        assert codes.shape == (2, 3, 96)
        assert codes.dtype == torch.float32
        assert torch.isfinite(codes).all()
        deployment = ccp_deployment_codes(codes, model.backbone)
        assert deployment.is_leaf and deployment.requires_grad
        assert torch.equal(deployment, codes)
        assert deployment.data_ptr() != codes.data_ptr()
        if arm == "vector":
            assert torch.equal(codes[0], codes[1])


def test_exact_conservative_residual_matches_manufactured_formula() -> None:
    coefficients = _coefficients()
    coordinates = torch.tensor(
        [[0.1, 0.2], [0.3, 0.4], [0.5, 0.7], [0.7, 0.9]],
        dtype=torch.float32,
        requires_grad=True,
    )
    xi = coordinates[:, 0:1]
    tau = coordinates[:, 1:2]
    density = 1.0 + xi.square() + tau
    potential = xi.pow(3) + tau
    residuals = ccp_residuals(coordinates, torch.cat((density, potential), dim=1), coefficients)

    expected_drift = 6.0 * xi + 12.0 * xi.pow(3) + 6.0 * tau * xi
    expected_continuity = (
        1.0
        - 2.0 * coefficients.diffusion
        + coefficients.mobility * expected_drift
        - coefficients.source_rate * ccp_source_indicator(xi)
    )
    expected_poisson = 6.0 * xi - coefficients.poisson_coupling * (xi.square() + tau)
    expected = torch.cat((expected_continuity, expected_poisson), dim=1)
    assert torch.allclose(residuals, expected, atol=2.0e-6, rtol=2.0e-6)


def test_graph_drift_terms_encode_the_product_rule() -> None:
    """Check both drift factors, their positive mobility, and target density residual."""

    coefficients = _coefficients()
    graph = ccp_operator_graph_data(coefficients)
    features = graph.node_features
    drift_nodes = [
        index
        for index, kind in enumerate(graph.node_kinds)
        if kind == "term" and features[index, 18].item() == 2.0
    ]
    assert len(drift_nodes) == 2
    factor_sets = []
    for node in drift_nodes:
        assert features[node, 16].item() == 1.0
        assert features[node, 17].item() == pytest.approx(log10(coefficients.mobility), abs=1.0e-7)
        factor_mask = (graph.edge_roles == CCP_EDGE_ROLE_TO_INDEX["factor"]) & (
            graph.edge_index[1] == node
        )
        factors = graph.edge_index[0, factor_mask].tolist()
        # Each tuple identifies (field index, xi derivative order, tau derivative order).
        factor_sets.append(
            {
                (
                    int(features[index, 5:13].argmax().item()),
                    int(features[index, 13].item()),
                    int(features[index, 14].item()),
                )
                for index in factors
            }
        )
        add_mask = (graph.edge_roles == CCP_EDGE_ROLE_TO_INDEX["add"]) & (
            graph.edge_index[0] == node
        )
        targets = graph.edge_index[1, add_mask].tolist()
        assert len(targets) == 1
        assert graph.node_kinds[targets[0]] == "root"
        assert features[targets[0], 5].item() == 1.0
        assert graph.edge_signs[add_mask].item() == 1.0
    assert {(0, 1, 0), (1, 1, 0)} in factor_sets
    assert {(0, 0, 0), (1, 2, 0)} in factor_sets


@pytest.mark.parametrize("cell_index", [5, 6])
def test_conservative_and_expanded_residuals_match_on_pinn_fields(cell_index: int) -> None:
    """Compare both float32 residual forms on the width-96 PINN at the held CCP cells.

    Coordinates are nondimensional [point, (xi, tau)]; predictions and residuals
    use [point, (N, Phi)] order. Fixed points cover both source zones, their
    endpoints, the source-free gap, and spatial boundaries. Seed 17 fixes the
    untrained network; no solver optimization or result files are produced.
    """

    coefficients = ccp_reference_cells()[cell_index].coefficients
    model = build_ccp_model("graph_m2", 17)
    codes = model.encode_descriptor(ccp_operator_graph_data(coefficients))
    coordinates = torch.tensor(
        [
            [0.0, 0.0],
            [0.2, 0.1],
            [0.3, 0.2],
            [0.4, 0.3],
            [0.5, 0.4],
            [0.6, 0.5],
            [0.7, 0.6],
            [0.8, 0.7],
            [1.0, 1.0],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    predictions = model.backbone(coordinates, codes)
    density, potential = predictions[:, 0:1], predictions[:, 1:2]

    def gradient(values: torch.Tensor) -> torch.Tensor:
        return torch.autograd.grad(
            values, coordinates, grad_outputs=torch.ones_like(values), create_graph=True
        )[0]

    density_gradient = gradient(density)
    density_xi = density_gradient[:, 0:1]
    density_tau = density_gradient[:, 1:2]
    density_xixi = gradient(density_xi)[:, 0:1]
    potential_xi = gradient(potential)[:, 0:1]
    potential_xixi = gradient(potential_xi)[:, 0:1]
    # An explicit indicator provides an independent check of the residual's source path.
    source_indicator = coordinates.new_tensor([0, 1, 1, 1, 0, 1, 1, 1, 0])[:, None]
    expanded_continuity = (
        density_tau
        - coefficients.diffusion * density_xixi
        + coefficients.mobility * (density_xi * potential_xi + density * potential_xixi)
        - coefficients.source_rate * source_indicator
    )
    expanded_poisson = potential_xixi - coefficients.poisson_coupling * density
    expanded_poisson = expanded_poisson + coefficients.poisson_coupling
    expected = torch.cat((expanded_continuity, expanded_poisson), dim=1)
    actual = ccp_residuals(coordinates, predictions, coefficients)
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    torch.testing.assert_close(actual, expected, atol=2.0e-6, rtol=2.0e-6)


def test_source_indicator_uses_both_inclusive_zones() -> None:
    xi = torch.tensor([0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0], dtype=torch.float32)
    assert torch.equal(
        ccp_source_indicator(xi),
        torch.tensor([0, 1, 1, 1, 0, 1, 1, 1, 0], dtype=torch.float32),
    )


def test_physics_loss_weights_meta_penalty_and_gradients() -> None:
    coefficients = _coefficients()
    model = build_ccp_model("vector", 11)
    descriptor = ccp_coefficient_vector(coefficients)
    codes = model.encode_descriptor(descriptor)
    coordinates = torch.rand((8, 2), dtype=torch.float32)
    meta = ccp_physics_loss(model.backbone, codes, coefficients, coordinates, phase="meta")
    assert torch.allclose(meta.residual, 0.003 * meta.continuity + 0.997 * meta.poisson)
    assert torch.allclose(meta.total, meta.residual + 1.0e-4 * meta.orthogonality)
    meta.total.backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)

    deploy_codes = ccp_deployment_codes(model.encode_descriptor(descriptor), model.backbone)
    deploy = ccp_physics_loss(
        model.backbone, deploy_codes, coefficients, coordinates, phase="deploy"
    )
    assert deploy.orthogonality.item() == 0.0
    assert torch.equal(deploy.total, deploy.residual)


def test_strict_float32_finite_and_device_contracts() -> None:
    with pytest.raises(TypeError, match="float32"):
        ccp_coordinate_features(torch.ones((2, 2), dtype=torch.float64))
    with pytest.raises(FloatingPointError, match="NaN or Inf"):
        ccp_coordinate_features(torch.tensor([[0.2, float("nan")]], dtype=torch.float32))
    with pytest.raises(ValueError, match="positive"):
        ccp_coefficient_vector(_coefficients(source_rate=0.0))

    vector_encoder = CCPVectorEncoder().double()
    with pytest.raises(TypeError, match="parameters must remain torch.float32"):
        vector_encoder(torch.zeros(17, dtype=torch.float32))

    backbone = CCPCleanroomBackbone()
    with torch.no_grad():
        next(backbone.parameters()).view(-1)[0] = float("inf")
    with pytest.raises(FloatingPointError, match="NaN or Inf"):
        backbone.execution_device()


def test_malformed_non_tensor_inputs_raise_intentional_type_errors() -> None:
    backbone = CCPCleanroomBackbone()
    coordinates = torch.rand((2, 2), dtype=torch.float32)
    with pytest.raises(TypeError, match="raw_predictions"):
        ccp_hard_ansatz([], coordinates)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="codes"):
        backbone.raw_fields(coordinates, [])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="initial_codes"):
        ccp_deployment_codes([], backbone)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="predictions"):
        ccp_residuals(
            coordinates.clone().requires_grad_(True),
            [],  # type: ignore[arg-type]
            _coefficients(),
        )
