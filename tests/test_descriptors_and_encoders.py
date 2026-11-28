"""Shape, normalization, and invariance tests for all three descriptors."""

from __future__ import annotations

import torch

from amortized_pinn.descriptors import (
    CDR_COEFFICIENT_LAYOUT,
    CoefficientLayout,
    CoefficientSlot,
    GraphFeatureSchema,
    ScalarStatistics,
    TermSetData,
    coefficient_vector,
    operator_graph_data,
    symmetric_row_normalized_adjacency,
    term_set_data,
)
from amortized_pinn.encoders import (
    CoefficientVectorEncoder,
    OperatorGraphEncoder,
    TermSetEncoder,
)
from amortized_pinn.families import CDRCoefficients, build_cdr_spec


def test_zero_filled_vector_and_optional_presence_mask() -> None:
    spec = build_cdr_spec(CDRCoefficients(advection=4.0, reaction=3.0))
    statistics = {
        "a": ScalarStatistics(mean=3.0, standard_deviation=2.0),
        "r": ScalarStatistics(mean=1.0, standard_deviation=1.0),
    }
    vector = coefficient_vector(spec, CDR_COEFFICIENT_LAYOUT, statistics)
    assert torch.allclose(vector, torch.tensor([0.5, 0.0, 2.0]))

    masked_layout = CoefficientLayout(CDR_COEFFICIENT_LAYOUT.slots, include_presence_mask=True)
    masked = coefficient_vector(spec, masked_layout, statistics)
    assert torch.equal(masked[-3:], torch.tensor([1.0, 0.0, 1.0]))


def test_vector_requires_statistics_for_every_active_slot() -> None:
    spec = build_cdr_spec(CDRCoefficients(diffusion=0.01))
    try:
        coefficient_vector(spec, CDR_COEFFICIENT_LAYOUT, {})
    except KeyError as error:
        assert "do not invent" in str(error)
    else:
        raise AssertionError("Expected missing-statistics failure")


def test_graph_adjacency_is_symmetric_before_row_normalization_and_rows_sum_one() -> None:
    spec = build_cdr_spec(CDRCoefficients(advection=2.0, reaction=1.0))
    schema = GraphFeatureSchema(max_fields=2, n_coordinates=2)
    graph = operator_graph_data(spec, schema, dtype=torch.float64)
    adjacency = symmetric_row_normalized_adjacency(graph)
    assert adjacency.shape[0] == graph.node_features.shape[0]
    assert torch.allclose(adjacency.sum(dim=1), torch.ones(adjacency.shape[0], dtype=torch.float64))
    support = adjacency > 0
    assert torch.equal(support, support.T)


def test_encoder_output_contracts_and_term_permutation_invariance() -> None:
    torch.manual_seed(4)
    spec = build_cdr_spec(CDRCoefficients(advection=2.0, diffusion=0.03, reaction=3.0))
    n_layers, code_width, hidden = 2, 7, 12

    vector_encoder = CoefficientVectorEncoder(3, hidden, 2, n_layers, code_width)
    vector_codes = vector_encoder(torch.tensor([0.1, -0.5, 0.2]), n_fields=1)
    assert vector_codes.shape == (1, n_layers, code_width)

    term_data = term_set_data(spec)
    term_encoder = TermSetEncoder(term_data.features.shape[1], hidden, 2, n_layers, code_width)
    term_codes = term_encoder(term_data)
    permutation = torch.randperm(term_data.features.shape[0])
    permuted = TermSetData(term_data.features[permutation], term_data.n_fields)
    assert torch.allclose(term_codes, term_encoder(permuted), atol=1e-6, rtol=1e-6)

    schema = GraphFeatureSchema(max_fields=2, n_coordinates=2)
    graph = operator_graph_data(spec, schema)
    graph_encoder = OperatorGraphEncoder(
        schema.node_feature_dimension, hidden, n_layers, code_width, message_passing_steps=2
    )
    graph_codes = graph_encoder(graph)
    assert graph_codes.shape == (1, n_layers, code_width)


def test_coefficient_slot_rejects_log_of_nonpositive_value() -> None:
    slot = CoefficientSlot("D", "log10")
    for value in (0.0, -1.0):
        try:
            slot.apply(value)
        except ValueError:
            pass
        else:
            raise AssertionError("Expected positive-domain validation")
