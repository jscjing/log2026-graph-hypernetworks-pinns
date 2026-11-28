"""Tests for validated equations and paper-dependent family lowering."""

from __future__ import annotations

import pytest
import torch

from amortized_pinn.families import (
    CCPDescriptorCoefficients,
    CDRCoefficients,
    FisherKPPCoefficients,
    build_ccp_descriptor_spec,
    build_cdr_spec,
    build_fisher_kpp_spec,
    cdr_initial_condition,
)
from amortized_pinn.physics import evaluate_residuals


def test_cdr_reaction_is_expanded_into_two_monomials() -> None:
    spec = build_cdr_spec(CDRCoefficients(reaction=3.0))
    terms = spec.equations[0].terms
    assert [term.label for term in terms] == ["u_t", "-r*u", "+r*u^2"]
    assert [term.coefficient for term in terms] == [1.0, -3.0, 3.0]
    assert [term.arity for term in terms] == [1, 1, 2]


def test_fisher_two_way_adds_one_cross_field_term_per_equation() -> None:
    coefficients = FisherKPPCoefficients(
        epsilon_u=0.01,
        advection_u=2.0,
        reaction_u=3.0,
        epsilon_v=0.02,
        advection_v=1.0,
        reaction_v=4.0,
        coupling_v_to_u=0.4,
        coupling_u_to_v=0.7,
    )
    spec = build_fisher_kpp_spec(coefficients)
    assert spec.name == "FisherKPP[two_way]"
    assert spec.active_motifs == {"v_to_u", "u_to_v"}
    assert spec.equations[0].terms[-1].factors[0].field == "v"
    assert spec.equations[1].terms[-1].factors[0].field == "u"


def test_fisher_coefficients_have_no_unpublished_defaults() -> None:
    with pytest.raises(TypeError):
        FisherKPPCoefficients()  # type: ignore[call-arg]


def test_cdr_initial_condition_shape_range_and_dtype() -> None:
    x = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
    values = cdr_initial_condition(x)
    assert values.shape == (101, 1)
    assert values.dtype == torch.float64
    assert float(values.min()) > 0.0
    assert float(values.max()) < 1.0


def test_exact_ccp_residual_refuses_spatial_source_approximation() -> None:
    spec = build_ccp_descriptor_spec(CCPDescriptorCoefficients(1.0, 2.0, 3.0, 4.0))
    coordinates = torch.rand(5, 2, dtype=torch.float64, requires_grad=True)
    predictions = torch.cat(
        (
            (1.0 + coordinates[:, :1]).exp(),
            coordinates[:, :1].square() + coordinates[:, 1:2],
        ),
        dim=1,
    )
    with pytest.raises(NotImplementedError, match="spatially supported source"):
        evaluate_residuals(spec, coordinates, predictions)
