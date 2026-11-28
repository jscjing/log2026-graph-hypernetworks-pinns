"""Information-content and matching tests for the Fisher ownership control."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from amortized_pinn.descriptors import TermSetData, owned_term_set_data
from amortized_pinn.fisher_experiments import build_fisher_model, load_fisher_config
from amortized_pinn.fisher_protocols import (
    FISHER_FACTOR_VOCABULARY,
    FisherInstance,
    FisherStructure,
    held_two_way_fisher_instances,
    make_fisher_descriptor,
)
from amortized_pinn.ir import Factor, PDESpec, ResidualEquation, Term


def _rows(value: TermSetData) -> list[list[float]]:
    return sorted(value.features.tolist())


def test_ownership_preserves_base_features_and_distinguishes_direction() -> None:
    """Equal global term multisets become distinct when their ownership differs."""

    coefficients = held_two_way_fisher_instances()[0].coefficients
    left = FisherInstance(
        FisherStructure.V_TO_U,
        replace(coefficients, coupling_v_to_u=0.2, coupling_u_to_v=None),
    ).specification()
    right = FisherInstance(
        FisherStructure.U_TO_V,
        replace(coefficients, coupling_v_to_u=None, coupling_u_to_v=0.2),
    ).specification()
    plain = [make_fisher_descriptor(spec, "term_set") for spec in (left, right)]
    owned = [make_fisher_descriptor(spec, "term_set_owned") for spec in (left, right)]
    assert _rows(plain[0]) == _rows(plain[1])
    assert _rows(owned[0]) != _rows(owned[1])
    for base, complete in zip(plain, owned, strict=True):
        assert complete.features.shape[1] == 16
        torch.testing.assert_close(complete.features[:, :6], base.features, rtol=0, atol=0)
        torch.testing.assert_close(
            complete.features[:, 6:8].sum(1), torch.ones(len(base.features)), rtol=0, atol=0
        )
        torch.testing.assert_close(
            complete.features[:, 8:].sum(1), base.features[:, 4], rtol=0, atol=0
        )


def test_factor_counts_preserve_products_and_constant_sources() -> None:
    """Derivative ownership, multiplicity, and zero-factor terms stay distinct."""

    terms = (
        Term(0.2, (Factor("u", (1, 0)), Factor("v", (0, 0)))),
        Term(0.2, (Factor("u", (0, 0)), Factor("v", (1, 0)))),
        Term(0.2, (Factor("u", (0, 0)), Factor("u", (0, 0)))),
        Term(0.2),
    )
    spec = PDESpec(
        "factor-test",
        ("x", "t"),
        ("u", "v"),
        (ResidualEquation("R_u", "u", terms), ResidualEquation("R_v", "v", (terms[3],))),
    )
    data = owned_term_set_data(spec, FISHER_FACTOR_VOCABULARY)
    assert not torch.equal(data.features[0], data.features[1])
    assert data.features[2, 8].item() == 2
    assert data.features[3, 8:].count_nonzero().item() == 0
    assert data.features[3, 5].item() == 1
    with pytest.raises(ValueError, match="outside factor_vocabulary"):
        owned_term_set_data(spec, (("u", (0, 0)),))
    with pytest.raises(ValueError, match="unique"):
        owned_term_set_data(spec, (FISHER_FACTOR_VOCABULARY[0],) * 2)


def test_owned_set_uses_same_backbone_seed_and_is_term_order_invariant() -> None:
    """Information augmentation keeps the backbone and standard set architecture."""

    config = load_fisher_config(Path(__file__).parents[1] / "configs/fisher_ownership.json")
    plain = build_fisher_model(config, "term_set", 101)
    owned = build_fisher_model(config, "term_set_owned", 101)
    assert plain.model_seed == owned.model_seed
    for key, value in plain.backbone.state_dict().items():
        torch.testing.assert_close(value, owned.backbone.state_dict()[key], rtol=0, atol=0)
    assert owned.parameter_report["relative_mismatch"] <= 0.01
    descriptor = make_fisher_descriptor(
        held_two_way_fisher_instances()[0].specification(), "term_set_owned"
    )
    encoder = owned.descriptor_model.encoder
    permutation = torch.randperm(
        len(descriptor.features), generator=torch.Generator().manual_seed(17)
    )
    permuted = TermSetData(descriptor.features[permutation], descriptor.n_fields)
    torch.testing.assert_close(encoder(descriptor), encoder(permuted), rtol=1e-5, atol=1e-7)
