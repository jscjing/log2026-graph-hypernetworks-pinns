"""Tests for deterministic descriptor-arm construction and parameter matching."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from amortized_pinn.descriptors import (
    CDR_COEFFICIENT_LAYOUT,
    GraphFeatureSchema,
    ScalarStatistics,
    coefficient_vector,
    operator_graph_data,
    term_set_data,
)
from amortized_pinn.families import CDRCoefficients, build_cdr_spec
from amortized_pinn.model_factory import (
    ArmConfig,
    ArmName,
    ParameterMatchError,
    build_model_arm,
    count_parameters,
)


def _explicit_config(
    arm: ArmName,
    descriptor_feature_width: int,
    *,
    seed: int = 17,
    encoder_hidden_width: int = 9,
) -> ArmConfig:
    return ArmConfig(
        arm=arm,
        seed=seed,
        descriptor_feature_width=descriptor_feature_width,
        max_fields=1,
        n_coordinates=2,
        backbone_width=7,
        hidden_layers=2,
        encoder_hidden_width=encoder_hidden_width,
        periodic_axes=(0,),
        coordinate_frequencies=(1.0, 2.0),
    )


def test_same_seed_reproduces_state_in_distinct_objects() -> None:
    """Construction seed controls both modules without object reuse."""

    config = _explicit_config("vector", 3)
    first = build_model_arm(config)
    second = build_model_arm(config)

    assert first is not second
    assert first.backbone is not second.backbone
    assert first.encoder is not second.encoder
    for first_parameter, second_parameter in zip(
        first.parameters(), second.parameters(), strict=True
    ):
        assert first_parameter is not second_parameter
        assert first_parameter.data_ptr() != second_parameter.data_ptr()
    assert first.state_dict().keys() == second.state_dict().keys()
    for name, first_value in first.state_dict().items():
        assert torch.equal(first_value, second.state_dict()[name])

    different_seed = build_model_arm(replace(config, seed=config.seed + 1))
    assert any(
        not torch.equal(value, different_seed.state_dict()[name])
        for name, value in first.state_dict().items()
        if value.is_floating_point()
    )


def test_all_three_arms_share_the_code_shape_contract() -> None:
    """Vector, term-set, and graph inputs all emit [field, layer, width]."""

    spec = build_cdr_spec(CDRCoefficients(advection=4.0, diffusion=0.03, reaction=3.0))
    statistics = {
        "a": ScalarStatistics(mean=4.0, standard_deviation=2.0),
        "D": ScalarStatistics(mean=-2.0, standard_deviation=0.5),
        "r": ScalarStatistics(mean=3.0, standard_deviation=2.0),
    }
    vector = coefficient_vector(spec, CDR_COEFFICIENT_LAYOUT, statistics)
    terms = term_set_data(spec)
    schema = GraphFeatureSchema(max_fields=1, n_coordinates=2)
    graph = operator_graph_data(spec, schema)

    cases = (
        ("vector", vector.shape[0], vector),
        ("set", terms.features.shape[1], terms),
        ("graph", schema.node_feature_dimension, graph),
    )
    for arm_name, feature_width, descriptor in cases:
        arm = build_model_arm(_explicit_config(arm_name, feature_width))
        codes = arm(descriptor, n_fields=1)
        assert codes.shape == (1, 2, 7)
        assert torch.isfinite(codes).all()

    vector_arm = build_model_arm(_explicit_config("vector", vector.shape[0]))
    with pytest.raises(TypeError, match="vector arm requires"):
        vector_arm(terms, n_fields=1)


def test_parameter_report_matches_modules_and_target_search() -> None:
    """Reported counts are exact and search exposes its target error."""

    explicit = build_model_arm(_explicit_config("graph", 11, encoder_hidden_width=10))
    report = explicit.parameter_report
    assert report.backbone_parameters == count_parameters(explicit.backbone)
    assert report.encoder_parameters == count_parameters(explicit.encoder)
    assert report.total_parameters == count_parameters(explicit)
    assert report.trainable_parameters == report.total_parameters
    assert report.target_total_parameters is None
    assert report.absolute_error is None
    assert report.relative_error is None

    target = report.total_parameters + 1
    search_config = replace(
        explicit.config,
        encoder_hidden_width=None,
        target_total_parameters=target,
        max_parameter_error=1,
        encoder_width_bounds=(2, 32),
    )
    matched = build_model_arm(search_config)
    matched_report = matched.parameter_report
    assert matched_report.encoder_hidden_width == 10
    assert matched_report.total_parameters == report.total_parameters
    assert matched_report.signed_error == -1
    assert matched_report.absolute_error == 1
    assert matched_report.relative_error == pytest.approx(1 / target)


def test_parameter_search_fails_when_best_width_misses_tolerance() -> None:
    """A target mismatch cannot be silently accepted under a strict tolerance."""

    explicit = build_model_arm(_explicit_config("set", 6, encoder_hidden_width=8))
    impossible = replace(
        explicit.config,
        encoder_hidden_width=None,
        target_total_parameters=explicit.parameter_report.total_parameters + 1,
        max_parameter_error=0,
        encoder_width_bounds=(8, 8),
    )
    with pytest.raises(ParameterMatchError, match="absolute_error=1, tolerance=0"):
        build_model_arm(impossible)


def test_config_and_runtime_inputs_are_strictly_validated() -> None:
    """Ambiguous sizing, invalid seeds, and field-count mismatches fail early."""

    with pytest.raises(ValueError, match="arm must be one of"):
        _explicit_config("unsupported", 3)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="seed must be an integer"):
        _explicit_config("vector", 3, seed=True)  # type: ignore[arg-type]

    base = _explicit_config("vector", 3)
    with pytest.raises(ValueError, match="exactly one"):
        replace(base, target_total_parameters=10_000)
    with pytest.raises(ValueError, match="exactly one"):
        replace(base, encoder_hidden_width=None)

    arm = build_model_arm(base)
    with pytest.raises(ValueError, match="exceeds configured max_fields"):
        arm(torch.zeros(3), n_fields=2)
    with pytest.raises(TypeError, match="floating dtype"):
        arm(torch.zeros(3, dtype=torch.int64), n_fields=1)
