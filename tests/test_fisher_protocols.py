"""Scientific-contract tests for the explicit clean-room Fisher--KPP protocol."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from amortized_pinn.descriptors import OperatorGraphData, TermSetData
from amortized_pinn.families import FisherKPPCoefficients
from amortized_pinn.fisher_protocols import (
    CLEAN_ROOM_FISHER_PROTOCOL_ID,
    FISHER_ACTIVE_VALUE_STATISTICS,
    FISHER_ADVECTION_BOUNDS,
    FISHER_COEFFICIENT_LAYOUT_NO_MASK,
    FISHER_COEFFICIENT_LAYOUT_WITH_MASK,
    FISHER_EPSILON_BOUNDS,
    FISHER_GRAPH_SCHEMA,
    FISHER_HELD_TWO_WAY_TUPLES,
    FISHER_KAPPA_BOUNDS,
    FISHER_META_STRUCTURES,
    FISHER_PERIODIC_AXES,
    FISHER_REACTION_BOUNDS,
    FISHER_T_BOUNDS,
    FISHER_X_BOUNDS,
    FisherInstance,
    FisherStructure,
    fisher_initial_condition_numpy,
    fisher_initial_condition_torch,
    held_two_way_fisher_instances,
    make_fisher_descriptor,
    make_fisher_hard_initial_transform,
    make_grouped_fisher_tasks,
    sample_grouped_fisher_draw,
)


def _matched_one_way_pair(coupling: float = 0.2) -> tuple[FisherInstance, FisherInstance]:
    """Return direction-swapped instances with one identical global term multiset."""

    common = {
        "epsilon_u": 0.01,
        "advection_u": 0.5,
        "reaction_u": 1.2,
        "epsilon_v": 0.01,
        "advection_v": 0.5,
        "reaction_v": 1.2,
    }
    return (
        FisherInstance(
            FisherStructure.V_TO_U,
            FisherKPPCoefficients(
                **common,
                coupling_v_to_u=coupling,
                coupling_u_to_v=None,
            ),
        ),
        FisherInstance(
            FisherStructure.U_TO_V,
            FisherKPPCoefficients(
                **common,
                coupling_v_to_u=None,
                coupling_u_to_v=coupling,
            ),
        ),
    )


def _sorted_term_rows(descriptor: TermSetData) -> list[tuple[float, ...]]:
    values = descriptor.features.detach().cpu().to(torch.float64).numpy()
    return sorted(tuple(float(value) for value in row) for row in values)


def test_locked_ranges_and_analytic_transformed_statistics() -> None:
    assert FISHER_X_BOUNDS == (0.0, 1.0)
    assert FISHER_T_BOUNDS == (0.0, 1.0)
    assert FISHER_PERIODIC_AXES == (0,)
    assert FISHER_EPSILON_BOUNDS == (0.005, 0.02)
    assert FISHER_ADVECTION_BOUNDS == (0.2, 0.8)
    assert FISHER_REACTION_BOUNDS == (0.8, 1.6)
    assert FISHER_KAPPA_BOUNDS == (0.1, 0.4)
    assert FISHER_COEFFICIENT_LAYOUT_NO_MASK.output_dimension == 8
    assert FISHER_COEFFICIENT_LAYOUT_WITH_MASK.output_dimension == 16
    assert tuple(slot.name for slot in FISHER_COEFFICIENT_LAYOUT_NO_MASK.slots) == (
        "epsilon_u",
        "a_u",
        "rho_u",
        "kappa_uv",
        "epsilon_v",
        "a_v",
        "rho_v",
        "kappa_vu",
    )
    assert FISHER_GRAPH_SCHEMA.node_feature_dimension == 12
    assert set(FISHER_ACTIVE_VALUE_STATISTICS) == {
        "epsilon_u",
        "a_u",
        "rho_u",
        "kappa_uv",
        "epsilon_v",
        "a_v",
        "rho_v",
        "kappa_vu",
    }

    log_low, log_high = (math.log10(value) for value in FISHER_EPSILON_BOUNDS)
    epsilon = FISHER_ACTIVE_VALUE_STATISTICS["epsilon_u"]
    assert epsilon.mean == pytest.approx((log_low + log_high) / 2.0)
    assert epsilon.standard_deviation == pytest.approx((log_high - log_low) / math.sqrt(12.0))
    kappa = FISHER_ACTIVE_VALUE_STATISTICS["kappa_uv"]
    assert kappa.mean == pytest.approx(0.25)
    assert kappa.standard_deviation == pytest.approx(0.3 / math.sqrt(12.0))


def test_four_held_two_way_tuples_keep_public_slot_order_exactly() -> None:
    expected = (
        (0.008, 0.25, 0.90, 0.15, 0.018, 0.65, 1.50, 0.35),
        (0.015, 0.55, 1.40, 0.32, 0.006, 0.30, 1.00, 0.18),
        (0.010, 0.75, 1.20, 0.25, 0.012, 0.45, 1.30, 0.40),
        (0.017, 0.40, 1.55, 0.38, 0.009, 0.70, 0.85, 0.22),
    )
    assert FISHER_HELD_TWO_WAY_TUPLES == expected
    instances = held_two_way_fisher_instances()
    assert len(instances) == 4
    assert len({instance.task_id for instance in instances}) == 4
    for instance, values in zip(instances, expected, strict=True):
        coefficients = instance.coefficients
        reconstructed = (
            coefficients.epsilon_u,
            coefficients.advection_u,
            coefficients.reaction_u,
            coefficients.coupling_v_to_u,
            coefficients.epsilon_v,
            coefficients.advection_v,
            coefficients.reaction_v,
            coefficients.coupling_u_to_v,
        )
        assert instance.structure is FisherStructure.TWO_WAY
        assert reconstructed == values
        assert instance.specification().metadata["protocol"] == CLEAN_ROOM_FISHER_PROTOCOL_ID


def test_initial_conditions_are_bounded_periodic_and_torch_numpy_aligned() -> None:
    x = np.linspace(0.0, 1.0, 4097, dtype=np.float64)
    numpy_values = fisher_initial_condition_numpy(x)
    torch_values = fisher_initial_condition_torch(torch.from_numpy(x))
    assert numpy_values.shape == (4097, 2)
    assert numpy_values.dtype == np.float64
    assert torch_values.shape == (4097, 2)
    assert torch_values.dtype == torch.float64
    assert np.allclose(torch_values.numpy(), numpy_values, rtol=0.0, atol=2e-15)
    assert np.allclose(numpy_values[0], numpy_values[-1], rtol=0.0, atol=2e-15)
    assert float(numpy_values.min()) > 0.0
    assert float(numpy_values.max()) < 1.0

    coordinates = torch.tensor(
        [[0.0, 0.0], [0.3, 0.0], [1.0, 0.0]],
        dtype=torch.float64,
    )
    raw = torch.randn((3, 2), dtype=torch.float64)
    transformed = make_fisher_hard_initial_transform()(raw, coordinates)
    assert torch.allclose(
        transformed,
        fisher_initial_condition_torch(coordinates[:, 0]),
        rtol=0.0,
        atol=1e-15,
    )


def test_direction_swapped_one_way_tasks_collide_as_global_term_sets() -> None:
    v_to_u, u_to_v = _matched_one_way_pair()
    left = make_fisher_descriptor(v_to_u.specification(), "term_set", dtype=torch.float64)
    right = make_fisher_descriptor(u_to_v.specification(), "term_set", dtype=torch.float64)
    assert isinstance(left, TermSetData)
    assert isinstance(right, TermSetData)
    assert _sorted_term_rows(left) == _sorted_term_rows(right)
    assert not torch.equal(left.features, right.features), "Only term order should differ"


def test_graph_and_vector_descriptors_distinguish_one_way_direction() -> None:
    v_to_u, u_to_v = _matched_one_way_pair(coupling=0.2)
    graph_left = make_fisher_descriptor(v_to_u.specification(), "graph", dtype=torch.float64)
    graph_right = make_fisher_descriptor(u_to_v.specification(), "graph", dtype=torch.float64)
    assert isinstance(graph_left, OperatorGraphData)
    assert isinstance(graph_right, OperatorGraphData)
    same_nodes = torch.equal(graph_left.node_features, graph_right.node_features)
    same_edges = torch.equal(graph_left.edge_index, graph_right.edge_index)
    assert not (same_nodes and same_edges)

    vector_left = make_fisher_descriptor(
        v_to_u.specification(),
        "vector_nomask",
        dtype=torch.float64,
    )
    vector_right = make_fisher_descriptor(
        u_to_v.specification(),
        "vector_nomask",
        dtype=torch.float64,
    )
    assert isinstance(vector_left, torch.Tensor)
    assert isinstance(vector_right, torch.Tensor)
    assert vector_left.shape == vector_right.shape == (8,)
    assert not torch.equal(vector_left, vector_right)
    assert vector_left[3] != 0.0 and vector_left[7] == 0.0
    assert vector_right[3] == 0.0 and vector_right[7] != 0.0

    masked_left = make_fisher_descriptor(
        v_to_u.specification(),
        "vector_mask",
        dtype=torch.float64,
    )
    masked_right = make_fisher_descriptor(
        u_to_v.specification(),
        "vector_mask",
        dtype=torch.float64,
    )
    assert torch.equal(
        masked_left[8:],
        torch.tensor([1, 1, 1, 1, 1, 1, 1, 0], dtype=torch.float64),
    )
    assert torch.equal(
        masked_right[8:],
        torch.tensor([1, 1, 1, 0, 1, 1, 1, 1], dtype=torch.float64),
    )


def test_grouped_draw_shares_local_coefficients_and_exact_collocation_tape() -> None:
    first = sample_grouped_fisher_draw(
        n_interior=32,
        generator=torch.Generator().manual_seed(314),
        dtype=torch.float64,
        device="cpu",
    )
    repeated = sample_grouped_fisher_draw(
        n_interior=32,
        generator=torch.Generator().manual_seed(314),
        dtype=torch.float64,
        device="cpu",
    )
    different = sample_grouped_fisher_draw(
        n_interior=32,
        generator=torch.Generator().manual_seed(315),
        dtype=torch.float64,
        device="cpu",
    )
    assert tuple(instance.structure for instance in first.instances) == FISHER_META_STRUCTURES
    assert first.task_tape_sha256 == repeated.task_tape_sha256
    assert first.collocation_tape_sha256 == repeated.collocation_tape_sha256
    assert first.task_tape_sha256 != different.task_tape_sha256
    assert first.collocation_tape_sha256 != different.collocation_tape_sha256
    assert torch.equal(first.collocation.interior, repeated.collocation.interior)
    assert first.collocation.interior.shape == (32, 2)
    assert first.collocation.interior.dtype == torch.float64
    assert first.collocation.initial is None
    assert first.collocation.periodic_left is None
    assert first.collocation.periodic_right is None

    locals_by_structure = [
        (
            value.coefficients.epsilon_u,
            value.coefficients.advection_u,
            value.coefficients.reaction_u,
            value.coefficients.epsilon_v,
            value.coefficients.advection_v,
            value.coefficients.reaction_v,
        )
        for value in first.instances
    ]
    assert locals_by_structure[0] == locals_by_structure[1] == locals_by_structure[2]
    epsilon_u, advection_u, reaction_u, epsilon_v, advection_v, reaction_v = locals_by_structure[0]
    assert FISHER_EPSILON_BOUNDS[0] <= epsilon_u <= FISHER_EPSILON_BOUNDS[1]
    assert FISHER_EPSILON_BOUNDS[0] <= epsilon_v <= FISHER_EPSILON_BOUNDS[1]
    assert FISHER_ADVECTION_BOUNDS[0] <= advection_u <= FISHER_ADVECTION_BOUNDS[1]
    assert FISHER_ADVECTION_BOUNDS[0] <= advection_v <= FISHER_ADVECTION_BOUNDS[1]
    assert FISHER_REACTION_BOUNDS[0] <= reaction_u <= FISHER_REACTION_BOUNDS[1]
    assert FISHER_REACTION_BOUNDS[0] <= reaction_v <= FISHER_REACTION_BOUNDS[1]
    assert first.instances[0].coefficients.coupling_v_to_u is None
    assert first.instances[0].coefficients.coupling_u_to_v is None
    assert (
        FISHER_KAPPA_BOUNDS[0]
        <= first.instances[1].coefficients.coupling_v_to_u
        <= (FISHER_KAPPA_BOUNDS[1])
    )
    assert (
        FISHER_KAPPA_BOUNDS[0]
        <= first.instances[2].coefficients.coupling_u_to_v
        <= (FISHER_KAPPA_BOUNDS[1])
    )

    tasks = make_grouped_fisher_tasks(
        first,
        "graph",
        dtype=torch.float64,
        device="cpu",
    )
    assert tuple(tasks) == tuple(structure.value for structure in FISHER_META_STRUCTURES)
    sampled_batches = [
        task.sample_batch(torch.Generator().manual_seed(index))
        for index, task in enumerate(tasks.values())
    ]
    assert all(batch is first.collocation for batch in sampled_batches)
    assert all(task.prediction_transform is not None for task in tasks.values())
