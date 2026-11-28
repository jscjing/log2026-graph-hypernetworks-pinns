"""Focused tests for the frozen prospective CCP protocol and RNG tapes."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from amortized_pinn.ccp_cleanroom_protocols import (
    CCP_ALL_CELL_INDICES,
    CCP_ARMS,
    CCP_PHYSICAL_CONSTANTS,
    CCP_PRIMARY_CELL_INDICES,
    CCP_PROSPECTIVE_SPEC,
    CCP_SOURCE_ZONES,
    CCP_TRAINING_SEEDS,
    ccp_collocation_tape_sha256,
    ccp_curriculum_radius,
    ccp_nondimensional_coefficients,
    ccp_primary_instances,
    ccp_random_tape_seeds,
    ccp_reference_cells,
    ccp_residual_contract,
    ccp_source_indicator_numpy,
    ccp_source_torch,
    ccp_task_tape_sha256,
    make_ccp_cpu_generator,
    sample_ccp_collocation,
    sample_ccp_instance,
)


def test_frozen_runtime_spec_and_reference_grid_order() -> None:
    """The public singleton binds the reviewer cohort without implicit defaults."""

    spec = CCP_PROSPECTIVE_SPEC
    assert spec.arms == CCP_ARMS == ("scratch", "vector", "set", "graph_m0", "graph_m2")
    assert spec.training_seeds == CCP_TRAINING_SEEDS == (0, 1, 2, 3, 4)
    assert spec.primary_cell_indices == CCP_PRIMARY_CELL_INDICES == (5, 6)
    assert spec.zero_shot_cell_indices == CCP_ALL_CELL_INDICES == tuple(range(12))
    assert (spec.meta_steps, spec.deployment_steps, spec.n_interior) == (3_000, 3_000, 1_024)
    assert (spec.backbone_width, spec.coded_layers) == (96, 3)
    assert (spec.device, spec.dtype) == ("cpu", "float32")
    assert len(spec.canonical_sha256) == 64

    cells = ccp_reference_cells()
    assert len(cells) == 12
    assert [(cell.voltage_v, cell.source_rate_m3_s) for cell in cells[:4]] == [
        (130.0, 1.0e20),
        (130.0, 2.0e20),
        (130.0, 3.5e20),
        (130.0, 5.0e20),
    ]
    primary = ccp_primary_instances()
    assert [cell.cell_index for cell in primary] == [5, 6]
    assert [(cell.voltage_v, cell.source_rate_m3_s) for cell in primary] == [
        (200.0, 2.0e20),
        (200.0, 3.5e20),
    ]


def test_recovered_nondimensional_map_and_source_rate_invariant() -> None:
    """The exact map preserves beta proportional to R0/V0 and constant S."""

    constants = CCP_PHYSICAL_CONSTANTS
    low = ccp_nondimensional_coefficients(130.0, 1.0e20)
    high_rate = ccp_nondimensional_coefficients(130.0, 5.0e20)
    high_voltage = ccp_nondimensional_coefficients(270.0, 1.0e20)

    expected_density = 1.0e20 * 0.005 / constants.bohm_speed_m_s
    expected_beta = (
        constants.elementary_charge_c
        / constants.vacuum_permittivity_f_m
        * expected_density
        * constants.domain_length_m**2
        / 130.0
    )
    assert low.poisson_coupling == pytest.approx(expected_beta, rel=2.0e-15)
    assert high_rate.poisson_coupling / low.poisson_coupling == pytest.approx(5.0)
    assert high_voltage.poisson_coupling / low.poisson_coupling == pytest.approx(130.0 / 270.0)
    assert high_voltage.mobility / low.mobility == pytest.approx(270.0 / 130.0)
    assert high_rate.diffusion == low.diffusion
    assert high_rate.source_rate == pytest.approx(low.source_rate, rel=2.0e-15)
    assert low.source_rate == pytest.approx(
        constants.period_s * constants.bohm_speed_m_s / 0.005,
        rel=2.0e-15,
    )


def test_two_zone_source_is_inclusive_and_preserves_tensor_contract() -> None:
    """Both physical source zones include their four specified endpoints."""

    xi_numpy = np.array([0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0])
    expected = np.array([0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0])
    np.testing.assert_array_equal(ccp_source_indicator_numpy(xi_numpy), expected)
    assert CCP_SOURCE_ZONES == ((0.2, 0.4), (0.6, 0.8))

    xi_torch = torch.tensor(xi_numpy.reshape(3, 3), dtype=torch.float32)
    coefficients = ccp_nondimensional_coefficients(200.0, 2.0e20)
    source = ccp_source_torch(xi_torch, coefficients)
    assert source.shape == xi_torch.shape
    assert source.dtype == xi_torch.dtype
    assert source.device == xi_torch.device
    torch.testing.assert_close(
        source,
        torch.tensor(expected.reshape(3, 3), dtype=torch.float32) * coefficients.source_rate,
    )


def test_scaled_curriculum_has_exact_hold_ramp_and_full_boundaries() -> None:
    """The 20k-step recovered schedule is rescaled exactly to 3k meta steps."""

    assert ccp_curriculum_radius(0) == 0.0
    assert ccp_curriculum_radius(750) == 0.0
    assert ccp_curriculum_radius(1_500) == 0.5
    assert ccp_curriculum_radius(2_250) == 1.0
    assert ccp_curriculum_radius(2_999) == 1.0
    with pytest.raises(ValueError, match="meta_steps"):
        ccp_curriculum_radius(3_000)
    with pytest.raises(TypeError, match="integer"):
        ccp_curriculum_radius(True)


def test_task_and_collocation_tapes_are_deterministic_and_stream_separated() -> None:
    """A seed identifies reproducible common-random-number tapes for all arms."""

    assert ccp_random_tape_seeds(4) == ccp_random_tape_seeds(4)
    assert ccp_random_tape_seeds(4) != ccp_random_tape_seeds(3)

    task_a = make_ccp_cpu_generator(4, "task")
    task_b = make_ccp_cpu_generator(4, "task")
    tape_a = tuple(sample_ccp_instance(step, generator=task_a) for step in range(12))
    tape_b = tuple(sample_ccp_instance(step, generator=task_b) for step in range(12))
    assert tape_a == tape_b
    assert ccp_task_tape_sha256(tape_a) == ccp_task_tape_sha256(tape_b)
    assert all(cell.voltage_v == 200.0 for cell in tape_a)
    expected_center_rate = math.sqrt(1.0e20 * 5.0e20)
    assert all(cell.source_rate_m3_s == pytest.approx(expected_center_rate) for cell in tape_a)

    collocation_a = sample_ccp_collocation(
        17,
        generator=make_ccp_cpu_generator(4, "meta_collocation"),
        dtype=torch.float32,
    )
    collocation_b = sample_ccp_collocation(
        17,
        generator=make_ccp_cpu_generator(4, "meta_collocation"),
        dtype=torch.float32,
    )
    collocation_other = sample_ccp_collocation(
        17,
        generator=make_ccp_cpu_generator(3, "meta_collocation"),
        dtype=torch.float32,
    )
    assert torch.equal(collocation_a, collocation_b)
    assert not torch.equal(collocation_a, collocation_other)
    assert ccp_collocation_tape_sha256(collocation_a) == ccp_collocation_tape_sha256(collocation_b)


def test_residual_contract_records_conservative_drift_and_field_order() -> None:
    """The public metadata cannot be mistaken for an expanded drift residual."""

    contract = ccp_residual_contract(ccp_primary_instances()[0])
    assert contract["coordinate_order"] == ("xi", "tau")
    assert contract["field_order"] == ("N", "Phi")
    assert contract["residual_order"] == ("R_N", "R_Phi")
    assert "d_xi(N*Phi_xi)" in str(contract["continuity"])
    assert contract["source_zones"] == CCP_SOURCE_ZONES
