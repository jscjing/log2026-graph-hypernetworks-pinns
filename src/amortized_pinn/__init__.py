"""Equation-conditioned physics-informed solvers for the LoG 2026 paper.

PDE builders expose the fields, terms and residual equations used by the
descriptors and automatic-differentiation physics objectives.
"""

from .families import (
    CCPDescriptorCoefficients,
    CDRCoefficients,
    FisherKPPCoefficients,
    build_ccp_descriptor_spec,
    build_cdr_spec,
    build_fisher_kpp_spec,
    cdr_initial_condition,
)
from .ir import Factor, PDESpec, ResidualEquation, Term
from .reference import CDRReferenceConfig, CDRReferenceSolution, solve_cdr_reference

__all__ = [
    "CCPDescriptorCoefficients",
    "CDRCoefficients",
    "CDRReferenceConfig",
    "CDRReferenceSolution",
    "Factor",
    "FisherKPPCoefficients",
    "PDESpec",
    "ResidualEquation",
    "Term",
    "build_ccp_descriptor_spec",
    "build_cdr_spec",
    "build_fisher_kpp_spec",
    "cdr_initial_condition",
    "solve_cdr_reference",
]
