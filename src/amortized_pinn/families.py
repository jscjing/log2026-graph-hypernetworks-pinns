"""PDE family builders with explicit coefficients and coordinate conventions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor

from .ir import PDESpec, ResidualEquation, Term, factor


def _require_positive(name: str, value: float) -> None:
    if not isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value}")


@dataclass(frozen=True, slots=True)
class CDRCoefficients:
    """Nondimensional scalar CDR coefficients.

    A coefficient may be omitted structurally by the corresponding ``None`` value in
    :class:`CDRCoefficients`; an active coefficient must be strictly positive.
    """

    advection: float | None = None
    diffusion: float | None = None
    reaction: float | None = None


def build_cdr_spec(coefficients: CDRCoefficients) -> PDESpec:
    """Build ``u_t + a u_x - D u_xx - r u(1-u) = 0``.

    Coordinates are nondimensional ``(x,t)`` on ``[0,1) x [0,1]``. At least one
    of advection, diffusion, or reaction must be present. Logistic reaction is
    expanded into ``-r*u + r*u*u`` so descriptors and residuals share monomials.
    """

    active = {
        name
        for name, value in (
            ("advection", coefficients.advection),
            ("diffusion", coefficients.diffusion),
            ("reaction", coefficients.reaction),
        )
        if value is not None
    }
    if not active:
        raise ValueError("CDR requires at least one active motif")

    terms = [Term(1.0, (factor("u", 0, 1),), "u_t")]
    values: dict[str, float] = {}
    if coefficients.advection is not None:
        _require_positive("advection", coefficients.advection)
        values["a"] = coefficients.advection
        terms.append(Term(coefficients.advection, (factor("u", 1, 0),), "a*u_x"))
    if coefficients.diffusion is not None:
        _require_positive("diffusion", coefficients.diffusion)
        values["D"] = coefficients.diffusion
        terms.append(Term(-coefficients.diffusion, (factor("u", 2, 0),), "-D*u_xx"))
    if coefficients.reaction is not None:
        _require_positive("reaction", coefficients.reaction)
        values["r"] = coefficients.reaction
        terms.extend(
            (
                Term(-coefficients.reaction, (factor("u", 0, 0),), "-r*u"),
                Term(
                    coefficients.reaction,
                    (factor("u", 0, 0), factor("u", 0, 0)),
                    "+r*u^2",
                ),
            )
        )

    return PDESpec(
        name="CDR[" + "+".join(sorted(active)) + "]",
        coordinate_names=("x", "t"),
        fields=("u",),
        equations=(ResidualEquation("R_u", "u", tuple(terms)),),
        coefficient_values=values,
        active_motifs=frozenset(active),
        metadata={
            "domain": "x in [0,1) periodic; t in [0,1]",
            "units": "nondimensional",
            "source": "scalar CDR equation",
        },
    )


def cdr_initial_condition(x: Tensor) -> Tensor:
    """Evaluate the fixed CDR initial condition.

    Parameters
    ----------
    x:
        Nondimensional spatial coordinates with shape ``[n_points]`` or
        ``[n_points, 1]``.

    Returns
    -------
    Tensor
        Initial field values with shape ``[n_points, 1]`` and the same dtype/device.
    """

    if x.ndim == 2 and x.shape[1] == 1:
        x = x[:, 0]
    if x.ndim != 1:
        raise ValueError(f"x must have shape [n] or [n,1], got {tuple(x.shape)}")
    two_pi_x = 2.0 * torch.pi * x
    values = (
        0.5
        + 0.20 * torch.sin(two_pi_x)
        + 0.10 * torch.sin(2.0 * two_pi_x + 0.7)
        + 0.05 * torch.cos(3.0 * two_pi_x)
    )
    return values[:, None]


@dataclass(frozen=True, slots=True)
class FisherKPPCoefficients:
    """Required nondimensional coefficients for the two-field Fisher--KPP system.

    Supply all six local coefficients explicitly. A coupling value of ``None``
    means structurally absent; an active coupling must be positive.
    """

    epsilon_u: float
    advection_u: float
    reaction_u: float
    epsilon_v: float
    advection_v: float
    reaction_v: float
    coupling_v_to_u: float | None
    coupling_u_to_v: float | None


def build_fisher_kpp_spec(coefficients: FisherKPPCoefficients) -> PDESpec:
    """Build the coupled Fisher--KPP residual pair.

    The evolution equations are moved to the left-hand side. Coupling motif names
    state information direction (``v_to_u`` is the ``kappa_uv * v`` term in the
    ``u`` equation).
    """

    local_coefficients = {
        "epsilon_u": coefficients.epsilon_u,
        "a_u": coefficients.advection_u,
        "rho_u": coefficients.reaction_u,
        "epsilon_v": coefficients.epsilon_v,
        "a_v": coefficients.advection_v,
        "rho_v": coefficients.reaction_v,
    }
    for name, value in local_coefficients.items():
        _require_positive(name, value)

    def local_terms(field_name: str, eps: float, advection: float, reaction: float) -> list[Term]:
        return [
            Term(1.0, (factor(field_name, 0, 1),), f"{field_name}_t"),
            Term(-eps, (factor(field_name, 2, 0),), f"-eps_{field_name}*{field_name}_xx"),
            Term(advection, (factor(field_name, 1, 0),), f"a_{field_name}*{field_name}_x"),
            Term(-reaction, (factor(field_name, 0, 0),), f"-rho_{field_name}*{field_name}"),
            Term(
                reaction,
                (factor(field_name, 0, 0), factor(field_name, 0, 0)),
                f"+rho_{field_name}*{field_name}^2",
            ),
        ]

    u_terms = local_terms(
        "u", coefficients.epsilon_u, coefficients.advection_u, coefficients.reaction_u
    )
    v_terms = local_terms(
        "v", coefficients.epsilon_v, coefficients.advection_v, coefficients.reaction_v
    )
    active = set()
    values = dict(local_coefficients)
    if coefficients.coupling_v_to_u is not None:
        _require_positive("coupling_v_to_u", coefficients.coupling_v_to_u)
        values["kappa_uv"] = coefficients.coupling_v_to_u
        active.add("v_to_u")
        u_terms.append(Term(-coefficients.coupling_v_to_u, (factor("v", 0, 0),), "-kappa_uv*v"))
    if coefficients.coupling_u_to_v is not None:
        _require_positive("coupling_u_to_v", coefficients.coupling_u_to_v)
        values["kappa_vu"] = coefficients.coupling_u_to_v
        active.add("u_to_v")
        v_terms.append(Term(-coefficients.coupling_u_to_v, (factor("u", 0, 0),), "-kappa_vu*u"))

    if not active:
        structure = "uncoupled"
    elif len(active) == 1:
        structure = next(iter(active))
    else:
        structure = "two_way"
    return PDESpec(
        name=f"FisherKPP[{structure}]",
        coordinate_names=("x", "t"),
        fields=("u", "v"),
        equations=(
            ResidualEquation("R_u", "u", tuple(u_terms)),
            ResidualEquation("R_v", "v", tuple(v_terms)),
        ),
        coefficient_values=values,
        active_motifs=frozenset(active),
        metadata={
            "domain": "periodic spatial domain and time interval supplied by the protocol",
            "units": "nondimensional",
            "coefficient_box": (
                "caller-supplied coefficients; sampling ranges defined by the protocol"
            ),
            "source": "two-field Fisher--KPP equations",
        },
    )


@dataclass(frozen=True, slots=True)
class CCPDescriptorCoefficients:
    """Nondimensional coefficients required by the minimal CCP descriptor."""

    diffusion: float
    mobility: float
    poisson_coupling: float
    source_rate: float


def build_ccp_descriptor_spec(
    coefficients: CCPDescriptorCoefficients,
    *,
    allow_constant_source_approximation: bool = False,
) -> PDESpec:
    """Build an expanded CCP descriptor and optionally a constant-source residual.

    The paper's source is supported on ``x in [0.2,0.4]`` and ``[0.6,0.8]``.
    Its spatial dependence cannot be represented by a scalar zero-factor term.
    By default this function returns a validated spec marked
    ``residual_evaluation=unsupported_spatial_source``; the residual engine
    will refuse it. Setting ``allow_constant_source_approximation=True`` is an
    explicit, scientifically different toy approximation.
    """

    for name, value in (
        ("diffusion", coefficients.diffusion),
        ("mobility", coefficients.mobility),
        ("poisson_coupling", coefficients.poisson_coupling),
        ("source_rate", coefficients.source_rate),
    ):
        _require_positive(name, value)

    continuity_terms = (
        Term(1.0, (factor("N", 0, 1),), "N_t"),
        Term(-coefficients.diffusion, (factor("N", 2, 0),), "-a_D*N_xx"),
        Term(
            coefficients.mobility,
            (factor("N", 1, 0), factor("Phi", 1, 0)),
            "+a_mu*N_x*Phi_x",
        ),
        Term(
            coefficients.mobility,
            (factor("N", 0, 0), factor("Phi", 2, 0)),
            "+a_mu*N*Phi_xx",
        ),
        Term(-coefficients.source_rate, (), "-S (descriptor scalar)"),
    )
    poisson_terms = (
        Term(1.0, (factor("Phi", 2, 0),), "Phi_xx"),
        Term(-coefficients.poisson_coupling, (factor("N", 0, 0),), "-beta*N"),
        Term(coefficients.poisson_coupling, (), "+beta"),
    )
    return PDESpec(
        name="CCP[fixed_structure]",
        coordinate_names=("x", "t"),
        fields=("N", "Phi"),
        equations=(
            ResidualEquation("R_N", "N", continuity_terms),
            ResidualEquation("R_Phi", "Phi", poisson_terms),
        ),
        coefficient_values={
            "a_D": coefficients.diffusion,
            "a_mu": coefficients.mobility,
            "beta": coefficients.poisson_coupling,
            "S": coefficients.source_rate,
        },
        active_motifs=frozenset({"diffusion", "drift", "poisson", "source"}),
        metadata={
            "domain": "x,t in [0,1]; temporal periodicity stated in manuscript",
            "units": "nondimensional coefficients derived from SI constants",
            "source_support": "x in [0.2,0.4] union [0.6,0.8]",
            "residual_evaluation": (
                "constant_source_approximation"
                if allow_constant_source_approximation
                else "unsupported_spatial_source"
            ),
            "source": "CCP continuity and Poisson equations",
        },
    )


InitialCondition = Callable[[Tensor], Tensor]
