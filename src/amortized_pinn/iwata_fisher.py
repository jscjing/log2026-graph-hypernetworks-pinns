"""Polynomial-conditioned Fisher decoder based on Iwata et al. (2023).

The two-field adaptation preserves the equation encoder, condition-set encoder,
and sinusoidal conditional decoder. Coordinates are nondimensional (x,t) on
[0,1)^2; outputs are (u,v). Spatial periodicity and initial values use the same
hard constraints as the graph experiment. No reference solution enters this module.
"""

from __future__ import annotations

from itertools import combinations_with_replacement

import torch
from torch import Tensor, nn

from .backbone import CoordinateEncoding
from .fisher_protocols import fisher_initial_target_torch
from .ir import PDESpec

# Per-field jet order follows Eq. (3) of arXiv:2310.13270, with (x,t) multi-indices.
JET = tuple(
    (field, orders)
    for field in ("u", "v")
    for orders in ((0, 0), (0, 1), (1, 0), (0, 2), (1, 1), (2, 0))
)
MONOMIALS = (
    ((),) + tuple((i,) for i in range(12)) + tuple(combinations_with_replacement(range(12), 2))
)
DICTIONARY_WIDTH = 2 * len(MONOMIALS)
CONDITION_POINTS = 64


def polynomial_coefficients(spec: PDESpec, *, device: torch.device | str) -> Tensor:
    """Return signed float32 coefficients [182], residual-major (u,v).

    Each residual has 91 slots: constant, 12 jet variables, and 78 quadratic
    monomials. Zero means an absent monomial, without centering or normalization.
    Repeated factors implement powers. Unsupported fields/orders/degrees raise.
    """
    if spec.fields != ("u", "v") or spec.coordinate_names != ("x", "t"):
        raise ValueError("Expected two Fisher fields and coordinates (x,t)")
    values = torch.zeros(2, len(MONOMIALS), dtype=torch.float32)
    for equation in spec.equations:
        row = spec.fields.index(equation.target_field)
        for term in equation.terms:
            factors = tuple(sorted(JET.index((f.field, f.derivative_orders)) for f in term.factors))
            values[row, MONOMIALS.index(factors)] += term.coefficient
    return values.flatten().to(device)


class ResidualMLP(nn.Module):
    """Four affine layers with ReLU and identity skips at equal-width layers."""

    def __init__(self, input_width: int, width: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.Linear(input_width, width)] + [nn.Linear(width, width) for _ in range(3)]
        )

    def forward(self, values: Tensor) -> Tensor:
        """Map [...,input_width] to [...,width], retaining leading axes."""
        for index, layer in enumerate(self.layers):
            updated = torch.relu(layer(values))
            values = updated if index == 0 else values + updated
        return values


class IwataEncoder(nn.Module):
    """Encode a two-residual coefficient dictionary and fixed IC point set.

    The condition branch sees 64 fixed periodic-grid points at t=0 and both known
    initial values. This branch is constant across this benchmark's tasks, since
    their prescribed initial fields are fixed. It supplies no interior labels.
    """

    def __init__(self, width: int) -> None:
        super().__init__()
        self.coordinates = CoordinateEncoding(2, (0,), (1.0, 2.0, 3.0, 4.0))
        self.equation = ResidualMLP(DICTIONARY_WIDTH, width)
        self.condition_point = ResidualMLP(self.coordinates.output_width + 2, width)
        self.condition_set = ResidualMLP(width, width)
        self.combine = nn.Linear(2 * width, width)
        x = torch.arange(CONDITION_POINTS, dtype=torch.float32) / CONDITION_POINTS
        self.register_buffer("initial_coordinates", torch.stack((x, torch.zeros_like(x)), dim=1))

    def forward(self, coefficients: Tensor) -> Tensor:
        """Map one signed dictionary [182] to one problem representation [width]."""
        if coefficients.shape != (DICTIONARY_WIDTH,):
            raise ValueError("Expected one residual-major coefficient dictionary [182]")
        points = self.initial_coordinates
        conditions = torch.cat(
            (self.coordinates(points), fisher_initial_target_torch(points)), dim=1
        )
        boundary = self.condition_set(self.condition_point(conditions).mean(dim=0))
        return self.combine(torch.cat((self.equation(coefficients), boundary)))


class IwataDecoder(nn.Module):
    """Coordinate projection plus five-layer sine decoder conditioned on latent z.

    The five decoder layers are a concatenation projection, three residual hidden
    layers, and a linear two-field output. PyTorch Linear initialization is explicit
    here; the paper does not give an initialization prescription for its sine net.
    """

    def __init__(self, width: int) -> None:
        super().__init__()
        if width < 2:
            raise ValueError("Decoder width must be at least two")
        self.width = width
        self.coordinates = CoordinateEncoding(2, (0,), (1.0, 2.0, 3.0, 4.0))
        self.point = nn.Linear(self.coordinates.output_width, width)
        self.condition = nn.Linear(2 * width, width)
        self.hidden = nn.ModuleList(nn.Linear(width, width) for _ in range(3))
        self.output = nn.Linear(width, 2)

    def forward(self, coordinates: Tensor, latent: Tensor) -> Tensor:
        """Return raw fields [points,2] from coordinates [points,2] and z [width]."""
        if latent.shape != (self.width,):
            raise ValueError("Latent shape must equal decoder width")
        point = self.point(self.coordinates(coordinates))
        hidden = torch.sin(self.condition(torch.cat((point, latent.expand(len(point), -1)), dim=1)))
        for layer in self.hidden:
            hidden = hidden + torch.sin(layer(hidden))
        return self.output(hidden)


def build_iwata(
    width: int, seed: int, device: torch.device | str
) -> tuple[IwataDecoder, IwataEncoder]:
    """Build float32 modules with an explicit seed; changes global torch RNG."""
    torch.manual_seed(seed)
    decoder = IwataDecoder(width)
    encoder = IwataEncoder(width)
    return decoder.to(device), encoder.to(device)
