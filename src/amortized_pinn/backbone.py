"""Shared factorized PINN backbone configured by per-instance diagonal codes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch
from torch import Tensor, nn

ActivationName = Literal["gelu", "tanh"]
BasisInitialization = Literal["orthogonal", "uniform_scaled"]


def _check_finite(tensor: Tensor, name: str) -> None:
    if not torch.isfinite(tensor).all().item():
        raise FloatingPointError(f"{name} contains NaN or Inf")


class CoordinateEncoding(nn.Module):
    """Fixed raw/Fourier coordinate encoding with explicit periodic axes.

    Parameters
    ----------
    n_coordinates:
        Number of coordinate columns in each input tensor.
    periodic_axes:
        Zero-based axes represented only through sine/cosine features so the
        encoding is periodic. Nonperiodic axes are passed through raw.
    frequencies:
        Positive dimensionless frequencies. For a coordinate normalized to
        ``[0,1]``, frequency 1 means ``sin(2*pi*x), cos(2*pi*x)``.
    """

    def __init__(
        self,
        n_coordinates: int,
        periodic_axes: Sequence[int] = (),
        frequencies: Sequence[float] = (1.0,),
    ) -> None:
        super().__init__()
        if n_coordinates <= 0:
            raise ValueError("n_coordinates must be positive")
        axes = tuple(int(axis) for axis in periodic_axes)
        if len(set(axes)) != len(axes) or any(axis < 0 or axis >= n_coordinates for axis in axes):
            raise ValueError("periodic_axes must be unique valid coordinate indices")
        if not frequencies or any(value <= 0.0 for value in frequencies):
            raise ValueError("Fourier frequencies must be positive")
        self.n_coordinates = n_coordinates
        self.periodic_axes = axes
        self.nonperiodic_axes = tuple(axis for axis in range(n_coordinates) if axis not in axes)
        self.register_buffer("frequencies", torch.tensor(tuple(frequencies), dtype=torch.float64))

    @property
    def output_width(self) -> int:
        """Return encoded coordinate feature width."""

        return len(self.nonperiodic_axes) + 2 * len(self.periodic_axes) * len(self.frequencies)

    def forward(self, coordinates: Tensor) -> Tensor:
        """Encode coordinates of shape ``[n_points,n_coordinates]``."""

        if coordinates.ndim != 2 or coordinates.shape[1] != self.n_coordinates:
            raise ValueError(
                f"Expected coordinates [n,{self.n_coordinates}], got {tuple(coordinates.shape)}"
            )
        features: list[Tensor] = []
        for axis in self.nonperiodic_axes:
            features.append(coordinates[:, axis : axis + 1])
        frequencies = self.frequencies.to(dtype=coordinates.dtype, device=coordinates.device)
        for axis in self.periodic_axes:
            phase = 2.0 * torch.pi * coordinates[:, axis : axis + 1] * frequencies[None, :]
            features.extend((torch.sin(phase), torch.cos(phase)))
        if not features:
            raise RuntimeError("Coordinate encoding produced no features")
        encoded = torch.cat(features, dim=-1)
        _check_finite(encoded, "coordinate encoding")
        return encoded


class SharedFactorizedPINN(nn.Module):
    """Multi-field PINN with shared square bases and per-field diagonal codes.

    Codes have shape ``[n_fields,n_hidden_layers,width]``. Coordinates have shape
    ``[n_points,n_coordinates]``. Predictions have shape
    ``[n_points,n_fields]``. All values use the caller-selected nondimensional or
    dimensional convention; this module performs no implicit normalization.
    """

    def __init__(
        self,
        coordinate_encoding: CoordinateEncoding,
        *,
        max_fields: int,
        width: int,
        hidden_layers: int,
        activation: ActivationName = "gelu",
        basis_initialization: BasisInitialization = "orthogonal",
    ) -> None:
        super().__init__()
        if min(max_fields, width, hidden_layers) <= 0:
            raise ValueError("Backbone dimensions must be positive")
        if activation not in {"gelu", "tanh"}:
            raise ValueError(f"Unsupported activation {activation!r}")
        if basis_initialization not in {"orthogonal", "uniform_scaled"}:
            raise ValueError(f"Unsupported basis initialization {basis_initialization!r}")
        self.coordinate_encoding = coordinate_encoding
        self.max_fields = max_fields
        self.width = width
        self.hidden_layers = hidden_layers
        self.activation: ActivationName = activation
        self.basis_initialization: BasisInitialization = basis_initialization
        self.input_layers = nn.ModuleList(
            nn.Linear(coordinate_encoding.output_width, width) for _ in range(max_fields)
        )
        self.output_layers = nn.ModuleList(nn.Linear(width, 1) for _ in range(max_fields))
        self.left_bases = nn.ParameterList(
            nn.Parameter(torch.empty(width, width)) for _ in range(hidden_layers)
        )
        self.right_bases = nn.ParameterList(
            nn.Parameter(torch.empty(width, width)) for _ in range(hidden_layers)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize all layers using the configured basis rule.

        ``orthogonal`` gives each square basis orthonormal columns.
        ``uniform_scaled`` samples each basis entry from ``U(0, 1/width)``.
        """

        for layer in (*self.input_layers, *self.output_layers):
            layer.reset_parameters()
        with torch.no_grad():
            for left, right in zip(self.left_bases, self.right_bases, strict=True):
                if self.basis_initialization == "orthogonal":
                    nn.init.orthogonal_(left)
                    nn.init.orthogonal_(right)
                else:
                    left.uniform_(0.0, 1.0 / self.width)
                    right.uniform_(0.0, 1.0 / self.width)

    def _activate(self, values: Tensor) -> Tensor:
        """Apply the configured pointwise hidden activation."""

        if self.activation == "gelu":
            return torch.nn.functional.gelu(values)
        return torch.tanh(values)

    def forward(self, coordinates: Tensor, codes: Tensor) -> Tensor:
        """Predict all configured fields at query coordinates."""

        if codes.ndim != 3:
            raise ValueError("codes must have shape [n_fields,n_layers,width]")
        n_fields, n_layers, code_width = codes.shape
        if n_fields <= 0 or n_fields > self.max_fields:
            raise ValueError("Code field count is outside backbone capacity")
        if n_layers != self.hidden_layers or code_width != self.width:
            raise ValueError(
                f"Expected codes [fields,{self.hidden_layers},{self.width}], "
                f"got {tuple(codes.shape)}"
            )
        encoded = self.coordinate_encoding(coordinates)
        outputs: list[Tensor] = []
        for field_id in range(n_fields):
            hidden = self._activate(self.input_layers[field_id](encoded))
            for layer_id, (left, right) in enumerate(
                zip(self.left_bases, self.right_bases, strict=True)
            ):
                diagonal = torch.relu(codes[field_id, layer_id])
                weight = left @ torch.diag(diagonal) @ right
                hidden = self._activate(hidden @ weight.T)
            outputs.append(self.output_layers[field_id](hidden))
        predictions = torch.cat(outputs, dim=1)
        _check_finite(predictions, "PINN predictions")
        return predictions

    def orthogonality_penalty(self) -> Tensor:
        """Return mean squared deviation of bases from orthogonal matrices."""

        penalties: list[Tensor] = []
        identity = torch.eye(
            self.width,
            dtype=self.left_bases[0].dtype,
            device=self.left_bases[0].device,
        )
        for left, right in zip(self.left_bases, self.right_bases, strict=True):
            penalties.append((left.T @ left - identity).square().mean())
            penalties.append((right @ right.T - identity).square().mean())
        penalty = torch.stack(penalties).mean()
        _check_finite(penalty, "orthogonality penalty")
        return penalty

    def freeze_factor_bases(self) -> None:
        """Disable gradients for shared factor bases only."""

        for parameter in (*self.left_bases, *self.right_bases):
            parameter.requires_grad_(False)
