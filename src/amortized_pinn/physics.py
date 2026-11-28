"""Autograd residual evaluation and physics-only loss construction."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from .backbone import SharedFactorizedPINN
from .ir import Factor, PDESpec

PredictionTransform = Callable[[Tensor, Tensor], Tensor]
InitialTarget = Callable[[Tensor], Tensor]
ResidualEvaluator = Callable[[PDESpec, Tensor, Tensor], Tensor]


def identity_prediction(raw_predictions: Tensor, coordinates: Tensor) -> Tensor:
    """Return raw predictions unchanged after checking aligned point counts."""

    if raw_predictions.shape[0] != coordinates.shape[0]:
        raise ValueError("Prediction and coordinate point counts differ")
    return raw_predictions


def hard_initial_condition_transform(
    initial_target: InitialTarget,
    *,
    time_axis: int = 1,
    initial_time: float = 0.0,
) -> PredictionTransform:
    """Create ``u = u0 + (t-t0)*raw`` to impose an initial condition exactly.

    The supplied initial target receives full coordinates with shape
    ``[n_points,n_coordinates]`` and must return ``[n_points,n_fields]``.
    Units of the multiplier follow the caller's coordinate convention; the paper
    families are nondimensional.
    """

    def transform(raw_predictions: Tensor, coordinates: Tensor) -> Tensor:
        if time_axis < 0 or time_axis >= coordinates.shape[1]:
            raise ValueError("time_axis is outside coordinate columns")
        initial = initial_target(coordinates)
        if initial.shape != raw_predictions.shape:
            raise ValueError(
                f"Initial target shape {tuple(initial.shape)} does not match predictions "
                f"{tuple(raw_predictions.shape)}"
            )
        time_offset = coordinates[:, time_axis : time_axis + 1] - initial_time
        result = initial + time_offset * raw_predictions
        _require_finite(result, "hard-ansatz prediction")
        return result

    return transform


def _differentiate(value: Tensor, coordinates: Tensor, axis: int) -> Tensor:
    if not value.requires_grad:
        raise RuntimeError("Derivative input is disconnected from coordinates")
    gradient = torch.autograd.grad(
        value,
        coordinates,
        grad_outputs=torch.ones_like(value),
        create_graph=True,
        retain_graph=True,
        allow_unused=False,
    )[0]
    derivative = gradient[:, axis]
    _require_finite(derivative, f"derivative along axis {axis}")
    return derivative


def evaluate_residuals(spec: PDESpec, coordinates: Tensor, predictions: Tensor) -> Tensor:
    """Evaluate every residual equation from the shared term IR using autograd.

    Parameters
    ----------
    spec:
        Validated PDE instance.
    coordinates:
        Coordinate tensor ``[n_points,n_coordinates]`` with
        ``requires_grad=True``.
    predictions:
        Differentiable field tensor ``[n_points,n_fields]`` in ``spec.fields``
        order.

    Returns
    -------
    Tensor
        Residual values ``[n_points,n_equations]``.

    Raises
    ------
    NotImplementedError
        If the spec marks a spatial source unsupported by the scalar-term IR.
    """

    if spec.metadata.get("residual_evaluation") == "unsupported_spatial_source":
        raise NotImplementedError(
            "Exact CCP residual requires the spatially supported source S(x); "
            "use a residual extension or explicitly request the constant-source approximation"
        )
    expected_coordinate_shape = (coordinates.shape[0], len(spec.coordinate_names))
    if coordinates.ndim != 2 or coordinates.shape != expected_coordinate_shape:
        raise ValueError(
            f"coordinates must have shape [n,{len(spec.coordinate_names)}], "
            f"got {tuple(coordinates.shape)}"
        )
    if not coordinates.requires_grad:
        raise ValueError("coordinates.requires_grad must be True for autograd residuals")
    if predictions.shape != (coordinates.shape[0], len(spec.fields)):
        raise ValueError(
            f"predictions must have shape {(coordinates.shape[0], len(spec.fields))}, "
            f"got {tuple(predictions.shape)}"
        )
    _require_finite(predictions, "field predictions")

    cache: dict[tuple[str, tuple[int, ...]], Tensor] = {}

    def factor_value(term_factor: Factor) -> Tensor:
        key = (term_factor.field, term_factor.derivative_orders)
        if key in cache:
            return cache[key]
        value = predictions[:, spec.field_index(term_factor.field)]
        for axis, order in enumerate(term_factor.derivative_orders):
            for _ in range(order):
                value = _differentiate(value, coordinates, axis)
        cache[key] = value
        return value

    residual_columns: list[Tensor] = []
    for equation in spec.equations:
        residual = torch.zeros(
            coordinates.shape[0], dtype=predictions.dtype, device=predictions.device
        )
        for term in equation.terms:
            contribution = torch.full_like(residual, term.coefficient)
            for term_factor in term.factors:
                contribution = contribution * factor_value(term_factor)
            residual = residual + contribution
        _require_finite(residual, f"residual {equation.name}")
        residual_columns.append(residual[:, None])
    return torch.cat(residual_columns, dim=1)


@dataclass(frozen=True, slots=True)
class PhysicsBatch:
    """Collocation coordinates for residual, initial, and periodic losses.

    All tensors use shape ``[n_points,n_coordinates]``. Left/right periodic
    tensors must have equal shape and aligned nonperiodic coordinates.
    """

    interior: Tensor
    initial: Tensor | None = None
    periodic_left: Tensor | None = None
    periodic_right: Tensor | None = None

    def __post_init__(self) -> None:
        if self.interior.ndim != 2 or self.interior.shape[0] == 0:
            raise ValueError("interior must have shape [n_points,n_coordinates]")
        n_coordinates = self.interior.shape[1]
        for name, tensor in (
            ("initial", self.initial),
            ("periodic_left", self.periodic_left),
            ("periodic_right", self.periodic_right),
        ):
            if tensor is not None and (tensor.ndim != 2 or tensor.shape[1] != n_coordinates):
                raise ValueError(f"{name} coordinate shape is inconsistent")
            if tensor is not None:
                _require_finite(tensor, name)
        if (self.periodic_left is None) != (self.periodic_right is None):
            raise ValueError("periodic_left and periodic_right must be provided together")
        if self.periodic_left is not None and self.periodic_left.shape != self.periodic_right.shape:
            raise ValueError("Periodic boundary coordinate tensors must have equal shape")
        _require_finite(self.interior, "interior coordinates")


@dataclass(frozen=True, slots=True)
class LossWeights:
    """Non-negative weights for residual, initial, periodic, and basis penalties.

    ``residual_equations`` optionally assigns one non-negative weight to each
    residual equation. The weighted residual is the sum of per-equation mean
    squares. When it is ``None``, all residual entries are averaged, preserving
    the scalar-family behavior. This explicit option is needed for coupled
    systems such as the manuscript's CCP benchmark.
    """

    residual: float = 1.0
    initial: float = 1.0
    periodic: float = 1.0
    orthogonality: float = 0.0
    residual_equations: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("residual", self.residual),
            ("initial", self.initial),
            ("periodic", self.periodic),
            ("orthogonality", self.orthogonality),
        ):
            if not torch.isfinite(torch.tensor(value)).item() or value < 0.0:
                raise ValueError(f"Loss weight {name} must be finite and non-negative")
        if self.residual_equations is not None:
            if not self.residual_equations:
                raise ValueError("residual_equations must be non-empty or None")
            for value in self.residual_equations:
                if not torch.isfinite(torch.tensor(value)).item() or value < 0.0:
                    raise ValueError("Equation residual weights must be finite and non-negative")
            if sum(self.residual_equations) <= 0.0:
                raise ValueError("At least one equation residual weight must be positive")


@dataclass(frozen=True, slots=True)
class PhysicsLoss:
    """Named scalar loss components; every tensor has shape ``[]``."""

    total: Tensor
    residual: Tensor
    initial: Tensor
    periodic: Tensor
    orthogonality: Tensor


def physics_loss(
    backbone: SharedFactorizedPINN,
    codes: Tensor,
    spec: PDESpec,
    batch: PhysicsBatch,
    *,
    weights: LossWeights,
    initial_target: InitialTarget | None = None,
    prediction_transform: PredictionTransform = identity_prediction,
    residual_evaluator: ResidualEvaluator = evaluate_residuals,
) -> PhysicsLoss:
    """Compute a finite physics-only objective for one PDE task.

    A caller may provide an explicit ``residual_evaluator`` for physics that the
    minimal scalar-term IR cannot express, for example a spatially supported
    source. It must return ``[n_points,n_equations]`` in ``spec.equations``
    order; no source values or solution labels are inferred here.
    """

    interior = batch.interior.detach().clone().requires_grad_(True)
    raw = backbone(interior, codes)
    predictions = prediction_transform(raw, interior)
    residual_values = residual_evaluator(spec, interior, predictions)
    expected_residual_shape = (interior.shape[0], len(spec.equations))
    if residual_values.shape != expected_residual_shape:
        raise ValueError(
            "Residual evaluator must return "
            f"{expected_residual_shape}, got {tuple(residual_values.shape)}"
        )
    _require_finite(residual_values, "residual evaluator output")
    per_equation_residual = residual_values.square().mean(dim=0)
    if weights.residual_equations is None:
        residual_loss = per_equation_residual.mean()
    else:
        if len(weights.residual_equations) != len(spec.equations):
            raise ValueError(
                "residual_equations length must match the number of residual equations"
            )
        equation_weights = torch.as_tensor(
            weights.residual_equations,
            dtype=per_equation_residual.dtype,
            device=per_equation_residual.device,
        )
        residual_loss = torch.sum(equation_weights * per_equation_residual)

    zero = torch.zeros((), dtype=residual_loss.dtype, device=residual_loss.device)
    initial_loss = zero
    if batch.initial is not None:
        if initial_target is None:
            raise ValueError("initial_target is required when initial points are provided")
        raw_initial = backbone(batch.initial, codes)
        predicted_initial = prediction_transform(raw_initial, batch.initial)
        target_initial = initial_target(batch.initial)
        if target_initial.shape != predicted_initial.shape:
            raise ValueError("Initial target and prediction shapes differ")
        _require_finite(target_initial, "initial target")
        initial_loss = (predicted_initial - target_initial).square().mean()

    periodic_loss = zero
    if batch.periodic_left is not None and batch.periodic_right is not None:
        left = prediction_transform(backbone(batch.periodic_left, codes), batch.periodic_left)
        right = prediction_transform(backbone(batch.periodic_right, codes), batch.periodic_right)
        periodic_loss = (left - right).square().mean()

    orthogonality_loss = backbone.orthogonality_penalty()
    total = (
        weights.residual * residual_loss
        + weights.initial * initial_loss
        + weights.periodic * periodic_loss
        + weights.orthogonality * orthogonality_loss
    )
    for name, value in (
        ("total loss", total),
        ("residual loss", residual_loss),
        ("initial loss", initial_loss),
        ("periodic loss", periodic_loss),
        ("orthogonality loss", orthogonality_loss),
    ):
        _require_finite(value, name)
    return PhysicsLoss(total, residual_loss, initial_loss, periodic_loss, orthogonality_loss)


def _require_finite(tensor: Tensor, name: str) -> None:
    if not torch.isfinite(tensor).all().item():
        raise FloatingPointError(f"{name} contains NaN or Inf")
