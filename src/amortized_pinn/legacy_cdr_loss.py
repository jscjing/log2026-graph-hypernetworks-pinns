"""Loss reductions for scalar CDR.

The meta objective averages the three physics/condition components over five
or seven structures and adds the basis penalty once. Deployment handles one
task at a time and uses no orthogonality term. Periodic derivative matching is
not part of this objective; supplying that component raises an error."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .legacy_cdr_backbone import LegacyCDRBackbone


def _require_loss_vector(value: Tensor, name: str, expected_length: int) -> Tensor:
    """Validate one finite floating loss vector with a declared structure axis."""

    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.ndim != 1 or value.shape[0] != expected_length:
        raise ValueError(f"{name} must have shape [{expected_length}]")
    if not value.is_floating_point():
        raise TypeError(f"{name} must use a floating dtype")
    if not torch.isfinite(value).all().item():
        raise FloatingPointError(f"{name} contains NaN or Inf")
    if torch.any(value < 0.0).item():
        raise ValueError(f"{name} cannot contain negative mean-squared losses")
    return value


def _require_scalar_loss(value: Tensor, name: str) -> Tensor:
    """Validate one finite scalar tensor without detaching its gradient."""

    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.ndim != 0:
        raise ValueError(f"{name} must be a scalar tensor")
    if not value.is_floating_point():
        raise TypeError(f"{name} must use a floating dtype")
    if not torch.isfinite(value).item():
        raise FloatingPointError(f"{name} contains NaN or Inf")
    if (value < 0.0).item():
        raise ValueError(f"{name} cannot be a negative mean-squared loss")
    return value


@dataclass(frozen=True, slots=True)
class LegacyCDRLossContract:
    """Exact component weights for one recovered training phase."""

    phase: str
    residual: float
    initial: float
    periodic_value: float
    periodic_dx: float
    orthogonality: float

    def __post_init__(self) -> None:
        expected = {
            "meta": (1.0, 1.0, 1.0, 0.0, 1e-4),
            "deploy": (1.0, 1.0, 1.0, 0.0, 0.0),
        }
        if self.phase not in expected:
            raise ValueError("phase must be 'meta' or 'deploy'")
        observed = (
            self.residual,
            self.initial,
            self.periodic_value,
            self.periodic_dx,
            self.orthogonality,
        )
        if observed != expected[self.phase]:
            raise ValueError(f"loss weights do not match recovered {self.phase} contract")

    @classmethod
    def meta(cls) -> LegacyCDRLossContract:
        """Return ``(1,1,1,0,1e-4)`` for grouped meta-training."""

        return cls("meta", 1.0, 1.0, 1.0, 0.0, 1e-4)

    @classmethod
    def deploy(cls) -> LegacyCDRLossContract:
        """Return ``(1,1,1,0,0)`` for one-task deployment."""

        return cls("deploy", 1.0, 1.0, 1.0, 0.0, 0.0)


def legacy_cdr_meta_objective(
    residual_losses: Tensor,
    initial_losses: Tensor,
    periodic_value_losses: Tensor,
    backbone: LegacyCDRBackbone,
    *,
    periodic_dx_losses: Tensor | None = None,
) -> Tensor:
    """Return the recovered grouped meta objective.

    Each component tensor has shape ``[n_structures]`` with ``n_structures``
    exactly five (in-scope) or seven (high-reaction). Values are per-structure
    mean-squared losses after point reduction. The three data components are
    summed per structure, averaged with equal structure weight, and the summed
    Frobenius orthogonality penalty is added once with coefficient ``1e-4``.
    """

    if not isinstance(backbone, LegacyCDRBackbone):
        raise TypeError("backbone must be LegacyCDRBackbone")
    if periodic_dx_losses is not None:
        raise ValueError("legacy CDR has no periodic-derivative loss component")
    if not isinstance(residual_losses, Tensor):
        raise TypeError("residual_losses must be a torch.Tensor")
    if residual_losses.ndim != 1 or residual_losses.shape[0] not in {5, 7}:
        raise ValueError("legacy grouped meta loss requires exactly 5 or 7 structures")
    n_structures = residual_losses.shape[0]
    residual = _require_loss_vector(residual_losses, "residual_losses", n_structures)
    initial = _require_loss_vector(initial_losses, "initial_losses", n_structures)
    periodic = _require_loss_vector(
        periodic_value_losses,
        "periodic_value_losses",
        n_structures,
    )
    if not (residual.device == initial.device == periodic.device):
        raise ValueError("all loss vectors must share one device")
    if not (residual.dtype == initial.dtype == periodic.dtype):
        raise TypeError("all loss vectors must share one floating dtype")
    backbone_device = backbone.validate_execution_state()
    if residual.device != backbone_device:
        raise ValueError("loss vectors and backbone must share one device")
    if residual.dtype != torch.float32:
        raise TypeError("legacy CDR meta loss requires torch.float32")

    contract = LegacyCDRLossContract.meta()
    data_loss = (
        contract.residual * residual
        + contract.initial * initial
        + contract.periodic_value * periodic
    ).mean()
    total = data_loss + contract.orthogonality * backbone.orthogonality_penalty()
    if not torch.isfinite(total).item():
        raise FloatingPointError("legacy meta objective contains NaN or Inf")
    return total


def legacy_cdr_deploy_objective(
    residual_loss: Tensor,
    initial_loss: Tensor,
    periodic_value_loss: Tensor,
    *,
    periodic_dx_loss: Tensor | None = None,
) -> Tensor:
    """Return the recovered one-task deployment objective.

    Every input is a scalar mean-squared loss. Orthogonality is absent, and a
    periodic derivative component is rejected even if numerically zero.
    """

    if periodic_dx_loss is not None:
        raise ValueError("legacy CDR has no periodic-derivative loss component")
    residual = _require_scalar_loss(residual_loss, "residual_loss")
    initial = _require_scalar_loss(initial_loss, "initial_loss")
    periodic = _require_scalar_loss(periodic_value_loss, "periodic_value_loss")
    if not (residual.device == initial.device == periodic.device):
        raise ValueError("all deployment losses must share one device")
    if not (residual.dtype == initial.dtype == periodic.dtype):
        raise TypeError("all deployment losses must share one floating dtype")
    if residual.dtype != torch.float32:
        raise TypeError("legacy CDR deployment loss requires torch.float32")
    contract = LegacyCDRLossContract.deploy()
    total = (
        contract.residual * residual
        + contract.initial * initial
        + contract.periodic_value * periodic
    )
    if not torch.isfinite(total).item():
        raise FloatingPointError("legacy deployment objective contains NaN or Inf")
    return total
