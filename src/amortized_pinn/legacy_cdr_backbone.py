"""Factorized backbone for scalar CDR.

Each coded layer includes a bias, giving the paper-scale scalar backbone
395,009 parameters. Coordinates are nondimensional ``(x, t)`` pairs with shape
``[n_points, 2]`` and dtype ``torch.float32``. Codes have shape
``[1, n_coded_layers, width]``; the leading singleton is the field axis used
by the shared physics interface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn

LegacyDeploymentMode = Literal["full", "frozen_bases"]
LegacyCodeTransform = Literal["submitted_direct_code"]

LEGACY_CDR_COORDINATE_WIDTH = 2
LEGACY_CDR_BACKBONE_WIDTH = 256
LEGACY_CDR_CODED_LAYERS = 3
LEGACY_CDR_BACKBONE_PARAMETERS = 395_009


def _require_positive_integer(value: object, name: str) -> int:
    """Return a positive integer while rejecting booleans."""

    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _require_finite(tensor: Tensor, name: str) -> None:
    """Raise rather than propagating a non-finite scientific result."""

    if not torch.isfinite(tensor).all().item():
        raise FloatingPointError(f"{name} contains NaN or Inf")


@dataclass(frozen=True, slots=True)
class LegacyCDRBackboneParameterLedger:
    """Named scalar-parameter counts for one scalar legacy CDR backbone.

    Counts include the input and output affine maps, two dense square bases per
    coded layer, and one bias vector per coded layer. Task codes belong to a
    deployment or hypernetwork and are intentionally not counted here.
    """

    coordinate_width: int
    width: int
    coded_layers: int
    input_affine: int
    output_affine: int
    factor_bases: int
    coded_layer_biases: int
    total: int


def legacy_cdr_backbone_parameter_ledger(
    *,
    coordinate_width: int = LEGACY_CDR_COORDINATE_WIDTH,
    width: int = LEGACY_CDR_BACKBONE_WIDTH,
    coded_layers: int = LEGACY_CDR_CODED_LAYERS,
) -> LegacyCDRBackboneParameterLedger:
    """Return exact component counts for a scalar factorized backbone.

    Parameters are integer dimensions. The recovered submitted path has
    ``coordinate_width=2``, ``width=256``, and ``coded_layers=3``. Other positive
    sizes are useful only for unit tests and do not constitute paper settings.
    """

    coordinate_width = _require_positive_integer(coordinate_width, "coordinate_width")
    width = _require_positive_integer(width, "width")
    coded_layers = _require_positive_integer(coded_layers, "coded_layers")
    input_affine = coordinate_width * width + width
    output_affine = width + 1
    factor_bases = 2 * coded_layers * width * width
    coded_layer_biases = coded_layers * width
    total = input_affine + output_affine + factor_bases + coded_layer_biases
    return LegacyCDRBackboneParameterLedger(
        coordinate_width=coordinate_width,
        width=width,
        coded_layers=coded_layers,
        input_affine=input_affine,
        output_affine=output_affine,
        factor_bases=factor_bases,
        coded_layer_biases=coded_layer_biases,
        total=total,
    )


class LegacyCDRBackbone(nn.Module):
    """Scalar submitted CDR backbone with recovered coded-layer biases.

    The forward recurrence is

    ``h0 = tanh(W_in [x,t] + b_in)``

    ``h(l+1) = tanh(h(l) @ (C(l) diag(s(l)) R(l))^T + b(l))``

    followed by one affine scalar output. Both factor bases use orthogonal
    initialization with gain one; coded-layer biases are zero; the input and
    output layers retain PyTorch's ``Linear`` initialization (Kaiming-uniform
    with ``a=sqrt(5)`` and its corresponding bias bound). Parameters are created
    explicitly in float32 because that dtype is part of the recovered contract.

    ReLU belongs to the descriptor encoder's three output heads. Once emitted,
    codes are used directly by the factorized layer. This matters during
    deployment because detached codes are trainable and may cross zero.
    """

    max_fields = 1

    def __init__(
        self,
        *,
        width: int = LEGACY_CDR_BACKBONE_WIDTH,
        coded_layers: int = LEGACY_CDR_CODED_LAYERS,
        code_transform: LegacyCodeTransform = "submitted_direct_code",
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        if code_transform != "submitted_direct_code":
            raise ValueError("legacy CDR coded layers require submitted_direct_code")
        self.width = _require_positive_integer(width, "width")
        self.hidden_layers = _require_positive_integer(coded_layers, "coded_layers")
        self.coordinate_width = LEGACY_CDR_COORDINATE_WIDTH
        self.code_transform: LegacyCodeTransform = code_transform
        self.artifact_equivalence_recovered = True

        self.input_layer = nn.Linear(
            self.coordinate_width,
            self.width,
            bias=True,
            device=device,
            dtype=torch.float32,
        )
        self.left_bases = nn.ParameterList()
        self.right_bases = nn.ParameterList()
        self.layer_biases = nn.ParameterList()
        # The original seed stream constructs and initializes C, R, and b for
        # each coded layer before constructing the output affine map.
        with torch.no_grad():
            for _ in range(self.hidden_layers):
                left = nn.Parameter(
                    torch.empty(self.width, self.width, device=device, dtype=torch.float32)
                )
                right = nn.Parameter(
                    torch.empty(self.width, self.width, device=device, dtype=torch.float32)
                )
                nn.init.orthogonal_(left, gain=1.0)
                nn.init.orthogonal_(right, gain=1.0)
                self.left_bases.append(left)
                self.right_bases.append(right)
                self.layer_biases.append(
                    nn.Parameter(torch.zeros(self.width, device=device, dtype=torch.float32))
                )
        self.output_layer = nn.Linear(
            self.width,
            1,
            bias=True,
            device=device,
            dtype=torch.float32,
        )

    def reset_factor_parameters(self) -> None:
        """Orthogonally initialize factor bases and zero coded-layer biases.

        Input/output affine layers are not reset here: their constructors have
        already applied the recovered framework-default initialization. This
        avoids silently consuming a second initialization draw.
        """

        with torch.no_grad():
            for left, right, bias in zip(
                self.left_bases,
                self.right_bases,
                self.layer_biases,
                strict=True,
            ):
                nn.init.orthogonal_(left, gain=1.0)
                nn.init.orthogonal_(right, gain=1.0)
                bias.zero_()

    @property
    def parameter_ledger(self) -> LegacyCDRBackboneParameterLedger:
        """Return formula-derived counts for this object's dimensions."""

        return legacy_cdr_backbone_parameter_ledger(
            coordinate_width=self.coordinate_width,
            width=self.width,
            coded_layers=self.hidden_layers,
        )

    def validate_execution_state(self) -> torch.device:
        """Validate every parameter and return the unique execution device.

        The recovered path is strictly float32. Mixed devices, meta tensors,
        and non-finite parameters are rejected before codes are created or
        optimizer trainability is mutated.
        """

        named_parameters = tuple(self.named_parameters())
        if not named_parameters:
            raise RuntimeError("legacy CDR backbone unexpectedly has no parameters")
        parameter_dtypes = {parameter.dtype for _, parameter in named_parameters}
        if parameter_dtypes != {torch.float32}:
            raise TypeError("legacy CDR backbone parameters must remain torch.float32")
        parameter_devices = {parameter.device for _, parameter in named_parameters}
        if len(parameter_devices) != 1:
            raise ValueError("legacy CDR backbone parameters must share one device")
        device = next(iter(parameter_devices))
        if device.type == "meta":
            raise ValueError("legacy CDR backbone cannot execute on the meta device")
        for name, parameter in named_parameters:
            _require_finite(parameter, f"backbone parameter {name}")
        return device

    def _execution_device_contract(self) -> torch.device:
        """Return the execution device after cheap dtype/device checks.

        Full parameter finiteness is checked at training and deployment entry
        points by :meth:`validate_execution_state`.  Re-scanning every scalar
        parameter on each of the several forward calls in one physics loss is
        prohibitively expensive at paper width.  Forward evaluation still
        rejects non-finite inputs, codes, and predictions, so a numerical
        failure cannot silently enter a reported loss.
        """

        parameters = tuple(self.parameters())
        if not parameters:
            raise RuntimeError("legacy CDR backbone unexpectedly has no parameters")
        if any(parameter.dtype != torch.float32 for parameter in parameters):
            raise TypeError("legacy CDR backbone parameters must remain torch.float32")
        device = parameters[0].device
        if device.type == "meta":
            raise ValueError("legacy CDR backbone cannot execute on the meta device")
        if any(parameter.device != device for parameter in parameters[1:]):
            raise ValueError("legacy CDR backbone parameters must share one device")
        return device

    def _validate_runtime_contract(self, coordinates: Tensor, codes: Tensor) -> None:
        """Validate exact scalar shapes/dtypes before evaluating the network."""

        if not isinstance(coordinates, Tensor) or not isinstance(codes, Tensor):
            raise TypeError("coordinates and codes must be torch.Tensor objects")
        if coordinates.ndim != 2 or coordinates.shape[1] != self.coordinate_width:
            raise ValueError(
                f"coordinates must have shape [n,{self.coordinate_width}], "
                f"got {tuple(coordinates.shape)}"
            )
        expected_codes = (1, self.hidden_layers, self.width)
        if tuple(codes.shape) != expected_codes:
            raise ValueError(f"codes must have shape {expected_codes}, got {tuple(codes.shape)}")
        if coordinates.dtype != torch.float32 or codes.dtype != torch.float32:
            raise TypeError("legacy CDR training and codes require torch.float32")
        backbone_device = self._execution_device_contract()
        if backbone_device != coordinates.device or codes.device != coordinates.device:
            raise ValueError("coordinates, codes, and backbone parameters must share one device")
        _require_finite(coordinates, "coordinates")
        _require_finite(codes, "codes")

    def forward(self, coordinates: Tensor, codes: Tensor) -> Tensor:
        """Predict scalar ``u`` with output shape ``[n_points,1]``."""

        self._validate_runtime_contract(coordinates, codes)
        hidden = torch.tanh(self.input_layer(coordinates))
        for layer_index, (left, right, bias) in enumerate(
            zip(self.left_bases, self.right_bases, self.layer_biases, strict=True)
        ):
            diagonal = codes[0, layer_index]
            # C diag(s) scales the columns of C.  Writing that scaling
            # directly avoids materializing a dense diagonal matrix without
            # changing the recovered factorized layer.
            weight = (left * diagonal.unsqueeze(0)) @ right
            hidden = torch.tanh(hidden @ weight.T + bias)
        prediction = self.output_layer(hidden)
        _require_finite(prediction, "legacy CDR prediction")
        return prediction

    def orthogonality_penalty(self) -> Tensor:
        """Return the recovered **sum** of squared Frobenius deviations.

        The legacy objective is

        ``sum_l ||C_l^T C_l-I||_F^2 + ||R_l R_l^T-I||_F^2``.

        No division by matrix entries, layers, or bases is applied.
        """

        backbone_device = self._execution_device_contract()
        identity = torch.eye(
            self.width,
            dtype=torch.float32,
            device=backbone_device,
        )
        penalty = torch.zeros((), dtype=torch.float32, device=identity.device)
        for left, right in zip(self.left_bases, self.right_bases, strict=True):
            penalty = penalty + (left.T @ left - identity).square().sum()
            penalty = penalty + (right @ right.T - identity).square().sum()
        _require_finite(penalty, "legacy orthogonality penalty")
        return penalty

    def freeze_factor_bases(self) -> None:
        """Apply the recovered lightweight-deployment freeze rule.

        Despite this compatibility method's historical name, both factor bases
        **and coded-layer biases** are frozen. Input/output affine maps remain
        trainable; deployment codes are external parameters and must be handled
        by the caller.
        """

        for parameter in (*self.left_bases, *self.right_bases, *self.layer_biases):
            parameter.requires_grad_(False)


def legacy_cdr_scratch_codes(
    backbone: LegacyCDRBackbone,
    *,
    device: torch.device | str | None = None,
) -> nn.Parameter:
    """Return trainable all-one scratch codes with shape ``[1,L,width]``."""

    if not isinstance(backbone, LegacyCDRBackbone):
        raise TypeError("backbone must be LegacyCDRBackbone")
    backbone_device = backbone.validate_execution_state()
    target_device = backbone_device if device is None else torch.device(device)
    if target_device != backbone_device:
        raise ValueError("scratch codes and backbone parameters must share one device")
    return nn.Parameter(
        torch.ones(
            1,
            backbone.hidden_layers,
            backbone.width,
            dtype=torch.float32,
            device=target_device,
        )
    )


def legacy_cdr_deployment_codes(
    predicted_codes: Tensor,
    backbone: LegacyCDRBackbone,
) -> nn.Parameter:
    """Detach recovered hypernetwork codes and make a trainable leaf parameter.

    Initial hypernetwork codes are required to be nonnegative because the
    descriptor heads use ReLU. Later optimizer updates may cross zero and the
    backbone consumes those optimized values directly.
    """

    if not isinstance(backbone, LegacyCDRBackbone):
        raise TypeError("backbone must be LegacyCDRBackbone")
    if not isinstance(predicted_codes, Tensor):
        raise TypeError("predicted_codes must be a torch.Tensor")
    backbone_device = backbone.validate_execution_state()
    expected = (1, backbone.hidden_layers, backbone.width)
    if tuple(predicted_codes.shape) != expected:
        raise ValueError(f"predicted_codes must have shape {expected}")
    if predicted_codes.dtype != torch.float32:
        raise TypeError("predicted_codes must use torch.float32")
    if predicted_codes.device != backbone_device:
        raise ValueError("predicted_codes and backbone parameters must share one device")
    _require_finite(predicted_codes, "predicted_codes")
    if torch.any(predicted_codes < 0.0).item():
        raise ValueError("initial hypernetwork codes must be nonnegative ReLU-head outputs")
    return nn.Parameter(predicted_codes.detach().clone())


def configure_legacy_cdr_deployment(
    backbone: LegacyCDRBackbone,
    codes: nn.Parameter,
    *,
    mode: LegacyDeploymentMode,
) -> tuple[nn.Parameter, ...]:
    """Set exact full/frozen trainability and return optimizer parameters.

    ``full`` trains codes, input/output affine maps, both bases, and coded-layer
    biases. ``frozen_bases`` trains only codes and input/output affine maps.
    Hypernetwork parameters are intentionally absent from this interface.
    """

    if not isinstance(backbone, LegacyCDRBackbone):
        raise TypeError("backbone must be LegacyCDRBackbone")
    backbone_device = backbone.validate_execution_state()
    if mode not in {"full", "frozen_bases"}:
        raise ValueError("mode must be 'full' or 'frozen_bases'")
    if not isinstance(codes, nn.Parameter) or not codes.is_leaf:
        raise TypeError("codes must be a trainable leaf nn.Parameter")
    expected = (1, backbone.hidden_layers, backbone.width)
    if tuple(codes.shape) != expected:
        raise ValueError(f"codes must have shape {expected}")
    if codes.dtype != torch.float32:
        raise TypeError("codes must use torch.float32")
    if codes.device != backbone_device:
        raise ValueError("codes and backbone parameters must share one device")
    _require_finite(codes, "codes")

    # Validation above is deliberately complete before trainability is mutated.
    for parameter in backbone.parameters():
        parameter.requires_grad_(True)
    codes.requires_grad_(True)
    if mode == "frozen_bases":
        backbone.freeze_factor_bases()
    parameters = (
        codes,
        *(parameter for parameter in backbone.parameters() if parameter.requires_grad),
    )
    if len({id(parameter) for parameter in parameters}) != len(parameters):
        raise RuntimeError("deployment parameter collection contains duplicates")
    return parameters
