"""Deterministic construction of matched descriptor-conditioned PINN arms.

The factory accepts either an explicit encoder width or a bounded integer
search against a caller-supplied total parameter count."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal, TypeAlias

import torch
from torch import Tensor, nn

from .backbone import (
    ActivationName,
    BasisInitialization,
    CoordinateEncoding,
    SharedFactorizedPINN,
)
from .descriptors import OperatorGraphData, TermSetData
from .encoders import (
    CoefficientVectorEncoder,
    DescriptorEncoder,
    OperatorGraphEncoder,
    TermSetEncoder,
)

ArmName = Literal["vector", "set", "graph"]
DescriptorInput: TypeAlias = Tensor | TermSetData | OperatorGraphData

_SUPPORTED_ARMS = frozenset({"vector", "set", "graph"})
_FIELD_EMBEDDING_WIDTH = 8
_DEFAULT_ENCODER_WIDTH_BOUNDS = (1, 2048)


def _require_integer(value: object, name: str, *, minimum: int) -> int:
    """Return a validated integer while rejecting booleans explicitly."""

    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        qualifier = "non-negative" if minimum == 0 else f">= {minimum}"
        raise ValueError(f"{name} must be an integer {qualifier}")
    return value


@dataclass(frozen=True, slots=True)
class ArmConfig:
    """Complete architecture and initialization configuration for one arm.

    Parameters
    ----------
    arm:
        Descriptor family: ``"vector"``, ``"set"``, or ``"graph"``.
    seed:
        Non-negative PyTorch construction seed.  The factory applies it before
        constructing either the backbone or encoder.
    descriptor_feature_width:
        Vector length, term-feature width, or graph-node-feature width,
        depending on ``arm``.
    max_fields:
        Maximum number of output fields supported by the shared backbone.
    n_coordinates:
        Number of coordinate columns expected by the coordinate encoding.
    backbone_width:
        Width of every shared square factor basis and emitted code vector.
    hidden_layers:
        Number of coded factorized hidden layers.
    encoder_hidden_width:
        Explicit encoder width.  Supply exactly one of this field and
        ``target_total_parameters``.
    target_total_parameters:
        Desired backbone-plus-encoder parameter count.  When supplied, the
        factory searches every integer width in ``encoder_width_bounds``.
    max_parameter_error:
        Optional maximum absolute difference from the target parameter count.
        A failed tolerance raises :class:`ParameterMatchError` rather than
        silently accepting a poor match.
    encoder_width_bounds:
        Inclusive integer search bounds for the encoder width.
    periodic_axes:
        Zero-based coordinate axes encoded only with Fourier features.
    coordinate_frequencies:
        Positive dimensionless Fourier frequencies for periodic axes.
    activation:
        Hidden activation of the shared PINN backbone.
    basis_initialization:
        Explicit initialization rule for the shared factor bases.
    message_passing_steps:
        Number of graph message-passing rounds.  It is meaningful only for the
        graph arm; non-graph arms must leave it at the documented value two.
    """

    arm: ArmName
    seed: int
    descriptor_feature_width: int
    max_fields: int
    n_coordinates: int
    backbone_width: int
    hidden_layers: int
    encoder_hidden_width: int | None = None
    target_total_parameters: int | None = None
    max_parameter_error: int | None = None
    encoder_width_bounds: tuple[int, int] = _DEFAULT_ENCODER_WIDTH_BOUNDS
    periodic_axes: tuple[int, ...] = ()
    coordinate_frequencies: tuple[float, ...] = (1.0,)
    activation: ActivationName = "gelu"
    basis_initialization: BasisInitialization = "orthogonal"
    message_passing_steps: int = 2

    def __post_init__(self) -> None:
        if self.arm not in _SUPPORTED_ARMS:
            raise ValueError(f"arm must be one of {sorted(_SUPPORTED_ARMS)}, got {self.arm!r}")
        _require_integer(self.seed, "seed", minimum=0)
        for name in (
            "descriptor_feature_width",
            "max_fields",
            "n_coordinates",
            "backbone_width",
            "hidden_layers",
        ):
            _require_integer(getattr(self, name), name, minimum=1)

        has_width = self.encoder_hidden_width is not None
        has_target = self.target_total_parameters is not None
        if has_width == has_target:
            raise ValueError(
                "Supply exactly one of encoder_hidden_width and target_total_parameters"
            )
        if self.encoder_hidden_width is not None:
            _require_integer(self.encoder_hidden_width, "encoder_hidden_width", minimum=1)
        if self.target_total_parameters is not None:
            _require_integer(self.target_total_parameters, "target_total_parameters", minimum=1)
        if self.max_parameter_error is not None:
            _require_integer(self.max_parameter_error, "max_parameter_error", minimum=0)
            if self.target_total_parameters is None:
                raise ValueError("max_parameter_error is valid only with target_total_parameters")

        if not isinstance(self.encoder_width_bounds, tuple) or len(self.encoder_width_bounds) != 2:
            raise ValueError("encoder_width_bounds must be a (minimum, maximum) tuple")
        lower = _require_integer(self.encoder_width_bounds[0], "encoder_width_bounds[0]", minimum=1)
        upper = _require_integer(self.encoder_width_bounds[1], "encoder_width_bounds[1]", minimum=1)
        if lower > upper:
            raise ValueError("encoder_width_bounds minimum cannot exceed maximum")

        if not isinstance(self.periodic_axes, tuple):
            raise ValueError("periodic_axes must be a tuple of coordinate indices")
        axes = tuple(
            _require_integer(axis, f"periodic_axes[{index}]", minimum=0)
            for index, axis in enumerate(self.periodic_axes)
        )
        if len(set(axes)) != len(axes) or any(axis >= self.n_coordinates for axis in axes):
            raise ValueError("periodic_axes must be unique and within n_coordinates")

        if not isinstance(self.coordinate_frequencies, tuple) or not self.coordinate_frequencies:
            raise ValueError("coordinate_frequencies must be a non-empty tuple")
        for index, frequency in enumerate(self.coordinate_frequencies):
            if (
                isinstance(frequency, bool)
                or not isinstance(frequency, int | float)
                or not isfinite(float(frequency))
                or frequency <= 0.0
            ):
                raise ValueError(f"coordinate_frequencies[{index}] must be finite and positive")

        if self.activation not in {"gelu", "tanh"}:
            raise ValueError(f"Unsupported backbone activation {self.activation!r}")
        if self.basis_initialization not in {"orthogonal", "uniform_scaled"}:
            raise ValueError(f"Unsupported basis_initialization {self.basis_initialization!r}")
        _require_integer(self.message_passing_steps, "message_passing_steps", minimum=0)
        if self.arm != "graph" and self.message_passing_steps != 2:
            raise ValueError("message_passing_steps is configurable only for the graph arm")


@dataclass(frozen=True, slots=True)
class ParameterReport:
    """Exact scalar-parameter counts and optional target-matching error."""

    arm: ArmName
    encoder_hidden_width: int
    backbone_parameters: int
    encoder_parameters: int
    total_parameters: int
    trainable_parameters: int
    target_total_parameters: int | None
    signed_error: int | None
    absolute_error: int | None
    relative_error: float | None


class ParameterMatchError(ValueError):
    """Raised when the closest searched encoder width misses its tolerance."""


def count_parameters(module: nn.Module, *, trainable_only: bool = False) -> int:
    """Count scalar parameters in ``module``.

    Parameters
    ----------
    module:
        PyTorch module whose registered parameters are counted once.
    trainable_only:
        If true, exclude parameters with ``requires_grad=False``.

    Returns
    -------
    int
        Number of scalar parameter elements.
    """

    if not isinstance(module, nn.Module):
        raise TypeError("module must be a torch.nn.Module")
    return sum(
        parameter.numel()
        for parameter in module.parameters()
        if not trainable_only or parameter.requires_grad
    )


def _coordinate_output_width(config: ArmConfig) -> int:
    return (config.n_coordinates - len(config.periodic_axes)) + 2 * len(config.periodic_axes) * len(
        config.coordinate_frequencies
    )


def _backbone_parameter_count(config: ArmConfig) -> int:
    width = config.backbone_width
    input_output = config.max_fields * (
        _coordinate_output_width(config) * width + width + width + 1
    )
    bases = 2 * config.hidden_layers * width * width
    return input_output + bases


def _encoder_parameter_count(config: ArmConfig, hidden_width: int) -> int:
    """Return the exact encoder count for the current encoder implementations."""

    features = config.descriptor_feature_width
    code_width = config.backbone_width
    n_layers = config.hidden_layers
    if config.arm in {"vector", "set"}:
        global_encoder = features * hidden_width + hidden_width
        global_encoder += hidden_width * hidden_width + hidden_width
        field_embedding = config.max_fields * _FIELD_EMBEDDING_WIDTH
        field_readout = (
            (hidden_width + _FIELD_EMBEDDING_WIDTH) * hidden_width
            + hidden_width
            + hidden_width * hidden_width
            + hidden_width
        )
        decoder = n_layers * (hidden_width * code_width + code_width)
        return global_encoder + field_embedding + field_readout + decoder

    node_embedder = features * hidden_width + hidden_width
    message_layers = 2 * hidden_width * hidden_width
    readout = 2 * hidden_width * hidden_width + hidden_width
    readout += hidden_width * hidden_width + hidden_width
    decoder = n_layers * (hidden_width * code_width + code_width)
    return node_embedder + message_layers + readout + decoder


def _select_encoder_width(config: ArmConfig) -> tuple[int, int, int | None]:
    """Return ``(width, estimated_total, signed_target_error)``."""

    backbone_count = _backbone_parameter_count(config)
    if config.encoder_hidden_width is not None:
        width = config.encoder_hidden_width
        total = backbone_count + _encoder_parameter_count(config, width)
        return width, total, None

    target = config.target_total_parameters
    if target is None:  # Defensive guard; ArmConfig already excludes this state.
        raise RuntimeError("Validated target_total_parameters unexpectedly missing")
    lower, upper = config.encoder_width_bounds
    candidates = (
        (
            abs(backbone_count + _encoder_parameter_count(config, width) - target),
            width,
            backbone_count + _encoder_parameter_count(config, width),
        )
        for width in range(lower, upper + 1)
    )
    _absolute_error, width, total = min(candidates, key=lambda item: (item[0], item[1]))
    signed_error = total - target
    if config.max_parameter_error is not None and abs(signed_error) > config.max_parameter_error:
        raise ParameterMatchError(
            "Closest encoder width misses parameter tolerance: "
            f"arm={config.arm}, width={width}, target={target}, achieved={total}, "
            f"absolute_error={abs(signed_error)}, tolerance={config.max_parameter_error}"
        )
    return width, total, signed_error


def _make_encoder(config: ArmConfig, hidden_width: int) -> DescriptorEncoder:
    common = {
        "hidden_width": hidden_width,
        "n_layers": config.hidden_layers,
        "code_width": config.backbone_width,
    }
    if config.arm == "vector":
        return CoefficientVectorEncoder(
            input_width=config.descriptor_feature_width,
            max_fields=config.max_fields,
            **common,
        )
    if config.arm == "set":
        return TermSetEncoder(
            term_feature_width=config.descriptor_feature_width,
            max_fields=config.max_fields,
            **common,
        )
    return OperatorGraphEncoder(
        node_feature_width=config.descriptor_feature_width,
        message_passing_steps=config.message_passing_steps,
        **common,
    )


class DescriptorArmModel(nn.Module):
    """Fresh backbone/encoder pair with one descriptor-to-code contract.

    Calling the module as ``arm(descriptor, n_fields=k)`` returns a finite tensor
    with shape ``[k, config.hidden_layers, config.backbone_width]`` for every arm.
    The concrete ``backbone`` and ``encoder`` remain public so existing training
    functions can optimize them directly.
    """

    def __init__(
        self,
        config: ArmConfig,
        backbone: SharedFactorizedPINN,
        encoder: DescriptorEncoder,
        parameter_report: ParameterReport,
    ) -> None:
        super().__init__()
        self.config = config
        self.backbone = backbone
        self.encoder = encoder
        self.parameter_report = parameter_report

    def forward(self, descriptor: DescriptorInput, n_fields: int) -> Tensor:
        """Encode one descriptor into per-field, per-layer diagonal codes.

        Parameters
        ----------
        descriptor:
            Tensor ``[descriptor_feature_width]`` for the vector arm,
            :class:`TermSetData` for the set arm, or :class:`OperatorGraphData`
            for the graph arm.
        n_fields:
            Positive field count.  For set and graph inputs it must agree with
            the field count embedded in the descriptor.
        """

        n_fields = _require_integer(n_fields, "n_fields", minimum=1)
        if n_fields > self.config.max_fields:
            raise ValueError(
                f"n_fields={n_fields} exceeds configured max_fields={self.config.max_fields}"
            )

        if self.config.arm == "vector":
            if not isinstance(descriptor, Tensor):
                raise TypeError("vector arm requires a torch.Tensor descriptor")
            if not descriptor.is_floating_point():
                raise TypeError("vector descriptor must use a floating dtype")
            if not torch.isfinite(descriptor).all().item():
                raise FloatingPointError("vector descriptor contains NaN or Inf")
            if not isinstance(self.encoder, CoefficientVectorEncoder):
                raise RuntimeError("vector arm contains an incompatible encoder")
            codes = self.encoder(descriptor, n_fields)
        elif self.config.arm == "set":
            if not isinstance(descriptor, TermSetData):
                raise TypeError("set arm requires a TermSetData descriptor")
            if descriptor.n_fields != n_fields:
                raise ValueError(
                    f"Term-set descriptor has {descriptor.n_fields} fields, got n_fields={n_fields}"
                )
            if not isinstance(self.encoder, TermSetEncoder):
                raise RuntimeError("set arm contains an incompatible encoder")
            codes = self.encoder(descriptor)
        else:
            if not isinstance(descriptor, OperatorGraphData):
                raise TypeError("graph arm requires an OperatorGraphData descriptor")
            graph_fields = int(descriptor.field_node_indices.numel())
            if graph_fields != n_fields:
                raise ValueError(
                    f"Graph descriptor has {graph_fields} fields, got n_fields={n_fields}"
                )
            if not isinstance(self.encoder, OperatorGraphEncoder):
                raise RuntimeError("graph arm contains an incompatible encoder")
            codes = self.encoder(descriptor)

        expected_shape = (
            n_fields,
            self.config.hidden_layers,
            self.config.backbone_width,
        )
        if codes.shape != expected_shape:
            raise RuntimeError(
                f"Encoder violated unified output contract: expected {expected_shape}, "
                f"got {tuple(codes.shape)}"
            )
        if not torch.isfinite(codes).all().item():
            raise FloatingPointError("encoded codes contain NaN or Inf")
        return codes


def build_model_arm(
    config: ArmConfig,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> DescriptorArmModel:
    """Construct a new deterministic descriptor arm and exact parameter report.

    The global PyTorch seed is reset before *either* model component is created.
    Every call constructs new modules; no parameters or buffers are cached or
    shared across seeds.  Search calculations use closed-form counts and consume
    no random numbers.

    Parameters
    ----------
    config:
        Validated arm architecture, seed, and explicit-width or target-count mode.
    device:
        Device receiving the newly constructed modules after CPU initialization.
    dtype:
        Floating dtype for all module parameters and buffers.

    Returns
    -------
    DescriptorArmModel
        Fresh backbone/encoder modules with a unified code output contract and
        an attached :class:`ParameterReport`.
    """

    if not isinstance(config, ArmConfig):
        raise TypeError("config must be an ArmConfig")
    if not isinstance(dtype, torch.dtype) or not torch.empty((), dtype=dtype).is_floating_point():
        raise TypeError("dtype must be a floating torch.dtype")
    resolved_device = torch.device(device)
    hidden_width, estimated_total, signed_error = _select_encoder_width(config)

    # This call must precede both constructors.  Repeating the factory with the
    # same config therefore reproduces state while still returning fresh objects.
    torch.manual_seed(config.seed)
    coordinate_encoding = CoordinateEncoding(
        config.n_coordinates,
        periodic_axes=config.periodic_axes,
        frequencies=config.coordinate_frequencies,
    )
    backbone = SharedFactorizedPINN(
        coordinate_encoding,
        max_fields=config.max_fields,
        width=config.backbone_width,
        hidden_layers=config.hidden_layers,
        activation=config.activation,
        basis_initialization=config.basis_initialization,
    )
    encoder = _make_encoder(config, hidden_width)
    backbone = backbone.to(device=resolved_device, dtype=dtype)
    encoder = encoder.to(device=resolved_device, dtype=dtype)

    backbone_parameters = count_parameters(backbone)
    encoder_parameters = count_parameters(encoder)
    actual_total = backbone_parameters + encoder_parameters
    if actual_total != estimated_total:
        raise RuntimeError(
            "Parameter-count formula is out of sync with model implementation: "
            f"estimated={estimated_total}, actual={actual_total}"
        )
    trainable = count_parameters(backbone, trainable_only=True) + count_parameters(
        encoder, trainable_only=True
    )
    target = config.target_total_parameters
    if target is None:
        absolute_error = None
        relative_error = None
    else:
        if signed_error != actual_total - target:
            raise RuntimeError("Parameter target error is internally inconsistent")
        absolute_error = abs(actual_total - target)
        relative_error = absolute_error / target
    report = ParameterReport(
        arm=config.arm,
        encoder_hidden_width=hidden_width,
        backbone_parameters=backbone_parameters,
        encoder_parameters=encoder_parameters,
        total_parameters=actual_total,
        trainable_parameters=trainable,
        target_total_parameters=target,
        signed_error=signed_error,
        absolute_error=absolute_error,
        relative_error=relative_error,
    )
    return DescriptorArmModel(config, backbone, encoder, report)
