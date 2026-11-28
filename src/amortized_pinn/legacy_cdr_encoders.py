"""Coefficient-vector, term-set, and graph encoders for scalar CDR.

All three encoders emit one scalar-field code tensor with shape ``[1, 3, 256]``.
ReLU is applied by the three output heads; the backbone consumes those codes
directly."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, cast

import torch
from torch import Tensor, nn

from .legacy_cdr_backbone import LEGACY_CDR_BACKBONE_PARAMETERS
from .legacy_cdr_descriptors import (
    LEGACY_CDR_GRAPH_FEATURE_WIDTH,
    LEGACY_CDR_TERM_FEATURE_WIDTH,
    LEGACY_CDR_VECTOR_WIDTH,
    LegacyCDRGraphData,
    LegacyCDRTermSetData,
    legacy_cdr_symmetric_row_normalized_adjacency,
)

LegacyCDRArm = Literal["vector", "set", "graph"]

LEGACY_CDR_CODE_LAYERS = 3
LEGACY_CDR_CODE_WIDTH = 256
LEGACY_CDR_CODE_OUTPUT_WIDTH = LEGACY_CDR_CODE_LAYERS * LEGACY_CDR_CODE_WIDTH


@dataclass(frozen=True, slots=True)
class LegacyCDREncoderLedger:
    """Exact submitted architecture and scalar-parameter count for one arm."""

    arm: LegacyCDRArm
    input_width: int
    hidden_width: int
    output_width: int
    registered_parameters: int
    forward_active_parameters: int
    allocated_unused_parameters: int
    arm_total_parameters: int
    affine_inventory: tuple[str, ...]
    artifact_equivalence_recovered: bool = True

    def __post_init__(self) -> None:
        if self.registered_parameters != (
            self.forward_active_parameters + self.allocated_unused_parameters
        ):
            raise ValueError("registered encoder count must equal active plus unused")
        if self.arm_total_parameters != (
            LEGACY_CDR_BACKBONE_PARAMETERS + self.registered_parameters
        ):
            raise ValueError("arm total must equal recovered backbone plus encoder")
        if not self.artifact_equivalence_recovered:
            raise ValueError("recovered submitted encoder ledger must be artifact-equivalent")


class LegacyCDRParameterMismatchError(ValueError):
    """Raised when a module violates the recovered scalar count."""


class LegacyCDRExactEncoderUnavailableError(NotImplementedError):
    """Deprecated exception retained for imports from the earlier compatibility API."""


def _validate_arm(arm: str) -> LegacyCDRArm:
    """Return a validated legacy arm name."""

    if arm not in {"vector", "set", "graph"}:
        raise ValueError("arm must be one of ['graph', 'set', 'vector']")
    return cast(LegacyCDRArm, arm)


def _positive_width(value: int, name: str) -> int:
    """Validate a positive non-boolean width."""

    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _finite(value: Tensor, name: str) -> None:
    """Reject non-finite activations at descriptor boundaries."""

    if not torch.isfinite(value).all().item():
        raise FloatingPointError(f"{name} contains NaN or Inf")


class _ThreeCodeHeads(nn.Module):
    """Three distinct biased ReLU heads, one per coded backbone layer."""

    def __init__(
        self,
        hidden_width: int,
        *,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.heads = nn.ModuleList(
            nn.Linear(
                hidden_width,
                LEGACY_CDR_CODE_WIDTH,
                device=device,
                dtype=torch.float32,
            )
            for _ in range(LEGACY_CDR_CODE_LAYERS)
        )

    def forward(self, state: Tensor) -> Tensor:
        """Return codes with shape ``[1,3,256]`` from one hidden state."""

        if state.ndim != 1:
            raise ValueError("encoder state must have shape [hidden_width]")
        codes = torch.stack([torch.relu(head(state)) for head in self.heads], dim=0).unsqueeze(0)
        _finite(codes, "legacy CDR codes")
        return codes


class LegacyCDRVectorEncoder(nn.Module):
    """Submitted ``3 -> H -> H -> H`` tanh coefficient encoder."""

    def __init__(
        self,
        hidden_width: int = 390,
        *,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.hidden_width = _positive_width(hidden_width, "hidden_width")
        self.input_layer = nn.Linear(
            LEGACY_CDR_VECTOR_WIDTH,
            self.hidden_width,
            device=device,
            dtype=torch.float32,
        )
        self.hidden_layers = nn.ModuleList(
            nn.Linear(
                self.hidden_width,
                self.hidden_width,
                device=device,
                dtype=torch.float32,
            )
            for _ in range(2)
        )
        self.code_heads = _ThreeCodeHeads(self.hidden_width, device=device)
        self.artifact_equivalence_recovered = True

    def forward(self, descriptor: Tensor) -> Tensor:
        """Encode a standardized no-mask vector of shape ``[3]``."""

        if not isinstance(descriptor, Tensor):
            raise TypeError("descriptor must be a torch.Tensor")
        if descriptor.shape != (LEGACY_CDR_VECTOR_WIDTH,):
            raise ValueError("legacy CDR vector descriptor must have shape [3]")
        _finite(descriptor, "legacy CDR vector descriptor")
        state = torch.tanh(self.input_layer(descriptor))
        for layer in self.hidden_layers:
            state = torch.tanh(layer(state))
        return self.code_heads(state)


class LegacyCDRSetEncoder(nn.Module):
    """Submitted five-feature DeepSets encoder with equation-wise mean pooling."""

    def __init__(
        self,
        hidden_width: int = 338,
        *,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.hidden_width = _positive_width(hidden_width, "hidden_width")
        self.element_input = nn.Linear(
            LEGACY_CDR_TERM_FEATURE_WIDTH,
            self.hidden_width,
            device=device,
            dtype=torch.float32,
        )
        self.element_hidden = nn.Linear(
            self.hidden_width,
            self.hidden_width,
            device=device,
            dtype=torch.float32,
        )
        self.post_pool = nn.ModuleList(
            nn.Linear(
                self.hidden_width,
                self.hidden_width,
                device=device,
                dtype=torch.float32,
            )
            for _ in range(2)
        )
        self.code_heads = _ThreeCodeHeads(self.hidden_width, device=device)
        self.artifact_equivalence_recovered = True

    def forward(self, descriptor: LegacyCDRTermSetData) -> Tensor:
        """Mean-pool term states and emit one scalar-field code set."""

        if not isinstance(descriptor, LegacyCDRTermSetData):
            raise TypeError("descriptor must be LegacyCDRTermSetData")
        states = torch.nn.functional.gelu(self.element_input(descriptor.features))
        states = torch.nn.functional.gelu(self.element_hidden(states))
        state = states.mean(dim=0)
        for layer in self.post_pool:
            state = torch.nn.functional.gelu(layer(state))
        return self.code_heads(state)


class LegacyCDRGraphEncoder(nn.Module):
    """Submitted two-round residual GNN with all-hop jumping knowledge."""

    def __init__(
        self,
        hidden_width: int = 219,
        *,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.hidden_width = _positive_width(hidden_width, "hidden_width")
        factory_kwargs = {"device": device, "dtype": torch.float32}
        self.node_embedder = nn.Linear(
            LEGACY_CDR_GRAPH_FEATURE_WIDTH,
            self.hidden_width,
            **factory_kwargs,
        )
        self.self_linears = nn.ModuleList(
            nn.Linear(self.hidden_width, self.hidden_width, **factory_kwargs) for _ in range(2)
        )
        self.neighbor_linears = nn.ModuleList(
            nn.Linear(self.hidden_width, self.hidden_width, **factory_kwargs) for _ in range(2)
        )
        self.jumping_projection = nn.Linear(
            3 * self.hidden_width,
            self.hidden_width,
            **factory_kwargs,
        )
        # Registered in the submitted module but inactive under mean readout.
        self.attention_readout = nn.Linear(self.hidden_width, 1, **factory_kwargs)
        self.post_pool = nn.ModuleList(
            nn.Linear(self.hidden_width, self.hidden_width, **factory_kwargs) for _ in range(2)
        )
        self.code_heads = _ThreeCodeHeads(self.hidden_width, device=device)
        self.artifact_equivalence_recovered = True

    def forward(self, descriptor: LegacyCDRGraphData) -> Tensor:
        """Encode one recovered 22-feature operator graph."""

        if not isinstance(descriptor, LegacyCDRGraphData):
            raise TypeError("descriptor must be LegacyCDRGraphData")
        adjacency = legacy_cdr_symmetric_row_normalized_adjacency(descriptor)
        state = torch.nn.functional.gelu(self.node_embedder(descriptor.node_features))
        hop_states = [state]
        for self_linear, neighbor_linear in zip(
            self.self_linears, self.neighbor_linears, strict=True
        ):
            message = torch.nn.functional.gelu(
                self_linear(state) + neighbor_linear(adjacency @ state)
            )
            state = state + message
            hop_states.append(state)
        state = self.jumping_projection(torch.cat(hop_states, dim=-1))
        pooled = state[descriptor.pooled_node_mask].mean(dim=0)
        for layer in self.post_pool:
            pooled = torch.nn.functional.gelu(layer(pooled))
        return self.code_heads(pooled)


def legacy_cdr_vector_encoder_count(*, hidden_width: int = 390) -> int:
    """Return the exact submitted vector-encoder parameter count."""

    hidden_width = _positive_width(hidden_width, "hidden_width")
    output_width = LEGACY_CDR_CODE_OUTPUT_WIDTH
    return 2 * hidden_width**2 + (3 + 3 + output_width) * hidden_width + output_width


def legacy_cdr_set_encoder_count(*, hidden_width: int = 338) -> int:
    """Return the exact submitted term-set encoder parameter count."""

    hidden_width = _positive_width(hidden_width, "hidden_width")
    output_width = LEGACY_CDR_CODE_OUTPUT_WIDTH
    return 3 * hidden_width**2 + (5 + 4 + output_width) * hidden_width + output_width


def legacy_cdr_graph_encoder_count(
    *,
    hidden_width: int = 219,
    include_unused_attention: bool = True,
) -> int:
    """Return the exact submitted graph-encoder registered parameter count."""

    hidden_width = _positive_width(hidden_width, "hidden_width")
    output_width = LEGACY_CDR_CODE_OUTPUT_WIDTH
    active = 9 * hidden_width**2 + (22 + output_width + 8) * hidden_width + output_width
    unused = hidden_width + 1 if include_unused_attention else 0
    return active + unused


def legacy_cdr_encoder_ledger(arm: LegacyCDRArm) -> LegacyCDREncoderLedger:
    """Return the recovered architecture/count ledger for ``arm``."""

    arm = _validate_arm(arm)
    if arm == "vector":
        registered = legacy_cdr_vector_encoder_count()
        return LegacyCDREncoderLedger(
            arm=arm,
            input_width=3,
            hidden_width=390,
            output_width=768,
            registered_parameters=registered,
            forward_active_parameters=registered,
            allocated_unused_parameters=0,
            arm_total_parameters=1_001_837,
            affine_inventory=("3->390", "390->390 x2", "390->256 heads x3"),
        )
    if arm == "set":
        registered = legacy_cdr_set_encoder_count()
        return LegacyCDREncoderLedger(
            arm=arm,
            input_width=5,
            hidden_width=338,
            output_width=768,
            registered_parameters=registered,
            forward_active_parameters=registered,
            allocated_unused_parameters=0,
            arm_total_parameters=1_001_135,
            affine_inventory=(
                "5->338",
                "338->338 element",
                "338->338 post-pool x2",
                "338->256 heads x3",
            ),
        )

    registered = legacy_cdr_graph_encoder_count()
    unused = 220
    return LegacyCDREncoderLedger(
        arm=arm,
        input_width=22,
        hidden_width=219,
        output_width=768,
        registered_parameters=registered,
        forward_active_parameters=registered - unused,
        allocated_unused_parameters=unused,
        arm_total_parameters=1_002_408,
        affine_inventory=(
            "22->219",
            "219->219 self/neighbour x2 rounds",
            "657->219 jumping knowledge",
            "219->219 post-pool x2",
            "219->256 heads x3",
            "219->1 allocated-unused attention",
        ),
    )


def validate_legacy_cdr_encoder_parameter_inventory(
    module: nn.Module,
    arm: LegacyCDRArm,
) -> LegacyCDREncoderLedger:
    """Validate a module's registered scalar count against the recovered ledger."""

    if not isinstance(module, nn.Module):
        raise TypeError("module must be torch.nn.Module")
    ledger = legacy_cdr_encoder_ledger(arm)
    observed = sum(parameter.numel() for parameter in module.parameters())
    if observed != ledger.registered_parameters:
        raise LegacyCDRParameterMismatchError(
            f"legacy {arm} encoder requires {ledger.registered_parameters} registered "
            f"parameters, observed {observed}"
        )
    return ledger


def build_submitted_exact_legacy_cdr_encoder(
    arm: LegacyCDRArm,
    *,
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Construct one recovered submitted encoder in float32."""

    selected = _validate_arm(arm)
    encoder: nn.Module
    if selected == "vector":
        encoder = LegacyCDRVectorEncoder(device=device)
    elif selected == "set":
        encoder = LegacyCDRSetEncoder(device=device)
    else:
        encoder = LegacyCDRGraphEncoder(device=device)
    validate_legacy_cdr_encoder_parameter_inventory(encoder, selected)
    return encoder
