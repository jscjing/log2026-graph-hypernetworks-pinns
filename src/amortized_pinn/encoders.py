"""Descriptor encoders that emit per-field, per-layer diagonal PINN codes."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .descriptors import (
    OperatorGraphData,
    TermSetData,
    symmetric_row_normalized_adjacency,
)


def _finite(tensor: Tensor, name: str) -> None:
    if not torch.isfinite(tensor).all().item():
        raise FloatingPointError(f"{name} contains NaN or Inf")


class CodeDecoder(nn.Module):
    """Decode one descriptor state per field into layer-specific nonnegative codes.

    Input shape is ``[n_fields, descriptor_width]``. Output shape is
    ``[n_fields, n_layers, code_width]``.
    """

    def __init__(self, descriptor_width: int, n_layers: int, code_width: int) -> None:
        super().__init__()
        if min(descriptor_width, n_layers, code_width) <= 0:
            raise ValueError("Decoder dimensions must be positive")
        self.n_layers = n_layers
        self.code_width = code_width
        self.layer_decoders = nn.ModuleList(
            nn.Linear(descriptor_width, code_width) for _ in range(n_layers)
        )

    def forward(self, field_states: Tensor) -> Tensor:
        """Return nonnegative layer codes for each target field."""

        if field_states.ndim != 2:
            raise ValueError("field_states must have shape [n_fields,descriptor_width]")
        codes = torch.stack(
            [torch.relu(decoder(field_states)) for decoder in self.layer_decoders], dim=1
        )
        _finite(codes, "decoded codes")
        return codes


class FieldConditionedReadout(nn.Module):
    """Combine a global descriptor with a learned target-field identity.

    Coefficient-vector and term-set encoders concatenate their global descriptor
    with a learned embedding for each target field. The readout adds field
    identity without supplying term-to-field or term-to-residual incidence.
    """

    def __init__(
        self,
        global_width: int,
        max_fields: int,
        hidden_width: int,
        field_embedding_width: int = 8,
    ) -> None:
        super().__init__()
        if min(global_width, max_fields, hidden_width, field_embedding_width) <= 0:
            raise ValueError("Readout dimensions must be positive")
        self.max_fields = max_fields
        self.field_embedding = nn.Embedding(max_fields, field_embedding_width)
        self.network = nn.Sequential(
            nn.Linear(global_width + field_embedding_width, hidden_width),
            nn.GELU(),
            nn.Linear(hidden_width, hidden_width),
            nn.GELU(),
        )

    def forward(self, global_state: Tensor, n_fields: int) -> Tensor:
        """Return one conditioned state per field, shape ``[n_fields,hidden]``."""

        if global_state.ndim != 1:
            raise ValueError("global_state must have shape [global_width]")
        if n_fields <= 0 or n_fields > self.max_fields:
            raise ValueError(f"n_fields={n_fields} exceeds max_fields={self.max_fields}")
        field_ids = torch.arange(n_fields, device=global_state.device)
        repeated = global_state[None, :].expand(n_fields, -1)
        states = self.network(torch.cat((repeated, self.field_embedding(field_ids)), dim=-1))
        _finite(states, "field-conditioned readout")
        return states


class CoefficientVectorEncoder(nn.Module):
    """Encode one fixed-layout coefficient vector into PINN diagonal codes."""

    def __init__(
        self,
        input_width: int,
        hidden_width: int,
        max_fields: int,
        n_layers: int,
        code_width: int,
    ) -> None:
        super().__init__()
        if input_width <= 0:
            raise ValueError("input_width must be positive")
        self.input_width = input_width
        self.global_encoder = nn.Sequential(
            nn.Linear(input_width, hidden_width),
            nn.GELU(),
            nn.Linear(hidden_width, hidden_width),
            nn.GELU(),
        )
        self.field_readout = FieldConditionedReadout(
            hidden_width, max_fields=max_fields, hidden_width=hidden_width
        )
        self.code_decoder = CodeDecoder(hidden_width, n_layers, code_width)

    def forward(self, descriptor: Tensor, n_fields: int) -> Tensor:
        """Return codes with shape ``[n_fields,n_layers,code_width]``."""

        if descriptor.shape != (self.input_width,):
            raise ValueError(
                f"Expected coefficient vector shape {(self.input_width,)}, "
                f"got {tuple(descriptor.shape)}"
            )
        global_state = self.global_encoder(descriptor)
        return self.code_decoder(self.field_readout(global_state, n_fields))


class TermSetEncoder(nn.Module):
    """DeepSets encoder over all additive monomials, without graph incidence."""

    def __init__(
        self,
        term_feature_width: int,
        hidden_width: int,
        max_fields: int,
        n_layers: int,
        code_width: int,
    ) -> None:
        super().__init__()
        if term_feature_width <= 0:
            raise ValueError("term_feature_width must be positive")
        self.term_feature_width = term_feature_width
        self.term_embedder = nn.Sequential(
            nn.Linear(term_feature_width, hidden_width),
            nn.GELU(),
            nn.Linear(hidden_width, hidden_width),
            nn.GELU(),
        )
        self.field_readout = FieldConditionedReadout(
            hidden_width, max_fields=max_fields, hidden_width=hidden_width
        )
        self.code_decoder = CodeDecoder(hidden_width, n_layers, code_width)

    def forward(self, descriptor: TermSetData) -> Tensor:
        """Mean-pool terms and return codes ``[n_fields,n_layers,code_width]``."""

        if descriptor.features.shape[1] != self.term_feature_width:
            raise ValueError("Term feature width does not match encoder")
        term_states = self.term_embedder(descriptor.features)
        global_state = term_states.mean(dim=0)
        _finite(global_state, "term-set pooled state")
        return self.code_decoder(self.field_readout(global_state, descriptor.n_fields))


class OperatorGraphEncoder(nn.Module):
    """Untyped symmetric message-passing encoder for the PDE operator graph."""

    def __init__(
        self,
        node_feature_width: int,
        hidden_width: int,
        n_layers: int,
        code_width: int,
        message_passing_steps: int = 2,
    ) -> None:
        super().__init__()
        if min(node_feature_width, hidden_width, n_layers, code_width) <= 0:
            raise ValueError("Encoder dimensions must be positive")
        if message_passing_steps < 0:
            raise ValueError("message_passing_steps must be non-negative")
        self.node_feature_width = node_feature_width
        self.message_passing_steps = message_passing_steps
        self.node_embedder = nn.Sequential(
            nn.Linear(node_feature_width, hidden_width),
            nn.GELU(),
        )
        self.self_linear = nn.Linear(hidden_width, hidden_width, bias=False)
        self.neighbor_linear = nn.Linear(hidden_width, hidden_width, bias=False)
        self.readout = nn.Sequential(
            nn.Linear(2 * hidden_width, hidden_width),
            nn.GELU(),
            nn.Linear(hidden_width, hidden_width),
            nn.GELU(),
        )
        self.code_decoder = CodeDecoder(hidden_width, n_layers, code_width)

    def forward(self, graph: OperatorGraphData) -> Tensor:
        """Return graph-conditioned codes ``[n_fields,n_layers,code_width]``."""

        if graph.node_features.shape[1] != self.node_feature_width:
            raise ValueError("Graph node feature width does not match encoder")
        states = self.node_embedder(graph.node_features)
        adjacency = symmetric_row_normalized_adjacency(graph)
        for _ in range(self.message_passing_steps):
            neighbors = adjacency @ states
            states = states + torch.nn.functional.gelu(
                self.self_linear(states) + self.neighbor_linear(neighbors)
            )
            _finite(states, "graph message-passing states")
        global_state = states[graph.pooled_node_mask].mean(dim=0)
        field_states = states[graph.field_node_indices]
        repeated_global = global_state[None, :].expand(field_states.shape[0], -1)
        readout_states = self.readout(torch.cat((field_states, repeated_global), dim=-1))
        return self.code_decoder(readout_states)


DescriptorEncoder = CoefficientVectorEncoder | TermSetEncoder | OperatorGraphEncoder
