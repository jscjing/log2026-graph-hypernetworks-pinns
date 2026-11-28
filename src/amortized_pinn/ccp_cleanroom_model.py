"""Fixed-structure CCP models, descriptors, and physics loss.

Raw nondimensional coordinates have shape ``[n_points, 2]`` in ``(xi, tau)``
order, and field arrays use ``(N, Phi)`` order. Every arm uses the periodic
coordinate map ``[xi, sin(2*pi*tau), cos(2*pi*tau)]``.

The descriptors are a 17-slot coefficient vector, a five-feature term set
grouped by residual equation, and a 22-feature operator graph. The width-96
backbone uses a shared factorized architecture with per-field input/output
layers and an exact hard boundary ansatz."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, log10
from typing import Literal, Protocol, TypeAlias, cast

import torch
from torch import Tensor, nn

from .ccp_cleanroom_protocols import (
    CCP_SOURCE_ZONES,
    ccp_source_indicator_torch,
    ccp_source_torch,
)

CCPArm = Literal["vector", "set", "graph_m0", "graph_m2", "scratch"]
CCPPhase = Literal["meta", "deploy"]
CCPNodeKind = Literal["field", "derivative", "term", "root", "global"]

CCP_FIELD_NAMES = ("N", "Phi")
CCP_COORDINATE_NAMES = ("xi", "tau")
CCP_BACKBONE_WIDTH = 96
CCP_CODED_LAYERS = 3
CCP_COORDINATE_FEATURE_WIDTH = 3
CCP_GRAPH_FEATURE_WIDTH = 22
CCP_GRAPH_HIDDEN_WIDTH = 96
CCP_VECTOR_HIDDEN_WIDTH = 154
CCP_SET_HIDDEN_WIDTH = 135
CCP_CONTINUITY_WEIGHT = 0.003
CCP_POISSON_WEIGHT = 0.997
CCP_ORTHOGONALITY_WEIGHT = 1.0e-4
CCP_VECTOR_SLOTS = (
    "a",
    "D",
    "r",
    "c_p",
    "d_aD",
    "d_amu",
    "d_kap",
    "a_D",
    "a_mu",
    "beta",
    "S",
    "cD",
    "cC",
    "cVW",
    "cWV",
    "cDE",
    "cDW",
)
CCP_VECTOR_ACTIVE_INDICES = {
    "a_D": CCP_VECTOR_SLOTS.index("a_D"),
    "a_mu": CCP_VECTOR_SLOTS.index("a_mu"),
    "beta": CCP_VECTOR_SLOTS.index("beta"),
    "S": CCP_VECTOR_SLOTS.index("S"),
}

CCP_GRAPH_KIND_SLICE = slice(0, 5)
CCP_GRAPH_FIELD_SLICE = slice(5, 13)
CCP_GRAPH_DERIVATIVE_SLICE = slice(13, 16)
CCP_GRAPH_TERM_SLICE = slice(16, 22)
CCP_EDGE_ROLE_TO_INDEX = {"differentiate": 0, "factor": 1, "add": 2}


class CCPCoefficientsLike(Protocol):
    """Structural protocol for nondimensional CCP coefficient objects."""

    diffusion: float
    mobility: float
    poisson_coupling: float
    source_rate: float


def _require_float32(tensor: Tensor, name: str) -> None:
    if tensor.dtype != torch.float32:
        raise TypeError(f"{name} must use torch.float32")


def _require_finite_tensor(tensor: Tensor, name: str) -> None:
    if not torch.isfinite(tensor).all().item():
        raise FloatingPointError(f"{name} contains NaN or Inf")


def _module_execution_device(module: nn.Module, name: str) -> torch.device:
    """Validate one executable module's dtype, finiteness, and co-location."""

    parameters = tuple(module.parameters())
    if not parameters:
        raise RuntimeError(f"{name} unexpectedly has no parameters")
    if any(parameter.dtype != torch.float32 for parameter in parameters):
        raise TypeError(f"{name} parameters must remain torch.float32")
    devices = {parameter.device for parameter in parameters}
    if len(devices) != 1:
        raise ValueError(f"{name} parameters must share one device")
    device = next(iter(devices))
    if device.type == "meta":
        raise ValueError(f"{name} cannot execute on the meta device")
    for parameter_name, parameter in module.named_parameters():
        _require_finite_tensor(parameter, f"{name} parameter {parameter_name}")
    return device


def _require_positive_coefficients(
    coefficients: CCPCoefficientsLike,
) -> tuple[float, float, float, float]:
    values = (
        float(coefficients.diffusion),
        float(coefficients.mobility),
        float(coefficients.poisson_coupling),
        float(coefficients.source_rate),
    )
    for name, value in zip(
        ("diffusion", "mobility", "poisson_coupling", "source_rate"),
        values,
        strict=True,
    ):
        if not isfinite(value) or value <= 0.0:
            raise ValueError(f"CCP coefficient {name} must be finite and positive")
    return values


def _validate_coordinates(coordinates: Tensor, *, require_grad: bool = False) -> None:
    if not isinstance(coordinates, Tensor):
        raise TypeError("coordinates must be a torch.Tensor")
    if coordinates.ndim != 2 or coordinates.shape[1] != 2 or coordinates.shape[0] == 0:
        raise ValueError("coordinates must have shape [n_points,2] in (xi,tau) order")
    _require_float32(coordinates, "coordinates")
    _require_finite_tensor(coordinates, "coordinates")
    if require_grad and not coordinates.requires_grad:
        raise ValueError("coordinates.requires_grad must be True for CCP residuals")


def ccp_coordinate_features(coordinates: Tensor) -> Tensor:
    """Return ``[xi, sin(2*pi*tau), cos(2*pi*tau)]`` with shape ``[n,3]``."""

    _validate_coordinates(coordinates)
    xi = coordinates[:, 0:1]
    tau = coordinates[:, 1:2]
    phase = 2.0 * torch.pi * tau
    features = torch.cat((xi, torch.sin(phase), torch.cos(phase)), dim=1)
    _require_finite_tensor(features, "CCP coordinate features")
    return features


def ccp_hard_ansatz(raw_predictions: Tensor, coordinates: Tensor) -> Tensor:
    """Apply the exact spatial-boundary and positivity transform.

    ``raw_predictions`` has shape ``[n,2]`` in ``(raw_N, raw_Phi)`` order.
    The returned nondimensional fields are

    ``N = xi(1-xi) exp(raw_N)`` and
    ``Phi = xi sin(2*pi*tau) + xi(1-xi) raw_Phi``.
    """

    _validate_coordinates(coordinates)
    if not isinstance(raw_predictions, Tensor):
        raise TypeError("raw_predictions must be a torch.Tensor")
    if raw_predictions.shape != (coordinates.shape[0], 2):
        raise ValueError("raw_predictions must have shape [n_points,2]")
    _require_float32(raw_predictions, "raw_predictions")
    if raw_predictions.device != coordinates.device:
        raise ValueError("raw_predictions and coordinates must share one device")
    _require_finite_tensor(raw_predictions, "raw_predictions")
    xi = coordinates[:, 0:1]
    envelope = xi * (1.0 - xi)
    density = envelope * torch.exp(raw_predictions[:, 0:1])
    potential = (
        xi * torch.sin(2.0 * torch.pi * coordinates[:, 1:2]) + envelope * raw_predictions[:, 1:2]
    )
    fields = torch.cat((density, potential), dim=1)
    _require_finite_tensor(fields, "CCP hard-ansatz fields")
    return fields


class CCPCleanroomBackbone(nn.Module):
    """Shared two-field factorized PINN with raw per-field diagonal codes.

    One input affine map, all factor bases, coded-layer biases, and one output
    affine map are shared.  The template is evaluated once per field with that
    field's codes.  Codes are used directly: encoder heads impose nonnegative
    initialization, but deployment optimization may move a code through zero.
    """

    max_fields = 2

    def __init__(
        self,
        *,
        width: int = CCP_BACKBONE_WIDTH,
        coded_layers: int = CCP_CODED_LAYERS,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
            raise ValueError("width must be a positive integer")
        if isinstance(coded_layers, bool) or not isinstance(coded_layers, int) or coded_layers <= 0:
            raise ValueError("coded_layers must be a positive integer")
        self.width = width
        self.hidden_layers = coded_layers
        factory = {"device": device, "dtype": torch.float32}
        self.input_layer = nn.Linear(CCP_COORDINATE_FEATURE_WIDTH, width, **factory)
        self.left_bases = nn.ParameterList()
        self.right_bases = nn.ParameterList()
        self.layer_biases = nn.ParameterList()
        with torch.no_grad():
            for _ in range(coded_layers):
                left = nn.Parameter(torch.empty(width, width, **factory))
                right = nn.Parameter(torch.empty(width, width, **factory))
                nn.init.orthogonal_(left, gain=1.0)
                nn.init.orthogonal_(right, gain=1.0)
                self.left_bases.append(left)
                self.right_bases.append(right)
                self.layer_biases.append(nn.Parameter(torch.zeros(width, **factory)))
        self.output_layer = nn.Linear(width, 1, **factory)

    def execution_device(self) -> torch.device:
        """Validate strict float32/co-location and return the unique device."""

        return _module_execution_device(self, "CCP backbone")

    def raw_fields(self, coordinates: Tensor, codes: Tensor) -> Tensor:
        """Return untransformed per-field template outputs with shape ``[n,2]``."""

        _validate_coordinates(coordinates)
        if not isinstance(codes, Tensor):
            raise TypeError("codes must be a torch.Tensor")
        expected_codes = (2, self.hidden_layers, self.width)
        if codes.shape != expected_codes:
            raise ValueError(f"codes must have shape {expected_codes}")
        _require_float32(codes, "codes")
        device = self.execution_device()
        if coordinates.device != device or codes.device != device:
            raise ValueError("coordinates, codes, and CCP backbone must share one device")
        _require_finite_tensor(codes, "codes")
        encoded = ccp_coordinate_features(coordinates)
        outputs: list[Tensor] = []
        for field_index in range(2):
            hidden = torch.tanh(self.input_layer(encoded))
            for layer_index, (left, right, bias) in enumerate(
                zip(self.left_bases, self.right_bases, self.layer_biases, strict=True)
            ):
                code = codes[field_index, layer_index]
                weight = (left * code.unsqueeze(0)) @ right
                hidden = torch.tanh(hidden @ weight.T + bias)
            outputs.append(self.output_layer(hidden))
        raw = torch.cat(outputs, dim=1)
        _require_finite_tensor(raw, "CCP raw predictions")
        return raw

    def forward(self, coordinates: Tensor, codes: Tensor) -> Tensor:
        """Return hard-ansatz fields ``(N,Phi)`` with shape ``[n,2]``."""

        return ccp_hard_ansatz(self.raw_fields(coordinates, codes), coordinates)

    def orthogonality_penalty(self) -> Tensor:
        """Return the sum of squared Frobenius deviations over all bases."""

        device = self.execution_device()
        identity = torch.eye(self.width, dtype=torch.float32, device=device)
        penalty = torch.zeros((), dtype=torch.float32, device=device)
        for left, right in zip(self.left_bases, self.right_bases, strict=True):
            penalty = penalty + (left.T @ left - identity).square().sum()
            penalty = penalty + (right @ right.T - identity).square().sum()
        _require_finite_tensor(penalty, "CCP orthogonality penalty")
        return penalty


def ccp_scratch_codes(
    backbone: CCPCleanroomBackbone,
) -> nn.Parameter:
    """Return trainable all-one scratch codes shaped ``[2,layers,width]``."""

    if not isinstance(backbone, CCPCleanroomBackbone):
        raise TypeError("backbone must be CCPCleanroomBackbone")
    device = backbone.execution_device()
    return nn.Parameter(
        torch.ones(
            2,
            backbone.hidden_layers,
            backbone.width,
            dtype=torch.float32,
            device=device,
        )
    )


def ccp_coefficient_vector(
    coefficients: CCPCoefficientsLike,
    *,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Return the submitted-style 17-slot, no-mask CCP coefficient vector."""

    diffusion, mobility, poisson_coupling, source_rate = _require_positive_coefficients(
        coefficients
    )
    descriptor = torch.zeros(len(CCP_VECTOR_SLOTS), dtype=torch.float32, device=device)
    active = {
        "a_D": diffusion,
        "a_mu": mobility,
        "beta": poisson_coupling,
        "S": source_rate,
    }
    for name, value in active.items():
        descriptor[CCP_VECTOR_ACTIVE_INDICES[name]] = log10(abs(value) + 1.0e-8)
    _require_finite_tensor(descriptor, "CCP coefficient vector")
    return descriptor


@dataclass(frozen=True, slots=True)
class CCPTermSetData:
    """Five-feature term rows plus their residual-equation assignments.

    ``features`` has shape ``[8,5]`` with columns
    ``[sign, log10(|c|+1e-8), total_dxi, total_dtau, arity]``.
    ``equation_index`` has shape ``[8]`` and values zero for ``R_N`` and one for
    ``R_Phi``.  Pooling is performed separately within those two groups.
    """

    features: Tensor
    equation_index: Tensor

    def __post_init__(self) -> None:
        if self.features.ndim != 2 or self.features.shape[1] != 5:
            raise ValueError("CCP term features must have shape [n_terms,5]")
        if self.features.shape[0] == 0:
            raise ValueError("CCP term set must be non-empty")
        if self.equation_index.shape != (self.features.shape[0],):
            raise ValueError("equation_index must align with term rows")
        _require_float32(self.features, "CCP term features")
        if self.equation_index.dtype != torch.long:
            raise TypeError("equation_index must use torch.long")
        if self.features.device != self.equation_index.device:
            raise ValueError("term features and equation_index must share one device")
        if set(self.equation_index.detach().cpu().tolist()) != {0, 1}:
            raise ValueError("CCP term rows must cover equations 0 and 1")
        _require_finite_tensor(self.features, "CCP term features")


def _term_row(
    coefficient: float,
    derivative_xi: int,
    derivative_tau: int,
    arity: int,
) -> list[float]:
    return [
        1.0 if coefficient > 0.0 else -1.0,
        log10(abs(coefficient) + 1.0e-8),
        float(derivative_xi),
        float(derivative_tau),
        float(arity),
    ]


def ccp_term_set_data(
    coefficients: CCPCoefficientsLike,
    *,
    device: torch.device | str = "cpu",
) -> CCPTermSetData:
    """Materialize the recovered eight-row, per-equation CCP term set."""

    diffusion, mobility, poisson_coupling, source_rate = _require_positive_coefficients(
        coefficients
    )
    rows = (
        _term_row(1.0, 0, 1, 1),
        _term_row(-diffusion, 2, 0, 1),
        _term_row(mobility, 2, 0, 2),
        _term_row(mobility, 2, 0, 2),
        _term_row(-source_rate, 0, 0, 0),
        _term_row(1.0, 2, 0, 1),
        _term_row(-poisson_coupling, 0, 0, 1),
        _term_row(poisson_coupling, 0, 0, 0),
    )
    return CCPTermSetData(
        features=torch.tensor(rows, dtype=torch.float32, device=device),
        equation_index=torch.tensor((0, 0, 0, 0, 0, 1, 1, 1), dtype=torch.long, device=device),
    )


@dataclass(frozen=True, slots=True)
class CCPGraphData:
    """Recovered 22-feature CCP operator graph with the global node dropped.

    The term-feature suffix is ``[sign, log10|c|, arity, is_source, left,
    right]``.  The two location slots store the canonical left source interval
    ``[0.2,0.4]``.  The CCP contract defines the complete support as that
    interval together with its mirror under ``xi -> 1-xi``, namely
    ``[0.6,0.8]``.  Thus the fixed 22D schema represents both zones without
    silently dropping the mirrored zone.
    """

    all_node_features: Tensor
    node_features: Tensor
    node_kinds: tuple[CCPNodeKind, ...]
    edge_index: Tensor
    edge_roles: Tensor
    edge_signs: Tensor
    field_node_indices: Tensor
    pooled_node_mask: Tensor
    global_node_index: int

    def __post_init__(self) -> None:
        n_nodes = self.node_features.shape[0]
        if self.node_features.shape != (n_nodes, CCP_GRAPH_FEATURE_WIDTH):
            raise ValueError("node_features must have shape [n_nodes,22]")
        if self.all_node_features.shape != (n_nodes + 1, CCP_GRAPH_FEATURE_WIDTH):
            raise ValueError("all_node_features must append one 22-feature global node")
        if len(self.node_kinds) != n_nodes or "global" in self.node_kinds:
            raise ValueError("encoder-facing node kinds must exclude the global node")
        if self.global_node_index != n_nodes:
            raise ValueError("the dropped global node must be appended last")
        if self.edge_index.ndim != 2 or self.edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape [2,n_edges]")
        n_edges = self.edge_index.shape[1]
        if self.edge_roles.shape != (n_edges,) or self.edge_signs.shape != (n_edges,):
            raise ValueError("edge metadata must have shape [n_edges]")
        if self.edge_index.dtype != torch.long or self.edge_roles.dtype != torch.long:
            raise TypeError("edge_index and edge_roles must use torch.long")
        if self.edge_roles.numel() and (
            self.edge_roles.min().item() < 0
            or self.edge_roles.max().item() >= len(CCP_EDGE_ROLE_TO_INDEX)
        ):
            raise ValueError("CCP graph contains an unknown edge role")
        if (
            self.edge_signs.numel()
            and not torch.all((self.edge_signs == -1.0) | (self.edge_signs == 1.0)).item()
        ):
            raise ValueError("CCP graph edge signs must be -1 or +1")
        if self.field_node_indices.shape != (2,) or self.field_node_indices.dtype != torch.long:
            raise ValueError("field_node_indices must be a two-entry long tensor")
        if self.pooled_node_mask.shape != (n_nodes,) or self.pooled_node_mask.dtype != torch.bool:
            raise ValueError("pooled_node_mask must be bool with shape [n_nodes]")
        tensors = (
            self.all_node_features,
            self.node_features,
            self.edge_index,
            self.edge_roles,
            self.edge_signs,
            self.field_node_indices,
            self.pooled_node_mask,
        )
        if len({tensor.device for tensor in tensors}) != 1:
            raise ValueError("all CCP graph tensors must share one device")
        _require_float32(self.node_features, "CCP graph node features")
        _require_float32(self.edge_signs, "CCP graph edge signs")
        if self.edge_index.numel() and (
            self.edge_index.min().item() < 0 or self.edge_index.max().item() >= n_nodes
        ):
            raise ValueError("CCP graph edge references an invalid or dropped node")
        _require_finite_tensor(self.all_node_features, "CCP graph node features")
        _require_finite_tensor(self.edge_signs, "CCP graph edge signs")


@dataclass(frozen=True, slots=True)
class _CCPGraphTerm:
    label: str
    coefficient: float
    factors: tuple[tuple[str, tuple[int, int]], ...]
    physical_source: bool = False

    @property
    def arity(self) -> int:
        return len(self.factors)


def ccp_operator_graph_data(
    coefficients: CCPCoefficientsLike,
    *,
    device: torch.device | str = "cpu",
) -> CCPGraphData:
    """Materialize the fixed-topology recovered CCP graph for one coefficient draw.

    The fixed two-slot geometry feature records ``[0.2,0.4]`` on the unique
    source node.  By contract, the second source interval is its reflection
    under ``xi -> 1-xi``.  The physics residual independently evaluates both
    inclusive intervals.
    """

    diffusion, mobility, poisson_coupling, source_rate = _require_positive_coefficients(
        coefficients
    )
    equations = (
        (
            "N",
            (
                _CCPGraphTerm("N_tau", 1.0, (("N", (0, 1)),)),
                _CCPGraphTerm("-a_D*N_xixi", -diffusion, (("N", (2, 0)),)),
                _CCPGraphTerm(
                    "+a_mu*N_xi*Phi_xi",
                    mobility,
                    (("N", (1, 0)), ("Phi", (1, 0))),
                ),
                _CCPGraphTerm(
                    "+a_mu*N*Phi_xixi",
                    mobility,
                    (("N", (0, 0)), ("Phi", (2, 0))),
                ),
                _CCPGraphTerm("-S", -source_rate, (), physical_source=True),
            ),
        ),
        (
            "Phi",
            (
                _CCPGraphTerm("Phi_xixi", 1.0, (("Phi", (2, 0)),)),
                _CCPGraphTerm("-beta*N", -poisson_coupling, (("N", (0, 0)),)),
                _CCPGraphTerm("+beta", poisson_coupling, ()),
            ),
        ),
    )
    rows: list[list[float]] = []
    kinds: list[CCPNodeKind] = []

    def add_node(
        kind: CCPNodeKind,
        *,
        field_index: int | None = None,
        derivative_orders: tuple[int, int] | None = None,
        term: _CCPGraphTerm | None = None,
    ) -> int:
        row = [0.0] * CCP_GRAPH_FEATURE_WIDTH
        row[{"field": 0, "derivative": 1, "term": 2, "root": 3, "global": 4}[kind]] = 1.0
        if field_index is not None:
            row[CCP_GRAPH_FIELD_SLICE.start + field_index] = 1.0
        if derivative_orders is not None:
            row[CCP_GRAPH_DERIVATIVE_SLICE.start] = float(derivative_orders[0])
            row[CCP_GRAPH_DERIVATIVE_SLICE.start + 1] = float(derivative_orders[1])
        if term is not None:
            row[16] = 1.0 if term.coefficient > 0.0 else -1.0
            row[17] = log10(abs(term.coefficient) + 1.0e-30)
            row[18] = float(term.arity)
            row[19] = float(term.physical_source)
            if term.physical_source:
                row[20], row[21] = CCP_SOURCE_ZONES[0]
        index = len(rows)
        rows.append(row)
        kinds.append(kind)
        return index

    field_nodes = {
        field: add_node("field", field_index=index) for index, field in enumerate(CCP_FIELD_NAMES)
    }
    derivative_keys = sorted(
        {
            factor
            for _target, terms in equations
            for term in terms
            for factor in term.factors
            if factor[1] != (0, 0)
        },
        key=lambda item: (CCP_FIELD_NAMES.index(item[0]), item[1]),
    )
    derivative_nodes = {
        key: add_node(
            "derivative",
            field_index=CCP_FIELD_NAMES.index(key[0]),
            derivative_orders=key[1],
        )
        for key in derivative_keys
    }
    edges: list[tuple[int, int]] = []
    roles: list[int] = []
    signs: list[float] = []

    def add_edge(source: int, target: int, role: str, sign: float = 1.0) -> None:
        edges.append((source, target))
        roles.append(CCP_EDGE_ROLE_TO_INDEX[role])
        signs.append(sign)

    for (field, _orders), node in derivative_nodes.items():
        add_edge(field_nodes[field], node, "differentiate")
    for target, terms in equations:
        root = add_node("root", field_index=CCP_FIELD_NAMES.index(target))
        for term in terms:
            term_node = add_node("term", term=term)
            for field, orders in term.factors:
                source = (
                    field_nodes[field] if orders == (0, 0) else derivative_nodes[(field, orders)]
                )
                add_edge(source, term_node, "factor")
            add_edge(term_node, root, "add", 1.0 if term.coefficient > 0.0 else -1.0)
    global_node_index = add_node("global")
    all_features = torch.tensor(rows, dtype=torch.float32, device=device)
    node_features = all_features[:-1]
    node_kinds = tuple(cast(CCPNodeKind, kind) for kind in kinds[:-1])
    pooled = torch.tensor(
        [kind in {"field", "term"} for kind in node_kinds],
        dtype=torch.bool,
        device=device,
    )
    edge_index = torch.tensor(edges, dtype=torch.long, device=device).T.contiguous()
    return CCPGraphData(
        all_node_features=all_features,
        node_features=node_features,
        node_kinds=node_kinds,
        edge_index=edge_index,
        edge_roles=torch.tensor(roles, dtype=torch.long, device=device),
        edge_signs=torch.tensor(signs, dtype=torch.float32, device=device),
        field_node_indices=torch.tensor(
            [field_nodes[field] for field in CCP_FIELD_NAMES],
            dtype=torch.long,
            device=device,
        ),
        pooled_node_mask=pooled,
        global_node_index=global_node_index,
    )


def ccp_row_normalized_adjacency(graph: CCPGraphData) -> Tensor:
    """Return symmetric, self-looped, row-stochastic dense adjacency."""

    if not isinstance(graph, CCPGraphData):
        raise TypeError("graph must be CCPGraphData")
    n_nodes = graph.node_features.shape[0]
    adjacency = torch.eye(n_nodes, dtype=torch.float32, device=graph.node_features.device)
    if graph.edge_index.numel():
        source, target = graph.edge_index
        adjacency[source, target] = 1.0
        adjacency[target, source] = 1.0
    adjacency = adjacency / adjacency.sum(dim=1, keepdim=True)
    _require_finite_tensor(adjacency, "CCP normalized adjacency")
    return adjacency


class _CCPCodeHeads(nn.Module):
    def __init__(self, hidden_width: int, code_width: int, layers: int, *, device: object) -> None:
        super().__init__()
        self.heads = nn.ModuleList(
            nn.Linear(hidden_width, code_width, device=device, dtype=torch.float32)
            for _ in range(layers)
        )

    def forward(self, state: Tensor) -> Tensor:
        return torch.stack([torch.relu(head(state)) for head in self.heads], dim=-2)


class CCPVectorEncoder(nn.Module):
    """Submitted-style field-agnostic 17-slot vector hypernetwork."""

    def __init__(
        self,
        hidden_width: int = CCP_VECTOR_HIDDEN_WIDTH,
        *,
        code_width: int = CCP_BACKBONE_WIDTH,
        layers: int = CCP_CODED_LAYERS,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.hidden_width = hidden_width
        self.layers = nn.ModuleList(
            (
                nn.Linear(17, hidden_width, device=device, dtype=torch.float32),
                nn.Linear(hidden_width, hidden_width, device=device, dtype=torch.float32),
                nn.Linear(hidden_width, hidden_width, device=device, dtype=torch.float32),
            )
        )
        self.code_heads = _CCPCodeHeads(hidden_width, code_width, layers, device=device)

    def forward(self, descriptor: Tensor) -> Tensor:
        if descriptor.shape != (17,):
            raise ValueError("CCP coefficient descriptor must have shape [17]")
        _require_float32(descriptor, "CCP coefficient descriptor")
        _require_finite_tensor(descriptor, "CCP coefficient descriptor")
        device = _module_execution_device(self, "CCP vector encoder")
        if descriptor.device != device:
            raise ValueError("CCP coefficient descriptor and encoder must share one device")
        state = descriptor
        for layer in self.layers:
            state = torch.tanh(layer(state))
        codes = self.code_heads(state)
        codes = codes.unsqueeze(0).expand(2, -1, -1)
        _require_finite_tensor(codes, "CCP vector codes")
        return codes


class CCPTermSetEncoder(nn.Module):
    """Five-feature DeepSets encoder with separate equation-wise means."""

    def __init__(
        self,
        hidden_width: int = CCP_SET_HIDDEN_WIDTH,
        *,
        code_width: int = CCP_BACKBONE_WIDTH,
        layers: int = CCP_CODED_LAYERS,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.element_input = nn.Linear(5, hidden_width, device=device, dtype=torch.float32)
        self.element_hidden = nn.Linear(
            hidden_width, hidden_width, device=device, dtype=torch.float32
        )
        self.post_pool = nn.ModuleList(
            nn.Linear(hidden_width, hidden_width, device=device, dtype=torch.float32)
            for _ in range(2)
        )
        self.code_heads = _CCPCodeHeads(hidden_width, code_width, layers, device=device)

    def forward(self, descriptor: CCPTermSetData) -> Tensor:
        if not isinstance(descriptor, CCPTermSetData):
            raise TypeError("descriptor must be CCPTermSetData")
        device = _module_execution_device(self, "CCP term-set encoder")
        if descriptor.features.device != device:
            raise ValueError("CCP term descriptor and encoder must share one device")
        states = torch.nn.functional.gelu(self.element_input(descriptor.features))
        states = torch.nn.functional.gelu(self.element_hidden(states))
        pooled = torch.stack(
            [states[descriptor.equation_index == equation].mean(dim=0) for equation in (0, 1)]
        )
        for layer in self.post_pool:
            pooled = torch.nn.functional.gelu(layer(pooled))
        codes = self.code_heads(pooled)
        _require_finite_tensor(codes, "CCP term-set codes")
        return codes


class CCPGraphEncoder(nn.Module):
    """Matched zero/two-round non-residual CCP graph encoder.

    Both variants register exactly two distinct self/neighbor affine pairs.
    ``message_passing_steps=0`` bypasses them, while ``2`` executes both.  The
    final-hop per-field readout is otherwise identical.
    """

    def __init__(
        self,
        message_passing_steps: Literal[0, 2],
        hidden_width: int = CCP_GRAPH_HIDDEN_WIDTH,
        *,
        code_width: int = CCP_BACKBONE_WIDTH,
        layers: int = CCP_CODED_LAYERS,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        if message_passing_steps not in {0, 2}:
            raise ValueError("CCP graph control requires zero or two message-passing rounds")
        self.message_passing_steps = message_passing_steps
        self.node_embedder = nn.Linear(
            CCP_GRAPH_FEATURE_WIDTH,
            hidden_width,
            device=device,
            dtype=torch.float32,
        )
        self.self_linears = nn.ModuleList(
            nn.Linear(hidden_width, hidden_width, device=device, dtype=torch.float32)
            for _ in range(2)
        )
        self.neighbor_linears = nn.ModuleList(
            nn.Linear(hidden_width, hidden_width, device=device, dtype=torch.float32)
            for _ in range(2)
        )
        self.readout = nn.ModuleList(
            (
                nn.Linear(2 * hidden_width, hidden_width, device=device, dtype=torch.float32),
                nn.Linear(hidden_width, hidden_width, device=device, dtype=torch.float32),
            )
        )
        self.code_heads = _CCPCodeHeads(hidden_width, code_width, layers, device=device)

    def forward(self, descriptor: CCPGraphData) -> Tensor:
        if not isinstance(descriptor, CCPGraphData):
            raise TypeError("descriptor must be CCPGraphData")
        device = _module_execution_device(self, "CCP graph encoder")
        if descriptor.node_features.device != device:
            raise ValueError("CCP graph descriptor and encoder must share one device")
        state = torch.nn.functional.gelu(self.node_embedder(descriptor.node_features))
        if self.message_passing_steps:
            adjacency = ccp_row_normalized_adjacency(descriptor)
            for round_index in range(self.message_passing_steps):
                state = torch.nn.functional.gelu(
                    self.self_linears[round_index](state)
                    + self.neighbor_linears[round_index](adjacency @ state)
                )
        global_state = state[descriptor.pooled_node_mask].mean(dim=0)
        field_states = state[descriptor.field_node_indices]
        repeated_global = global_state.unsqueeze(0).expand(2, -1)
        readout = torch.cat((field_states, repeated_global), dim=1)
        for layer in self.readout:
            readout = torch.nn.functional.gelu(layer(readout))
        codes = self.code_heads(readout)
        _require_finite_tensor(codes, "CCP graph codes")
        return codes


CCPDescriptor: TypeAlias = Tensor | CCPTermSetData | CCPGraphData
CCPEncoder: TypeAlias = CCPVectorEncoder | CCPTermSetEncoder | CCPGraphEncoder


@dataclass(frozen=True, slots=True)
class CCPParameterReport:
    """Registered parameter counts for one fresh CCP arm."""

    arm: CCPArm
    backbone_parameters: int
    encoder_parameters: int
    total_parameters: int
    target_graph_parameters: int
    relative_mismatch: float


class CCPConditionedModel(nn.Module):
    """Fresh CCP backbone plus an optional descriptor encoder."""

    def __init__(
        self,
        arm: CCPArm,
        backbone: CCPCleanroomBackbone,
        encoder: CCPEncoder | None,
        parameter_report: CCPParameterReport,
    ) -> None:
        super().__init__()
        self.arm = arm
        self.backbone = backbone
        self.encoder = encoder
        self.parameter_report = parameter_report

    def encode_descriptor(self, descriptor: CCPDescriptor) -> Tensor:
        """Dispatch a descriptor and return codes shaped ``[2,3,96]``."""

        if isinstance(self.encoder, CCPVectorEncoder) and isinstance(descriptor, Tensor):
            return self.encoder(descriptor)
        if isinstance(self.encoder, CCPTermSetEncoder) and isinstance(descriptor, CCPTermSetData):
            return self.encoder(descriptor)
        if isinstance(self.encoder, CCPGraphEncoder) and isinstance(descriptor, CCPGraphData):
            return self.encoder(descriptor)
        raise TypeError("descriptor does not match the CCP arm encoder")


def _count_parameters(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


def _graph_target_parameter_count() -> int:
    width = CCP_BACKBONE_WIDTH
    layers = CCP_CODED_LAYERS
    backbone = (
        CCP_COORDINATE_FEATURE_WIDTH * width
        + width
        + width
        + 1
        + layers * (2 * width * width + width)
    )
    hidden = CCP_GRAPH_HIDDEN_WIDTH
    graph = CCP_GRAPH_FEATURE_WIDTH * hidden + hidden
    graph += 4 * (hidden * hidden + hidden)
    graph += 2 * hidden * hidden + hidden
    graph += hidden * hidden + hidden
    graph += layers * (hidden * width + width)
    return backbone + graph


CCP_GRAPH_TARGET_PARAMETERS = _graph_target_parameter_count()


def build_ccp_model(
    arm: CCPArm,
    seed: int,
    *,
    device: torch.device | str = "cpu",
) -> CCPConditionedModel:
    """Construct a fresh width-96 CCP arm with matched descriptor capacity."""

    if arm not in {"vector", "set", "graph_m0", "graph_m2", "scratch"}:
        raise ValueError(f"unknown CCP arm {arm!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    torch.manual_seed(seed)
    backbone = CCPCleanroomBackbone(device=device)
    encoder: CCPEncoder | None
    if arm == "vector":
        encoder = CCPVectorEncoder(device=device)
    elif arm == "set":
        encoder = CCPTermSetEncoder(device=device)
    elif arm == "graph_m0":
        encoder = CCPGraphEncoder(0, device=device)
    elif arm == "graph_m2":
        encoder = CCPGraphEncoder(2, device=device)
    else:
        encoder = None
    backbone_count = _count_parameters(backbone)
    encoder_count = 0 if encoder is None else _count_parameters(encoder)
    total = backbone_count + encoder_count
    mismatch = abs(total - CCP_GRAPH_TARGET_PARAMETERS) / CCP_GRAPH_TARGET_PARAMETERS
    if encoder is not None and mismatch > 0.01:
        raise RuntimeError(f"CCP descriptor parameter mismatch {mismatch:.3%} exceeds 1%")
    report = CCPParameterReport(
        arm=arm,
        backbone_parameters=backbone_count,
        encoder_parameters=encoder_count,
        total_parameters=total,
        target_graph_parameters=CCP_GRAPH_TARGET_PARAMETERS,
        relative_mismatch=mismatch,
    )
    return CCPConditionedModel(arm, backbone, encoder, report)


def make_ccp_descriptor(
    arm: CCPArm,
    coefficients: CCPCoefficientsLike,
    *,
    device: torch.device | str = "cpu",
) -> CCPDescriptor | None:
    """Construct the descriptor matching one CCP arm; scratch returns ``None``."""

    if arm == "vector":
        return ccp_coefficient_vector(coefficients, device=device)
    if arm == "set":
        return ccp_term_set_data(coefficients, device=device)
    if arm in {"graph_m0", "graph_m2"}:
        return ccp_operator_graph_data(coefficients, device=device)
    if arm == "scratch":
        return None
    raise ValueError(f"unknown CCP arm {arm!r}")


def ccp_deployment_codes(
    initial_codes: Tensor,
    backbone: CCPCleanroomBackbone,
) -> nn.Parameter:
    """Return fresh leaf codes for deployment-time optimization.

    Encoder outputs are deliberately detached: deployment starts from the
    amortized initialization but does not backpropagate into the meta-trained
    encoder.  The returned tensor is raw (unconstrained) after initialization.
    """

    if not isinstance(backbone, CCPCleanroomBackbone):
        raise TypeError("backbone must be CCPCleanroomBackbone")
    if not isinstance(initial_codes, Tensor):
        raise TypeError("initial_codes must be a torch.Tensor")
    expected_shape = (2, backbone.hidden_layers, backbone.width)
    if initial_codes.shape != expected_shape:
        raise ValueError(f"initial_codes must have shape {expected_shape}")
    _require_float32(initial_codes, "initial_codes")
    _require_finite_tensor(initial_codes, "initial_codes")
    if initial_codes.device != backbone.execution_device():
        raise ValueError("initial_codes and CCP backbone must share one device")
    return nn.Parameter(initial_codes.detach().clone())


def ccp_graph_pair_initialization_identical(
    seed: int,
    *,
    device: torch.device | str = "cpu",
) -> bool:
    """Return whether fresh Graph-0/Graph-2 states are bitwise paired.

    The check covers backbone, both registered message-passing rounds, and all
    readout/code-head parameters.  The two models remain distinct objects.
    """

    graph_zero = build_ccp_model("graph_m0", seed, device=device)
    graph_two = build_ccp_model("graph_m2", seed, device=device)
    zero_state = graph_zero.state_dict()
    two_state = graph_two.state_dict()
    return zero_state.keys() == two_state.keys() and all(
        torch.equal(zero_state[name], two_state[name]) for name in zero_state
    )


def _differentiate(values: Tensor, coordinates: Tensor, axis: int) -> Tensor:
    gradient = torch.autograd.grad(
        values,
        coordinates,
        grad_outputs=torch.ones_like(values),
        create_graph=True,
        retain_graph=True,
        allow_unused=False,
    )[0][:, axis : axis + 1]
    _require_finite_tensor(gradient, f"CCP derivative axis {axis}")
    return gradient


def ccp_source_indicator(xi: Tensor) -> Tensor:
    """Return the inclusive two-zone CCP source indicator, preserving shape."""

    _require_float32(xi, "xi")
    _require_finite_tensor(xi, "xi")
    return ccp_source_indicator_torch(xi)


def ccp_residuals(
    coordinates: Tensor,
    predictions: Tensor,
    coefficients: CCPCoefficientsLike,
) -> Tensor:
    """Evaluate the exact conservative CCP residual pair.

    The output has shape ``[n_points,2]`` in ``(R_N,R_Phi)`` order.  The drift
    product ``N*Phi_xi`` is differentiated as a product, rather than replacing
    the computation by a pre-expanded residual.
    """

    _validate_coordinates(coordinates, require_grad=True)
    if not isinstance(predictions, Tensor):
        raise TypeError("predictions must be a torch.Tensor")
    if predictions.shape != (coordinates.shape[0], 2):
        raise ValueError("predictions must have shape [n_points,2]")
    _require_float32(predictions, "predictions")
    if predictions.device != coordinates.device:
        raise ValueError("predictions and coordinates must share one device")
    _require_finite_tensor(predictions, "predictions")
    diffusion, mobility, poisson_coupling, _source_rate = _require_positive_coefficients(
        coefficients
    )
    density = predictions[:, 0:1]
    potential = predictions[:, 1:2]
    density_tau = _differentiate(density, coordinates, 1)
    density_xi = _differentiate(density, coordinates, 0)
    density_xixi = _differentiate(density_xi, coordinates, 0)
    potential_xi = _differentiate(potential, coordinates, 0)
    potential_xixi = _differentiate(potential_xi, coordinates, 0)
    conservative_drift = _differentiate(density * potential_xi, coordinates, 0)
    source = ccp_source_torch(coordinates[:, 0:1], coefficients)
    continuity = density_tau - diffusion * density_xixi + mobility * conservative_drift - source
    poisson = potential_xixi - poisson_coupling * (density - 1.0)
    residuals = torch.cat((continuity, poisson), dim=1)
    _require_finite_tensor(residuals, "CCP residuals")
    return residuals


@dataclass(frozen=True, slots=True)
class CCPPhysicsLoss:
    """Named scalar components of one CCP physics-only objective."""

    total: Tensor
    residual: Tensor
    continuity: Tensor
    poisson: Tensor
    orthogonality: Tensor


def ccp_physics_loss(
    backbone: CCPCleanroomBackbone,
    codes: Tensor,
    coefficients: CCPCoefficientsLike,
    coordinates: Tensor,
    *,
    phase: CCPPhase,
) -> CCPPhysicsLoss:
    """Return the weighted CCP residual loss for meta-training or deployment."""

    if phase not in {"meta", "deploy"}:
        raise ValueError("phase must be 'meta' or 'deploy'")
    if not isinstance(backbone, CCPCleanroomBackbone):
        raise TypeError("backbone must be CCPCleanroomBackbone")
    interior = coordinates.detach().clone().requires_grad_(True)
    predictions = backbone(interior, codes)
    residual_values = ccp_residuals(interior, predictions, coefficients)
    continuity = residual_values[:, 0].square().mean()
    poisson = residual_values[:, 1].square().mean()
    residual = CCP_CONTINUITY_WEIGHT * continuity + CCP_POISSON_WEIGHT * poisson
    if phase == "meta":
        orthogonality = backbone.orthogonality_penalty()
        total = residual + CCP_ORTHOGONALITY_WEIGHT * orthogonality
    else:
        orthogonality = torch.zeros((), dtype=torch.float32, device=residual.device)
        total = residual
    for name, value in (
        ("total", total),
        ("residual", residual),
        ("continuity", continuity),
        ("poisson", poisson),
        ("orthogonality", orthogonality),
    ):
        _require_finite_tensor(value, f"CCP loss {name}")
    return CCPPhysicsLoss(total, residual, continuity, poisson, orthogonality)
