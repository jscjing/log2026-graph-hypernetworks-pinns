"""Scalar CDR descriptor representations.

The functions lower the shared symbolic :class:`PDESpec` into scalar vector,
term-set, and operator-graph representations. The fifth global node is retained
only in ``all_node_features`` and is removed before adjacency construction and
readout."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import log10
from typing import Literal

import torch
from torch import Tensor

from .descriptors import ScalarStatistics
from .ir import PDESpec, Term

LegacyGraphNodeKind = Literal["field", "derivative", "term", "root", "global"]

LEGACY_CDR_VECTOR_WIDTH = 3
LEGACY_CDR_TERM_FEATURE_WIDTH = 5
LEGACY_CDR_GRAPH_FEATURE_WIDTH = 22
LEGACY_CDR_GRAPH_FIELD_CAPACITY = 8
LEGACY_CDR_GRAPH_DERIVATIVE_CAPACITY = 3

LEGACY_CDR_GRAPH_KIND_SLICE = slice(0, 5)
LEGACY_CDR_GRAPH_FIELD_SLICE = slice(5, 13)
LEGACY_CDR_GRAPH_DERIVATIVE_SLICE = slice(13, 16)
LEGACY_CDR_GRAPH_TERM_SLICE = slice(16, 19)
LEGACY_CDR_GRAPH_LOCATION_SLICE = slice(19, 22)

LEGACY_CDR_EDGE_ROLE_TO_INDEX = {"differentiate": 0, "factor": 1, "add": 2}


def _require_finite_tensor(tensor: Tensor, name: str) -> None:
    """Reject NaN/Inf rather than emitting an invalid descriptor."""

    if not torch.isfinite(tensor).all().item():
        raise FloatingPointError(f"{name} contains NaN or Inf")


def _require_float32_dtype(dtype: torch.dtype) -> None:
    """Enforce the recovered execution dtype at descriptor construction."""

    if dtype != torch.float32:
        raise TypeError("legacy CDR execution descriptors require torch.float32")


def _validate_scalar_cdr_spec(spec: PDESpec) -> None:
    """Validate the bounded scalar CDR IR contract used by the legacy card."""

    if not isinstance(spec, PDESpec):
        raise TypeError("spec must be a PDESpec")
    if spec.coordinate_names != ("x", "t"):
        raise ValueError("legacy CDR descriptors require coordinate order ('x','t')")
    if spec.fields != ("u",) or len(spec.equations) != 1:
        raise ValueError("legacy CDR descriptors require exactly the scalar field 'u'")
    if not spec.active_motifs or not spec.active_motifs <= {
        "advection",
        "diffusion",
        "reaction",
    }:
        raise ValueError("spec is not a nonempty scalar CDR motif subset")
    if not set(spec.coefficient_values) <= {"a", "D", "r"}:
        raise ValueError("legacy CDR vector supports only coefficient slots [a,D,r]")


def legacy_cdr_high_reaction_statistics() -> dict[str, ScalarStatistics]:
    """Return the recovered high-reaction active-value moments.

    Statistics use the five grid nodes per coefficient axis, population
    standard deviation (``ddof=0``), and the card's ``+1e-8`` addition to each
    standard deviation. Diffusion statistics apply to ``log10(D)``.
    """

    return {
        "a": ScalarStatistics(7.0, 3.5355339159327377),
        "D": ScalarStatistics(-2.0, 0.7071067911865476),
        "r": ScalarStatistics(5.5, 3.1819805253394637),
    }


def legacy_cdr_in_scope_statistics() -> dict[str, ScalarStatistics]:
    """Derive in-scope moments from the recovered 4,000-draw NumPy rule.

    The six original serialized literals were not retained. This deterministic
    reconstruction uses ``default_rng(0)`` and interleaves ``a,D,r`` draws as the
    submitted setup did. It is therefore configuration-complete but not a claim
    of bitwise equality under the unrecovered historical NumPy version.
    """

    import numpy as np

    generator = np.random.default_rng(0)
    draws = np.empty((4000, 3), dtype=np.float64)
    for index in range(draws.shape[0]):
        draws[index, 0] = generator.uniform(2.0, 4.0)
        diffusion = np.exp(generator.uniform(np.log(1.0e-3), np.log(1.0e-1)))
        draws[index, 1] = np.log10(diffusion)
        draws[index, 2] = generator.uniform(1.0, 4.0)
    means = draws.mean(axis=0)
    standard_deviations = draws.std(axis=0, ddof=0) + 1.0e-8
    return {
        name: ScalarStatistics(float(means[column]), float(standard_deviations[column]))
        for column, name in enumerate(("a", "D", "r"))
    }


def legacy_cdr_onset_statistics() -> dict[str, ScalarStatistics]:
    """Return the submitted five-structure onset-bank active-value moments."""

    return {
        "a": ScalarStatistics(7.215358895673637, 3.1149932332330947),
        "D": ScalarStatistics(-2.081815274012476, 0.5823546111344484),
        "r": ScalarStatistics(4.948937333750687, 2.382540211888035),
    }


def legacy_cdr_coefficient_vector(
    spec: PDESpec,
    statistics: Mapping[str, ScalarStatistics],
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Return the recovered no-mask vector ``[a,log10(D),r]``.

    Active values are transformed and standardized with explicitly supplied
    active-value moments. Structurally absent values are written as exactly zero
    *after* standardization. The result has shape ``[3]``.
    """

    _validate_scalar_cdr_spec(spec)
    _require_float32_dtype(dtype)
    if not isinstance(statistics, Mapping):
        raise TypeError("statistics must be an explicit mapping of ScalarStatistics")
    expected_names = {"a", "D", "r"}
    if set(statistics) != expected_names:
        raise ValueError("statistics must contain exactly the protocol-level keys {'a','D','r'}")
    for name in ("a", "D", "r"):
        if not isinstance(statistics[name], ScalarStatistics):
            raise TypeError(f"statistics[{name!r}] must be ScalarStatistics")
    values: list[float] = []
    for name in ("a", "D", "r"):
        coefficient = spec.coefficient_values.get(name)
        if coefficient is None:
            values.append(0.0)
            continue
        statistic = statistics[name]
        transformed = log10(coefficient) if name == "D" else coefficient
        values.append(statistic.standardize(transformed))
    descriptor = torch.tensor(values, dtype=dtype, device=device)
    _require_finite_tensor(descriptor, "legacy CDR coefficient vector")
    return descriptor


@dataclass(frozen=True, slots=True)
class LegacyCDRTermSetData:
    """Five-column additive-term set for one scalar CDR residual.

    ``features`` has shape ``[n_terms,5]`` and columns
    ``[sign(c), log10(|c|+1e-8), d_x, d_t, arity]``. There is no field
    conditioning, presence mask, or source column on this submitted scalar path.
    """

    features: Tensor

    def __post_init__(self) -> None:
        if self.features.ndim != 2 or self.features.shape[1] != LEGACY_CDR_TERM_FEATURE_WIDTH:
            raise ValueError("legacy term features must have shape [n_terms,5]")
        if self.features.shape[0] == 0:
            raise ValueError("legacy term set cannot be empty")
        if self.features.dtype != torch.float32:
            raise TypeError("legacy CDR term features must use torch.float32")
        _require_finite_tensor(self.features, "legacy CDR term features")


def _legacy_term_feature(term: Term) -> list[float]:
    """Return one recovered five-column scalar term feature."""

    derivative_orders = [0.0, 0.0]
    for factor in term.factors:
        derivative_orders[0] += float(factor.derivative_orders[0])
        derivative_orders[1] += float(factor.derivative_orders[1])
    return [
        1.0 if term.coefficient > 0.0 else -1.0,
        log10(abs(term.coefficient) + 1e-8),
        derivative_orders[0],
        derivative_orders[1],
        float(term.arity),
    ]


def legacy_cdr_term_set_data(
    spec: PDESpec,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> LegacyCDRTermSetData:
    """Lower every additive CDR monomial to the recovered wiring-free set."""

    _validate_scalar_cdr_spec(spec)
    _require_float32_dtype(dtype)
    rows = [_legacy_term_feature(term) for equation in spec.equations for term in equation.terms]
    return LegacyCDRTermSetData(torch.tensor(rows, dtype=dtype, device=device))


@dataclass(frozen=True, slots=True)
class LegacyCDRGraphConventions:
    """Recovered submitted materialization conventions for the graph descriptor.

    Parameters
    ----------
    derivative_slots:
        Two distinct indices in the three-slot derivative block, in ``(x,t)``
        order. The remaining slot is zero.
    field_identity_kinds:
        Node kinds that receive the scalar field's first one-hot identity.
    repeated_factor_policy:
        Repeated factors such as ``u*u`` emit repeated edge records. Assignment
        into the dense adjacency later collapses them to binary support.
    global_node_policy:
        The allocated-but-dropped global node is appended last and removed
        before adjacency construction.
    """

    profile_name: Literal["submitted"]
    derivative_slots: tuple[int, int]
    field_identity_kinds: frozenset[LegacyGraphNodeKind]
    repeated_factor_policy: Literal["multiedge_dense_collapse"]
    global_node_policy: Literal["append_isolated_then_drop"]

    def __post_init__(self) -> None:
        if self.profile_name != "submitted":
            raise ValueError("graph convention must be named submitted")
        if (
            len(self.derivative_slots) != 2
            or len(set(self.derivative_slots)) != 2
            or any(
                isinstance(slot, bool)
                or not isinstance(slot, int)
                or slot < 0
                or slot >= LEGACY_CDR_GRAPH_DERIVATIVE_CAPACITY
                for slot in self.derivative_slots
            )
        ):
            raise ValueError("derivative_slots must be two distinct indices in [0,3)")
        allowed = {"field", "derivative", "term", "root", "global"}
        if not self.field_identity_kinds or not self.field_identity_kinds <= allowed:
            raise ValueError("field_identity_kinds must be a nonempty valid node-kind set")
        if self.repeated_factor_policy != "multiedge_dense_collapse":
            raise ValueError("submitted graph requires repeated edge records")
        if self.global_node_policy != "append_isolated_then_drop":
            raise ValueError("submitted graph requires the isolated-last global node")

    @classmethod
    def submitted(cls) -> LegacyCDRGraphConventions:
        """Return the recovered submitted graph conventions."""

        return cls(
            profile_name="submitted",
            derivative_slots=(0, 1),
            field_identity_kinds=frozenset({"field", "derivative", "root"}),
            repeated_factor_policy="multiedge_dense_collapse",
            global_node_policy="append_isolated_then_drop",
        )


@dataclass(frozen=True, slots=True)
class LegacyCDRGraphData:
    """Tensorization of the recovered 22-column submitted graph.

    ``all_node_features`` includes one global node. The encoder-facing
    ``node_features`` and all indices exclude it because V3 says the global node
    was dropped before message passing. Directed IR edges are retained with
    metadata even though the recovered encoder did not use edge features.
    """

    all_node_features: Tensor
    node_features: Tensor
    node_kinds: tuple[LegacyGraphNodeKind, ...]
    edge_index: Tensor
    edge_roles: Tensor
    edge_signs: Tensor
    field_node_indices: Tensor
    pooled_node_mask: Tensor
    global_node_index: int
    conventions: LegacyCDRGraphConventions
    artifact_equivalence_recovered: bool = True

    def __post_init__(self) -> None:
        n_nodes = self.node_features.shape[0]
        if self.all_node_features.shape != (n_nodes + 1, LEGACY_CDR_GRAPH_FEATURE_WIDTH):
            raise ValueError("all_node_features must add one 22-column global node")
        if self.node_features.shape != (n_nodes, LEGACY_CDR_GRAPH_FEATURE_WIDTH):
            raise ValueError("node_features must have shape [n_message_nodes,22]")
        if len(self.node_kinds) != n_nodes or "global" in self.node_kinds:
            raise ValueError("message node kinds must exclude the global node")
        if self.global_node_index != n_nodes:
            raise ValueError("submitted graph requires the dropped global node last")
        if self.edge_index.ndim != 2 or self.edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape [2,n_edges]")
        n_edges = self.edge_index.shape[1]
        if self.edge_roles.shape != (n_edges,) or self.edge_signs.shape != (n_edges,):
            raise ValueError("edge metadata must have shape [n_edges]")
        if self.edge_index.numel() and (
            self.edge_index.min().item() < 0 or self.edge_index.max().item() >= n_nodes
        ):
            raise ValueError("message edges cannot reference the dropped global node")
        if self.field_node_indices.shape != (1,):
            raise ValueError("legacy scalar graph requires one field-node index")
        if self.pooled_node_mask.shape != (n_nodes,) or self.pooled_node_mask.dtype != torch.bool:
            raise ValueError("pooled_node_mask must be bool with shape [n_message_nodes]")
        if not self.artifact_equivalence_recovered:
            raise ValueError("submitted graph data must retain recovered provenance")
        if self.all_node_features.dtype != torch.float32:
            raise TypeError("legacy CDR graph features must use torch.float32")
        _require_finite_tensor(self.all_node_features, "legacy all-node features")
        _require_finite_tensor(self.edge_signs, "legacy edge signs")


def legacy_cdr_operator_graph_data(
    spec: PDESpec,
    conventions: LegacyCDRGraphConventions | None = None,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> LegacyCDRGraphData:
    """Build the recovered submitted graph schema."""

    _validate_scalar_cdr_spec(spec)
    _require_float32_dtype(dtype)
    if conventions is None:
        conventions = LegacyCDRGraphConventions.submitted()
    if not isinstance(conventions, LegacyCDRGraphConventions):
        raise TypeError("conventions must be LegacyCDRGraphConventions")

    rows: list[list[float]] = []
    kinds: list[LegacyGraphNodeKind] = []

    kind_to_index = {"field": 0, "derivative": 1, "term": 2, "root": 3, "global": 4}

    def add_node(
        kind: LegacyGraphNodeKind,
        *,
        derivative_orders: tuple[int, int] | None = None,
        term: Term | None = None,
    ) -> int:
        row = [0.0] * LEGACY_CDR_GRAPH_FEATURE_WIDTH
        row[kind_to_index[kind]] = 1.0
        if kind in conventions.field_identity_kinds:
            row[LEGACY_CDR_GRAPH_FIELD_SLICE.start] = 1.0
        if derivative_orders is not None:
            for order, slot in zip(derivative_orders, conventions.derivative_slots, strict=True):
                row[LEGACY_CDR_GRAPH_DERIVATIVE_SLICE.start + slot] = float(order)
        if term is not None:
            row[LEGACY_CDR_GRAPH_TERM_SLICE] = [
                1.0 if term.coefficient > 0.0 else -1.0,
                log10(abs(term.coefficient) + 1e-30),
                float(term.arity),
            ]
            row[LEGACY_CDR_GRAPH_LOCATION_SLICE] = [float(term.is_source), 0.0, 0.0]
        index = len(rows)
        rows.append(row)
        kinds.append(kind)
        return index

    field_node = add_node("field")
    derivative_keys = sorted(
        {
            factor.derivative_orders
            for equation in spec.equations
            for term in equation.terms
            for factor in term.factors
            if any(factor.derivative_orders)
        }
    )
    derivative_nodes = {
        orders: add_node("derivative", derivative_orders=orders) for orders in derivative_keys
    }

    edges: list[tuple[int, int]] = []
    roles: list[int] = []
    signs: list[float] = []

    def add_edge(source: int, target: int, role: str, *, sign: float = 1.0) -> None:
        edges.append((source, target))
        roles.append(LEGACY_CDR_EDGE_ROLE_TO_INDEX[role])
        signs.append(sign)

    for derivative_node in derivative_nodes.values():
        add_edge(field_node, derivative_node, "differentiate")

    root_node = add_node("root")
    for term in spec.equations[0].terms:
        term_node = add_node("term", term=term)
        for factor in term.factors:
            source = (
                derivative_nodes[factor.derivative_orders]
                if any(factor.derivative_orders)
                else field_node
            )
            add_edge(source, term_node, "factor")
        add_edge(term_node, root_node, "add", sign=1.0 if term.coefficient > 0.0 else -1.0)

    global_node = add_node("global")
    all_features = torch.tensor(rows, dtype=dtype, device=device)
    message_features = all_features[:-1]
    message_kinds = tuple(kinds[:-1])
    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long, device=device).T.contiguous()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
    pooled_mask = torch.tensor(
        [kind in {"field", "term"} for kind in message_kinds],
        dtype=torch.bool,
        device=device,
    )
    return LegacyCDRGraphData(
        all_node_features=all_features,
        node_features=message_features,
        node_kinds=message_kinds,
        edge_index=edge_index,
        edge_roles=torch.tensor(roles, dtype=torch.long, device=device),
        edge_signs=torch.tensor(signs, dtype=dtype, device=device),
        field_node_indices=torch.tensor([field_node], dtype=torch.long, device=device),
        pooled_node_mask=pooled_mask,
        global_node_index=global_node,
        conventions=conventions,
    )


def legacy_cdr_symmetric_row_normalized_adjacency(graph: LegacyCDRGraphData) -> Tensor:
    """Return ``D^-1(A+A^T+I)`` over message nodes only.

    The result is dense with shape ``[n_message_nodes,n_message_nodes]``. Support
    is symmetric before row normalization; row-normalized values need not form a
    symmetric matrix when degrees differ.
    """

    if not isinstance(graph, LegacyCDRGraphData):
        raise TypeError("graph must be LegacyCDRGraphData")
    n_nodes = graph.node_features.shape[0]
    adjacency = torch.eye(
        n_nodes,
        dtype=graph.node_features.dtype,
        device=graph.node_features.device,
    )
    if graph.edge_index.numel():
        source, target = graph.edge_index
        adjacency[source, target] = 1.0
        adjacency[target, source] = 1.0
    degree = adjacency.sum(dim=1, keepdim=True)
    if torch.any(degree <= 0.0).item():
        raise RuntimeError("self-loops must give every message node positive degree")
    normalized = adjacency / degree
    _require_finite_tensor(normalized, "legacy normalized adjacency")
    return normalized


def validate_legacy_cdr_graph_card_constants() -> None:
    """Guard the recovered 22-column partition against accidental edits."""

    widths = (
        LEGACY_CDR_GRAPH_KIND_SLICE.stop - LEGACY_CDR_GRAPH_KIND_SLICE.start,
        LEGACY_CDR_GRAPH_FIELD_SLICE.stop - LEGACY_CDR_GRAPH_FIELD_SLICE.start,
        LEGACY_CDR_GRAPH_DERIVATIVE_SLICE.stop - LEGACY_CDR_GRAPH_DERIVATIVE_SLICE.start,
        LEGACY_CDR_GRAPH_TERM_SLICE.stop - LEGACY_CDR_GRAPH_TERM_SLICE.start,
        LEGACY_CDR_GRAPH_LOCATION_SLICE.stop - LEGACY_CDR_GRAPH_LOCATION_SLICE.start,
    )
    if widths != (5, 8, 3, 3, 3) or sum(widths) != LEGACY_CDR_GRAPH_FEATURE_WIDTH:
        raise RuntimeError("legacy graph feature partition no longer matches V3")


validate_legacy_cdr_graph_card_constants()
