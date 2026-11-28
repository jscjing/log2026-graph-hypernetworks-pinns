"""Pure descriptor construction from the validated PDE intermediate representation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite, log10
from typing import Literal

import torch
from torch import Tensor

from .ir import PDESpec, Term


@dataclass(frozen=True, slots=True)
class ScalarStatistics:
    """Mean and positive standard deviation of one transformed active feature."""

    mean: float
    standard_deviation: float

    def __post_init__(self) -> None:
        if not isfinite(self.mean):
            raise ValueError("Feature mean must be finite")
        if not isfinite(self.standard_deviation) or self.standard_deviation <= 0.0:
            raise ValueError("Feature standard deviation must be finite and positive")

    def standardize(self, value: float) -> float:
        """Standardize one finite transformed scalar."""

        if not isfinite(value):
            raise ValueError("Cannot standardize a non-finite value")
        return (value - self.mean) / self.standard_deviation


TransformName = Literal["identity", "log10"]


@dataclass(frozen=True, slots=True)
class CoefficientSlot:
    """One named fixed-layout coefficient-vector slot."""

    name: str
    transform: TransformName = "identity"

    def apply(self, value: float) -> float:
        """Apply the configured transform with domain validation."""

        if not isfinite(value):
            raise ValueError(f"Coefficient {self.name!r} must be finite")
        if self.transform == "identity":
            return value
        if value <= 0.0:
            raise ValueError(f"Coefficient {self.name!r} must be positive for log10")
        return log10(value)


@dataclass(frozen=True, slots=True)
class CoefficientLayout:
    """Fixed union layout for a coefficient-vector descriptor."""

    slots: tuple[CoefficientSlot, ...]
    include_presence_mask: bool = False

    def __post_init__(self) -> None:
        names = tuple(slot.name for slot in self.slots)
        if not names or len(set(names)) != len(names):
            raise ValueError("Coefficient slot names must be non-empty and unique")

    @property
    def output_dimension(self) -> int:
        """Return vector length, including optional binary presence indicators."""

        multiplier = 2 if self.include_presence_mask else 1
        return multiplier * len(self.slots)


CDR_COEFFICIENT_LAYOUT = CoefficientLayout(
    slots=(
        CoefficientSlot("a", "identity"),
        CoefficientSlot("D", "log10"),
        CoefficientSlot("r", "identity"),
    )
)


def coefficient_vector(
    spec: PDESpec,
    layout: CoefficientLayout,
    statistics: Mapping[str, ScalarStatistics],
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Construct the paper's zero-filled fixed-layout vector.

    Active values are transformed and standardized with caller-provided training
    statistics. Missing slots become exactly zero *after standardization*. If
    ``layout.include_presence_mask`` is true, binary presence indicators are
    appended. This diagnostic was not evaluated in the submitted CDR/CCP study;
    it is evaluated only as a new control in the prospective Fisher experiment.

    Returns
    -------
    Tensor
        Shape ``[layout.output_dimension]``.
    """

    values: list[float] = []
    mask: list[float] = []
    for slot in layout.slots:
        is_present = slot.name in spec.coefficient_values
        mask.append(float(is_present))
        if not is_present:
            values.append(0.0)
            continue
        if slot.name not in statistics:
            raise KeyError(
                f"Missing active-value statistics for slot {slot.name!r}; "
                "do not invent paper statistics"
            )
        transformed = slot.apply(spec.coefficient_values[slot.name])
        values.append(statistics[slot.name].standardize(transformed))
    if layout.include_presence_mask:
        values.extend(mask)
    result = torch.tensor(values, dtype=dtype, device=device)
    _require_finite_tensor(result, "coefficient vector")
    return result


@dataclass(frozen=True, slots=True)
class TermSetData:
    """Global term-set features for permutation-invariant pooling.

    ``features`` has shape ``[n_terms, 4 + n_coordinates]`` with columns
    ``[sign(c), log10|c|, derivative_order_sum..., arity, source_flag]``.
    These base columns omit field identities and residual assignments.
    ``owned_term_set_data`` appends explicit ownership columns to this base.
    """

    features: Tensor
    n_fields: int

    def __post_init__(self) -> None:
        if self.features.ndim != 2 or self.features.shape[0] == 0:
            raise ValueError("Term-set features must have shape [n_terms, n_features]")
        if self.n_fields <= 0:
            raise ValueError("n_fields must be positive")
        _require_finite_tensor(self.features, "term-set features")


def _term_feature(term: Term, n_coordinates: int) -> list[float]:
    sign = 1.0 if term.coefficient > 0.0 else -1.0
    derivative_sums = [0.0] * n_coordinates
    for term_factor in term.factors:
        for axis, order in enumerate(term_factor.derivative_orders):
            derivative_sums[axis] += float(order)
    return [
        sign,
        log10(abs(term.coefficient)),
        *derivative_sums,
        float(term.arity),
        float(term.is_source),
    ]


def term_set_data(
    spec: PDESpec,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> TermSetData:
    """Lower all additive monomials to a global, permutation-invariant term set."""

    rows = [
        _term_feature(term, len(spec.coordinate_names))
        for equation in spec.equations
        for term in equation.terms
    ]
    return TermSetData(torch.tensor(rows, dtype=dtype, device=device), len(spec.fields))


def owned_term_set_data(
    spec: PDESpec,
    factor_vocabulary: tuple[tuple[str, tuple[int, ...]], ...],
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> TermSetData:
    """Encode monomial ownership without graph message passing.

    Returns floating features of shape ``[n_terms, 4 + n_coordinates +
    n_fields + len(factor_vocabulary)]``. Columns are the original term
    attributes, a target-equation one-hot in ``spec.fields`` order, then
    multiplicities of each ``(source_field, derivative_multi_index)`` factor.
    Derivative axes follow ``spec.coordinate_names``; coefficients retain the
    residual's sign and units through ``sign(c), log10(abs(c))``.

    The factor vocabulary must contain every factor in the declared family.
    Counts preserve products such as ``u*u`` and distinguish ``u_x*v`` from
    ``u*v_x``. Within this vocabulary, each row retains the full monomial and
    its target equation. No term ordering or graph adjacency is supplied.
    """

    factor_indices = {factor: index for index, factor in enumerate(factor_vocabulary)}
    if not factor_indices or len(factor_indices) != len(factor_vocabulary):
        raise ValueError("factor_vocabulary must be non-empty and unique")
    rows: list[list[float]] = []
    for equation in spec.equations:
        target = [0.0] * len(spec.fields)
        target[spec.field_index(equation.target_field)] = 1.0
        for term in equation.terms:
            counts = [0.0] * len(factor_vocabulary)
            for factor in term.factors:
                key = (factor.field, factor.derivative_orders)
                if key not in factor_indices:
                    raise ValueError(f"Factor {key!r} is outside factor_vocabulary")
                counts[factor_indices[key]] += 1.0
            rows.append(_term_feature(term, len(spec.coordinate_names)) + target + counts)
    return TermSetData(torch.tensor(rows, dtype=dtype, device=device), len(spec.fields))


NodeKind = Literal["field", "derivative", "term", "residual"]
EDGE_ROLE_TO_INDEX = {"differentiate": 0, "factor": 1, "add": 2}


@dataclass(frozen=True, slots=True)
class GraphFeatureSchema:
    """Fixed graph-node feature vocabulary shared across a PDE family.

    The vector layout is ``kind one-hot (4), field one-hot, derivative orders,
    term [sign, log10|c|, arity, source]``.
    """

    max_fields: int
    n_coordinates: int

    def __post_init__(self) -> None:
        if self.max_fields <= 0 or self.n_coordinates <= 0:
            raise ValueError("Graph schema dimensions must be positive")

    @property
    def node_feature_dimension(self) -> int:
        """Return the fixed node-feature width."""

        return 4 + self.max_fields + self.n_coordinates + 4


@dataclass(frozen=True, slots=True)
class OperatorGraphData:
    """Tensorized operator graph.

    Attributes
    ----------
    node_features:
        Float tensor ``[n_nodes, node_feature_dimension]``.
    edge_index:
        Directed IR edges before symmetrization, integer tensor ``[2,n_edges]``.
    edge_roles:
        Integers ``[n_edges]``: differentiate=0, factor=1, add=2. The minimal GNN
        intentionally ignores these roles as message channels.
    edge_signs:
        Add-edge coefficient signs and +1 for other roles, shape ``[n_edges]``.
    field_node_indices:
        One node index per field in ``spec.fields`` order, shape ``[n_fields]``.
    pooled_node_mask:
        Boolean mask selecting field and term nodes for the global graph readout.
    """

    node_features: Tensor
    edge_index: Tensor
    edge_roles: Tensor
    edge_signs: Tensor
    field_node_indices: Tensor
    pooled_node_mask: Tensor

    def __post_init__(self) -> None:
        n_nodes = self.node_features.shape[0]
        if self.node_features.ndim != 2 or n_nodes == 0:
            raise ValueError("node_features must have shape [n_nodes,n_features]")
        if self.edge_index.ndim != 2 or self.edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape [2,n_edges]")
        n_edges = self.edge_index.shape[1]
        if self.edge_roles.shape != (n_edges,) or self.edge_signs.shape != (n_edges,):
            raise ValueError("edge metadata must have shape [n_edges]")
        if self.field_node_indices.ndim != 1 or self.field_node_indices.numel() == 0:
            raise ValueError("field_node_indices must be a non-empty vector")
        if self.pooled_node_mask.shape != (n_nodes,) or self.pooled_node_mask.dtype != torch.bool:
            raise ValueError("pooled_node_mask must be bool with shape [n_nodes]")
        if self.edge_index.numel() and (
            self.edge_index.min().item() < 0 or self.edge_index.max().item() >= n_nodes
        ):
            raise ValueError("edge_index contains an out-of-range node")
        _require_finite_tensor(self.node_features, "graph node features")
        _require_finite_tensor(self.edge_signs, "graph edge signs")


def operator_graph_data(
    spec: PDESpec,
    schema: GraphFeatureSchema,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> OperatorGraphData:
    """Lower ``spec`` to the four-node-kind, three-edge-role operator graph."""

    if len(spec.fields) > schema.max_fields:
        raise ValueError(
            f"Spec has {len(spec.fields)} fields but schema supports {schema.max_fields}"
        )
    if len(spec.coordinate_names) != schema.n_coordinates:
        raise ValueError("Spec coordinate count does not match graph schema")

    kind_index = {"field": 0, "derivative": 1, "term": 2, "residual": 3}
    rows: list[list[float]] = []
    kinds: list[NodeKind] = []

    def add_node(
        kind: NodeKind,
        *,
        field_id: int | None = None,
        derivative_orders: tuple[int, ...] | None = None,
        term: Term | None = None,
    ) -> int:
        row = [0.0] * schema.node_feature_dimension
        row[kind_index[kind]] = 1.0
        field_offset = 4
        derivative_offset = field_offset + schema.max_fields
        term_offset = derivative_offset + schema.n_coordinates
        if field_id is not None:
            row[field_offset + field_id] = 1.0
        if derivative_orders is not None:
            for axis, order in enumerate(derivative_orders):
                row[derivative_offset + axis] = float(order)
        if term is not None:
            row[term_offset : term_offset + 4] = [
                1.0 if term.coefficient > 0.0 else -1.0,
                log10(abs(term.coefficient)),
                float(term.arity),
                float(term.is_source),
            ]
        index = len(rows)
        rows.append(row)
        kinds.append(kind)
        return index

    field_nodes: dict[str, int] = {}
    for field_id, field_name in enumerate(spec.fields):
        field_nodes[field_name] = add_node("field", field_id=field_id)

    derivative_keys = sorted(
        {
            (term_factor.field, term_factor.derivative_orders)
            for equation in spec.equations
            for term in equation.terms
            for term_factor in term.factors
            if any(term_factor.derivative_orders)
        },
        key=lambda item: (spec.field_index(item[0]), item[1]),
    )
    derivative_nodes: dict[tuple[str, tuple[int, ...]], int] = {}
    for field_name, orders in derivative_keys:
        derivative_nodes[(field_name, orders)] = add_node(
            "derivative", field_id=spec.field_index(field_name), derivative_orders=orders
        )

    edges: list[tuple[int, int]] = []
    roles: list[int] = []
    signs: list[float] = []

    def add_edge(source: int, target: int, role: str, sign: float = 1.0) -> None:
        edge = (source, target)
        # The manuscript does not define multigraph handling. Treat incidence as
        # binary; term arity separately preserves repeated-factor multiplicity.
        if edge in edges and roles[edges.index(edge)] == EDGE_ROLE_TO_INDEX[role]:
            return
        edges.append(edge)
        roles.append(EDGE_ROLE_TO_INDEX[role])
        signs.append(sign)

    for (field_name, _orders), derivative_node in derivative_nodes.items():
        add_edge(field_nodes[field_name], derivative_node, "differentiate")

    for equation in spec.equations:
        root = add_node("residual", field_id=spec.field_index(equation.target_field))
        for term in equation.terms:
            term_node = add_node("term", term=term)
            for term_factor in term.factors:
                if any(term_factor.derivative_orders):
                    source = derivative_nodes[(term_factor.field, term_factor.derivative_orders)]
                else:
                    source = field_nodes[term_factor.field]
                add_edge(source, term_node, "factor")
            add_edge(term_node, root, "add", 1.0 if term.coefficient > 0.0 else -1.0)

    edge_index = torch.tensor(edges, dtype=torch.long, device=device).T.contiguous()
    if not edges:
        edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
    pooled_mask = torch.tensor(
        [kind in {"field", "term"} for kind in kinds], dtype=torch.bool, device=device
    )
    return OperatorGraphData(
        node_features=torch.tensor(rows, dtype=dtype, device=device),
        edge_index=edge_index,
        edge_roles=torch.tensor(roles, dtype=torch.long, device=device),
        edge_signs=torch.tensor(signs, dtype=dtype, device=device),
        field_node_indices=torch.tensor(
            [field_nodes[name] for name in spec.fields], dtype=torch.long, device=device
        ),
        pooled_node_mask=pooled_mask,
    )


def symmetric_row_normalized_adjacency(graph: OperatorGraphData) -> Tensor:
    """Return dense symmetric row-normalized adjacency with self-loops.

    The result has shape ``[n_nodes,n_nodes]``. It is dense by design because the
    paper's operator graphs are tiny and correctness is easier to audit than a
    custom sparse kernel.
    """

    n_nodes = graph.node_features.shape[0]
    adjacency = torch.eye(
        n_nodes, dtype=graph.node_features.dtype, device=graph.node_features.device
    )
    if graph.edge_index.numel():
        source, target = graph.edge_index
        adjacency[source, target] = 1.0
        adjacency[target, source] = 1.0
    degree = adjacency.sum(dim=1, keepdim=True)
    if torch.any(degree <= 0.0):
        raise RuntimeError("Self-loops should make every graph degree positive")
    normalized = adjacency / degree
    _require_finite_tensor(normalized, "normalized adjacency")
    return normalized


def _require_finite_tensor(tensor: Tensor, name: str) -> None:
    if not torch.isfinite(tensor).all().item():
        raise FloatingPointError(f"{name} contains NaN or Inf")
