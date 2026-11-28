"""Validated term-level intermediate representation for PDE residuals.

Coordinate and derivative conventions
-------------------------------------
``PDESpec.coordinate_names`` fixes coordinate order. Every factor's derivative
multi-index has that same length. For coordinates ``("x", "t")``, orders
``(2, 0)`` mean a second spatial derivative and ``(0, 1)`` a first time
derivative. Coefficients are scalar and must already follow the nondimensional or
dimensional convention of the enclosing specification.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class Factor:
    """One multiplicative field factor under a derivative multi-index.

    Parameters
    ----------
    field:
        Field name present in ``PDESpec.fields``.
    derivative_orders:
        Tuple with one non-negative integer per coordinate. Shape is
        ``[n_coordinates]`` conceptually.
    """

    field: str
    derivative_orders: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.field:
            raise ValueError("Factor.field must be non-empty")
        if not self.derivative_orders:
            raise ValueError("Factor.derivative_orders must be non-empty")
        if any(not isinstance(order, int) or order < 0 for order in self.derivative_orders):
            raise ValueError("Derivative orders must be non-negative integers")


@dataclass(frozen=True, slots=True)
class Term:
    """A scalar coefficient multiplied by zero or more field factors.

    A zero-factor term is a *constant* source. Spatially varying sources require
    a residual extension and must not be silently encoded as constants.
    """

    coefficient: float
    factors: tuple[Factor, ...] = ()
    label: str = ""

    def __post_init__(self) -> None:
        if not isfinite(self.coefficient):
            raise ValueError(f"Term coefficient must be finite, got {self.coefficient}")
        if self.coefficient == 0.0:
            raise ValueError("Zero-coefficient terms must be omitted from the IR")

    @property
    def arity(self) -> int:
        """Return the number of multiplicative factors."""

        return len(self.factors)

    @property
    def is_source(self) -> bool:
        """Return whether this is a spatially constant source term."""

        return not self.factors


@dataclass(frozen=True, slots=True)
class ResidualEquation:
    """One residual equation ``sum(terms) = 0`` associated with a target field."""

    name: str
    target_field: str
    terms: tuple[Term, ...]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("ResidualEquation.name must be non-empty")
        if not self.target_field:
            raise ValueError("ResidualEquation.target_field must be non-empty")
        if not self.terms:
            raise ValueError("A residual equation must contain at least one term")


@dataclass(frozen=True, slots=True)
class PDESpec:
    """Complete PDE description shared by descriptor and residual back-ends.

    Parameters
    ----------
    name:
        Human-readable family/instance name.
    coordinate_names:
        Ordered coordinate names. All supplied builders use ``("x", "t")``.
    fields:
        Ordered field names. This order defines columns of predictions with shape
        ``[n_points, n_fields]``.
    equations:
        Residual equations. Exactly one equation per field is required by the
        supplied hypernetwork readout.
    coefficient_values:
        Named positive/negative physical coefficients before residual expansion;
        used by the coefficient-vector descriptor. Units/convention are recorded
        in ``metadata``.
    active_motifs:
        Named structural motifs used to define presence masks/layouts.
    metadata:
        Audit metadata only; never changes numerical behavior implicitly.
    """

    name: str
    coordinate_names: tuple[str, ...]
    fields: tuple[str, ...]
    equations: tuple[ResidualEquation, ...]
    coefficient_values: Mapping[str, float] = field(default_factory=dict)
    active_motifs: frozenset[str] = frozenset()
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("PDESpec.name must be non-empty")
        if not self.coordinate_names or len(set(self.coordinate_names)) != len(
            self.coordinate_names
        ):
            raise ValueError("Coordinate names must be non-empty and unique")
        if not self.fields or len(set(self.fields)) != len(self.fields):
            raise ValueError("Field names must be non-empty and unique")
        if len(self.equations) != len(self.fields):
            raise ValueError("Exactly one residual equation per field is required")

        equation_targets = tuple(eq.target_field for eq in self.equations)
        if set(equation_targets) != set(self.fields):
            raise ValueError("Equation target fields must match PDESpec.fields exactly")

        n_coordinates = len(self.coordinate_names)
        for equation in self.equations:
            for term in equation.terms:
                for factor in term.factors:
                    if factor.field not in self.fields:
                        raise ValueError(f"Unknown field {factor.field!r} in {equation.name}")
                    if len(factor.derivative_orders) != n_coordinates:
                        raise ValueError(
                            f"Factor {factor.field!r} has {len(factor.derivative_orders)} "
                            f"orders; expected {n_coordinates}"
                        )
        for key, value in self.coefficient_values.items():
            if not key or not isfinite(value):
                raise ValueError(f"Invalid named coefficient {key!r}={value!r}")

        object.__setattr__(
            self,
            "coefficient_values",
            MappingProxyType(dict(self.coefficient_values)),
        )
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def field_index(self, field_name: str) -> int:
        """Return the prediction-column index for ``field_name``."""

        try:
            return self.fields.index(field_name)
        except ValueError as exc:
            raise KeyError(f"Unknown field {field_name!r}") from exc

    def equation_for_field(self, field_name: str) -> ResidualEquation:
        """Return the unique residual equation whose target is ``field_name``."""

        for equation in self.equations:
            if equation.target_field == field_name:
                return equation
        raise KeyError(f"No equation targets field {field_name!r}")


def factor(field: str, *orders: int) -> Factor:
    """Construct a factor with concise, validated derivative syntax."""

    return Factor(field=field, derivative_orders=tuple(orders))
