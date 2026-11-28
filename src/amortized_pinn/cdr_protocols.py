r"""Exact, testable protocol objects for the manuscript's scalar CDR studies.

This module contains no neural-network code. It records the seven operator
structures, the five-to-two split, the all-structure coefficient curriculum,
and the high-reaction deployment grid. Keeping these scientific choices in a
small pure module makes leakage and task-cardinality errors easy to test.

All coefficients and coordinates are nondimensional. Diffusion sampling and
jitter operate in :math:`\log_{10} D`; returned values are in physical
coefficient space.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import exp, isclose, isfinite, log
from typing import Literal

import torch
from numpy.random import Generator as NumPyGenerator

from .families import CDRCoefficients


class CDRStructure(StrEnum):
    """The seven non-empty subsets of advection, diffusion, and reaction."""

    CONVECTION = "convection"
    HEAT = "heat"
    REACTION = "reaction"
    CONVECTION_DIFFUSION = "convection_diffusion"
    FISHER_KPP = "fisher_kpp"
    ADVECTION_REACTION = "advection_reaction"
    ADR = "advection_diffusion_reaction"

    @property
    def active_axes(self) -> tuple[str, ...]:
        """Return active coefficient names in canonical ``a,D,r`` order."""

        axes: dict[CDRStructure, tuple[str, ...]] = {
            CDRStructure.CONVECTION: ("a",),
            CDRStructure.HEAT: ("D",),
            CDRStructure.REACTION: ("r",),
            CDRStructure.CONVECTION_DIFFUSION: ("a", "D"),
            CDRStructure.FISHER_KPP: ("D", "r"),
            CDRStructure.ADVECTION_REACTION: ("a", "r"),
            CDRStructure.ADR: ("a", "D", "r"),
        }
        return axes[self]


IN_SCOPE_TRAIN_STRUCTURES: tuple[CDRStructure, ...] = (
    CDRStructure.CONVECTION,
    CDRStructure.HEAT,
    CDRStructure.REACTION,
    CDRStructure.CONVECTION_DIFFUSION,
    CDRStructure.FISHER_KPP,
)
IN_SCOPE_HELD_STRUCTURES: tuple[CDRStructure, ...] = (
    CDRStructure.ADVECTION_REACTION,
    CDRStructure.ADR,
)
ALL_CDR_STRUCTURES: tuple[CDRStructure, ...] = (
    *IN_SCOPE_TRAIN_STRUCTURES,
    *IN_SCOPE_HELD_STRUCTURES,
)


@dataclass(frozen=True, slots=True)
class CDRAxisGrid:
    r"""One coefficient axis in its sampling coordinate.

    ``nodes`` and ``bounds`` are direct values for ``a`` and ``r`` and
    :math:`\log_{10}` values for ``D``. ``half_spacing`` has the same sampling
    units.
    """

    name: str
    nodes: tuple[float, ...]
    half_spacing: float
    bounds: tuple[float, float]
    logarithmic: bool = False

    def __post_init__(self) -> None:
        if self.name not in {"a", "D", "r"}:
            raise ValueError("CDR axis name must be one of 'a', 'D', or 'r'")
        if len(self.nodes) < 2 or tuple(sorted(self.nodes)) != self.nodes:
            raise ValueError("Axis nodes must be a sorted tuple with at least two values")
        if len(set(self.nodes)) != len(self.nodes):
            raise ValueError("Axis nodes must be unique")
        if self.half_spacing <= 0.0 or not isfinite(self.half_spacing):
            raise ValueError("half_spacing must be finite and positive")
        low, high = self.bounds
        if not isfinite(low) or not isfinite(high) or not low < high:
            raise ValueError("Axis bounds must be finite and increasing")
        if self.nodes[0] < low or self.nodes[-1] > high:
            raise ValueError("Axis nodes must lie inside bounds")


CDR_AXIS_GRIDS: dict[str, CDRAxisGrid] = {
    "a": CDRAxisGrid("a", (2.0, 4.5, 7.0, 9.5, 12.0), 1.25, (2.0, 12.0)),
    "D": CDRAxisGrid("D", (-3.0, -2.5, -2.0, -1.5, -1.0), 0.25, (-3.0, -1.0), logarithmic=True),
    "r": CDRAxisGrid("r", (1.0, 3.25, 5.5, 7.75, 10.0), 1.125, (1.0, 10.0)),
}

CurriculumMode = Literal["scheduled", "full_jitter", "grid_only"]


@dataclass(frozen=True, slots=True)
class CDRCurriculumConfig:
    """Coefficient-coverage schedule reported for the all-seven CDR study.

    Callers pass a zero-based Python loop index, which is converted to the
    submitted one-based iteration number before evaluating the schedule.
    """

    mode: CurriculumMode = "scheduled"
    hold_steps: int = 8_000
    full_coverage_step: int = 24_000
    total_steps: int = 30_000

    def __post_init__(self) -> None:
        if self.mode not in {"scheduled", "full_jitter", "grid_only"}:
            raise ValueError(f"Unknown curriculum mode {self.mode!r}")
        if not 0 <= self.hold_steps < self.full_coverage_step <= self.total_steps:
            raise ValueError("Require 0 <= hold < full_coverage <= total_steps")

    def radius(self, step: int) -> float:
        """Return jitter radius :math:`\rho` for one zero-based loop index."""

        if step < 0 or step >= self.total_steps:
            raise ValueError(f"step must lie in [0,{self.total_steps})")
        if self.mode == "grid_only":
            return 0.0
        if self.mode == "full_jitter":
            return 1.0
        iteration = step + 1
        if iteration < self.hold_steps:
            return 0.0
        if iteration >= self.full_coverage_step:
            return 1.0
        return (iteration - self.hold_steps) / (self.full_coverage_step - self.hold_steps)


@dataclass(frozen=True, slots=True)
class CDRInstance:
    """One structure-aligned CDR coefficient draw."""

    structure: CDRStructure
    advection: float | None = None
    diffusion: float | None = None
    reaction: float | None = None

    def __post_init__(self) -> None:
        values = {"a": self.advection, "D": self.diffusion, "r": self.reaction}
        present = tuple(name for name, value in values.items() if value is not None)
        if present != self.structure.active_axes:
            raise ValueError(
                f"Structure {self.structure.value} requires active axes "
                f"{self.structure.active_axes}, got {present}"
            )
        for name, value in values.items():
            if value is not None and (not isfinite(value) or value <= 0.0):
                raise ValueError(f"Active coefficient {name} must be finite and positive")

    @property
    def task_id(self) -> str:
        """Return a stable, coefficient-explicit task identity."""

        fields = [self.structure.value]
        if self.advection is not None:
            fields.append(f"a={self.advection:.12g}")
        if self.diffusion is not None:
            fields.append(f"D={self.diffusion:.12g}")
        if self.reaction is not None:
            fields.append(f"r={self.reaction:.12g}")
        return "::".join(fields)

    def coefficients(self) -> CDRCoefficients:
        """Convert to the family builder's coefficient object."""

        return CDRCoefficients(self.advection, self.diffusion, self.reaction)


def _draw_axis(axis: CDRAxisGrid, radius: float, generator: torch.Generator) -> float:
    """Draw one grid node plus clipped uniform jitter using a CPU RNG."""

    node_index = int(torch.randint(len(axis.nodes), (), generator=generator).item())
    value = axis.nodes[node_index]
    # The submitted sampler consumes this draw even at radius zero. Keeping the
    # stream position aligned is essential for scheduled/full/grid comparisons.
    unit = float(torch.rand((), generator=generator).item())
    value += (2.0 * unit - 1.0) * radius * axis.half_spacing
    value = min(max(value, axis.bounds[0]), axis.bounds[1])
    return 10.0**value if axis.logarithmic else value


def sample_cdr_instance(
    structure: CDRStructure,
    step: int,
    generator: torch.Generator,
    curriculum: CDRCurriculumConfig,
) -> CDRInstance:
    """Sample one coefficient instance for ``structure`` at a meta-step."""

    radius = curriculum.radius(step)
    values = {
        axis_name: _draw_axis(CDR_AXIS_GRIDS[axis_name], radius, generator)
        for axis_name in structure.active_axes
    }
    return CDRInstance(
        structure,
        advection=values.get("a"),
        diffusion=values.get("D"),
        reaction=values.get("r"),
    )


def sample_submitted_high_reaction_instance(
    structure: CDRStructure,
    step: int,
    generator: NumPyGenerator,
    curriculum: CDRCurriculumConfig,
) -> CDRInstance:
    """Sample one submitted all-seven task with a NumPy task stream.

    This is the compatibility sampler for fresh-seed reruns.  For every active
    coefficient it consumes one integer grid-node draw followed by one uniform
    jitter draw, including when the radius is zero.  The generic clean-room
    runner's torch-generator sampler remains :func:`sample_cdr_instance`.
    """

    if not isinstance(generator, NumPyGenerator):
        raise TypeError("generator must be numpy.random.Generator")
    radius = curriculum.radius(step)
    values: dict[str, float] = {}
    for axis_name in structure.active_axes:
        axis = CDR_AXIS_GRIDS[axis_name]
        node_index = int(generator.integers(0, len(axis.nodes)))
        jitter_unit = float(generator.uniform(-1.0, 1.0))
        value = axis.nodes[node_index] + jitter_unit * radius * axis.half_spacing
        value = min(max(value, axis.bounds[0]), axis.bounds[1])
        values[axis_name] = 10.0**value if axis.logarithmic else value
    return CDRInstance(
        structure,
        advection=values.get("a"),
        diffusion=values.get("D"),
        reaction=values.get("r"),
    )


def sample_submitted_high_reaction_group(
    step: int,
    generator: NumPyGenerator,
    curriculum: CDRCurriculumConfig,
) -> tuple[CDRInstance, ...]:
    """Draw one submitted task per structure in the fixed all-seven order."""

    return tuple(
        sample_submitted_high_reaction_instance(structure, step, generator, curriculum)
        for structure in ALL_CDR_STRUCTURES
    )


def sample_high_reaction_five_to_two_group(
    step: int,
    generator: NumPyGenerator,
    curriculum: CDRCurriculumConfig,
) -> tuple[CDRInstance, ...]:
    """Draw the prospective high-reaction five-structure training group.

    This reviewer-motivated extension first draws the complete seven-structure
    group in the recovered order, then returns only its first five tasks for
    the loss.  The AR and ADR coefficient draws are therefore consumed but
    never trained.  This keeps the common-five NumPy task stream paired
    step-by-step with the matched all-seven cohort.  It is a new experiment
    and is not part of the submitted high-reaction cohort.
    """

    all_seven = sample_submitted_high_reaction_group(step, generator, curriculum)
    common_five = all_seven[: len(IN_SCOPE_TRAIN_STRUCTURES)]
    if tuple(task.structure for task in common_five) != IN_SCOPE_TRAIN_STRUCTURES:
        raise RuntimeError("paired high-reaction draw order no longer starts with common five")
    return common_five


def sample_submitted_in_scope_group(
    generator: NumPyGenerator,
) -> tuple[CDRInstance, ...]:
    """Draw one submitted in-scope task per fixed training structure.

    Advection and reaction are uniform on ``[2,4]`` and ``[1,4]``;
    diffusion is log-uniform on ``[1e-3,1e-1]``.  Draws are consumed in each
    structure's canonical ``a,D,r`` active-axis order.
    """

    if not isinstance(generator, NumPyGenerator):
        raise TypeError("generator must be numpy.random.Generator")
    bounds = {"a": (2.0, 4.0), "D": (1.0e-3, 1.0e-1), "r": (1.0, 4.0)}
    instances: list[CDRInstance] = []
    for structure in IN_SCOPE_TRAIN_STRUCTURES:
        values: dict[str, float] = {}
        for axis_name in structure.active_axes:
            low, high = bounds[axis_name]
            if axis_name == "D":
                values[axis_name] = exp(float(generator.uniform(log(low), log(high))))
            else:
                values[axis_name] = float(generator.uniform(low, high))
        instances.append(
            CDRInstance(
                structure,
                advection=values.get("a"),
                diffusion=values.get("D"),
                reaction=values.get("r"),
            )
        )
    return tuple(instances)


def high_reaction_deployment_tasks(
    *,
    fisher_diffusion: float,
    adr_diffusion: float,
) -> tuple[CDRInstance, ...]:
    """Return the 12 held high-reaction tasks evaluated per trained seed.

    The submitted runs used ``r={8.5,9.5}``, ``a={4.5,9.5}`` for advection
    composites, and ``D=0.01`` for both diffusion-bearing structures. Arguments
    remain explicit so a non-paper protocol cannot silently inherit that value.
    """

    for name, value in (("fisher_diffusion", fisher_diffusion), ("adr_diffusion", adr_diffusion)):
        if not isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    tasks: list[CDRInstance] = []
    for reaction in (8.5, 9.5):
        tasks.append(CDRInstance(CDRStructure.REACTION, reaction=reaction))
        tasks.append(
            CDRInstance(
                CDRStructure.FISHER_KPP,
                diffusion=fisher_diffusion,
                reaction=reaction,
            )
        )
        for advection in (4.5, 9.5):
            tasks.append(
                CDRInstance(
                    CDRStructure.ADVECTION_REACTION,
                    advection=advection,
                    reaction=reaction,
                )
            )
            tasks.append(
                CDRInstance(
                    CDRStructure.ADR,
                    advection=advection,
                    diffusion=adr_diffusion,
                    reaction=reaction,
                )
            )
    if len(tasks) != 12 or len({task.task_id for task in tasks}) != 12:
        raise RuntimeError("High-reaction task construction violated the 12-task contract")
    return tuple(tasks)


def high_reaction_five_to_two_deployment_tasks(
    *,
    adr_diffusion: float,
) -> tuple[CDRInstance, ...]:
    """Return the eight prospective high-reaction held-structure tasks.

    The grid is the AR/ADR subset of the recovered 12-task high-reaction
    registry: ``r in {8.5,9.5}``, ``a in {4.5,9.5}``, and the supplied fixed
    diffusion for ADR.  Neither AR nor ADR is present in meta-training.
    """

    tasks = tuple(
        task
        for task in high_reaction_deployment_tasks(
            fisher_diffusion=adr_diffusion,
            adr_diffusion=adr_diffusion,
        )
        if task.structure in IN_SCOPE_HELD_STRUCTURES
    )
    if len(tasks) != 8 or len({task.task_id for task in tasks}) != 8:
        raise RuntimeError("High-reaction five-to-two registry must contain eight tasks")
    if {task.structure for task in tasks} != set(IN_SCOPE_HELD_STRUCTURES):
        raise RuntimeError("Five-to-two deployment registry must contain only AR and ADR")
    return tasks


def high_reaction_control_tasks() -> tuple[CDRInstance, ...]:
    """Return the ordered seven in-scope controls used by the scheduled cohort.

    These controls are distinct from the 12 high-reaction failure tasks.  They
    cover every non-empty CDR motif subset once at the recovered coefficient
    values ``a=6``, ``D=0.03``, and ``r=4.4`` whenever that motif is present.
    """

    return (
        CDRInstance(CDRStructure.CONVECTION, advection=6.0),
        CDRInstance(CDRStructure.HEAT, diffusion=3.0e-2),
        CDRInstance(CDRStructure.REACTION, reaction=4.4),
        CDRInstance(CDRStructure.CONVECTION_DIFFUSION, advection=6.0, diffusion=3.0e-2),
        CDRInstance(CDRStructure.FISHER_KPP, diffusion=3.0e-2, reaction=4.4),
        CDRInstance(CDRStructure.ADVECTION_REACTION, advection=6.0, reaction=4.4),
        CDRInstance(CDRStructure.ADR, advection=6.0, diffusion=3.0e-2, reaction=4.4),
    )


def in_scope_deployment_tasks() -> tuple[CDRInstance, ...]:
    """Return the ordered ten control and six held-structure submitted tasks."""

    return (
        CDRInstance(CDRStructure.CONVECTION, advection=2.5),
        CDRInstance(CDRStructure.CONVECTION, advection=3.5),
        CDRInstance(CDRStructure.HEAT, diffusion=3.0e-3),
        CDRInstance(CDRStructure.HEAT, diffusion=3.0e-2),
        CDRInstance(CDRStructure.REACTION, reaction=2.0),
        CDRInstance(CDRStructure.REACTION, reaction=3.5),
        CDRInstance(CDRStructure.CONVECTION_DIFFUSION, advection=3.0, diffusion=1.0e-2),
        CDRInstance(CDRStructure.CONVECTION_DIFFUSION, advection=3.5, diffusion=3.0e-2),
        CDRInstance(CDRStructure.FISHER_KPP, diffusion=1.0e-2, reaction=2.5),
        CDRInstance(CDRStructure.FISHER_KPP, diffusion=3.0e-2, reaction=3.5),
        CDRInstance(CDRStructure.ADVECTION_REACTION, advection=2.5, reaction=2.0),
        CDRInstance(CDRStructure.ADVECTION_REACTION, advection=3.5, reaction=3.5),
        CDRInstance(CDRStructure.ADVECTION_REACTION, advection=3.0, reaction=2.5),
        CDRInstance(CDRStructure.ADR, advection=2.5, diffusion=1.0e-2, reaction=2.0),
        CDRInstance(CDRStructure.ADR, advection=3.5, diffusion=3.0e-2, reaction=3.5),
        CDRInstance(CDRStructure.ADR, advection=3.0, diffusion=1.0e-2, reaction=2.5),
    )


def onset_deployment_tasks() -> tuple[CDRInstance, ...]:
    """Return the ordered 21-task submitted failure-onset registry."""

    return (
        CDRInstance(CDRStructure.CONVECTION, advection=2.6959132816394034),
        CDRInstance(CDRStructure.CONVECTION, advection=6.47982618492485),
        CDRInstance(CDRStructure.CONVECTION, advection=2.007859016392576),
        CDRInstance(CDRStructure.HEAT, diffusion=0.007527870322537172),
        CDRInstance(CDRStructure.HEAT, diffusion=0.0019859257873685882),
        CDRInstance(CDRStructure.HEAT, diffusion=0.030406650023157233),
        CDRInstance(CDRStructure.REACTION, reaction=8.496297037541728),
        CDRInstance(CDRStructure.REACTION, reaction=5.029898891724621),
        CDRInstance(CDRStructure.REACTION, reaction=3.2100465726572827),
        CDRInstance(
            CDRStructure.CONVECTION_DIFFUSION,
            advection=6.142668216904665,
            diffusion=0.04062735405681957,
        ),
        CDRInstance(
            CDRStructure.CONVECTION_DIFFUSION,
            advection=8.403211031733429,
            diffusion=0.05872953888211712,
        ),
        CDRInstance(
            CDRStructure.CONVECTION_DIFFUSION,
            advection=7.8453560275838985,
            diffusion=0.004240265669750329,
        ),
        CDRInstance(
            CDRStructure.FISHER_KPP,
            diffusion=0.017603294027000834,
            reaction=6.631625693798553,
        ),
        CDRInstance(
            CDRStructure.FISHER_KPP,
            diffusion=0.0034240621047302295,
            reaction=8.893923451499646,
        ),
        CDRInstance(
            CDRStructure.FISHER_KPP,
            diffusion=0.019586148206457137,
            reaction=6.3873460699335105,
        ),
        CDRInstance(
            CDRStructure.ADVECTION_REACTION,
            advection=9.483771886160069,
            reaction=9.554342137176054,
        ),
        CDRInstance(
            CDRStructure.ADVECTION_REACTION,
            advection=7.891546355985935,
            reaction=3.2031374250592233,
        ),
        CDRInstance(
            CDRStructure.ADVECTION_REACTION,
            advection=8.153644092000167,
            reaction=4.610137420055293,
        ),
        CDRInstance(
            CDRStructure.ADR,
            advection=5.9877651726034795,
            diffusion=0.002418905046318008,
            reaction=9.67672308338246,
        ),
        CDRInstance(
            CDRStructure.ADR,
            advection=4.607673175410205,
            diffusion=0.0394425394403989,
            reaction=2.5688940639603355,
        ),
        CDRInstance(
            CDRStructure.ADR,
            advection=7.3517799942415465,
            diffusion=0.0033691599564153987,
            reaction=9.003976942333157,
        ),
    )


def validate_cdr_protocol_constants() -> None:
    """Raise if a future edit violates paper-stated split/grid invariants."""

    if set(IN_SCOPE_TRAIN_STRUCTURES) & set(IN_SCOPE_HELD_STRUCTURES):
        raise RuntimeError("CDR train and held structure sets overlap")
    if set(ALL_CDR_STRUCTURES) != set(CDRStructure):
        raise RuntimeError("CDR split must cover all seven non-empty structures")
    if any(
        not {"a", "r"}.issubset(set(structure.active_axes))
        for structure in IN_SCOPE_HELD_STRUCTURES
    ):
        raise RuntimeError("Both held structures must combine advection and reaction")
    expected_diffusion = tuple(-3.0 + 0.5 * index for index in range(5))
    if not all(
        isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12)
        for actual, expected in zip(CDR_AXIS_GRIDS["D"].nodes, expected_diffusion, strict=True)
    ):
        raise RuntimeError("Diffusion grid no longer matches the paper")


validate_cdr_protocol_constants()
