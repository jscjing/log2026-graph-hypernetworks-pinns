"""Hierarchical identities, deterministic seeds, and replication statistics.

The independent replication unit in the manuscripts is the *training seed*.
Several task deployments may share one meta-trained model, so treating every
task-by-seed row as an independent observation would be pseudoreplication. This
module enforces the following hierarchy:

1. deployment seeds are reduced within each task;
2. tasks are reduced with equal weight within each training seed;
3. training seeds are reduced with equal weight across the experiment arm.

Sample standard deviation is computed only across the resulting training-seed
values. Hit rate follows the same balanced hierarchy and therefore does not give
extra weight to a task merely because it has more deployment repetitions.

Time-to-target metrics need an additional rule: a failed deployment has no
finite time-to-target. It must remain missing rather than being replaced by the
optimization budget. :func:`aggregate_hit_conditioned_records` therefore
reduces successful values conditionally while retaining explicit hit counts and
rates at every level of the hierarchy.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Literal

ReducerName = Literal["mean", "median"]
SeedComponent = str | int

_MAX_DERIVED_SEED = 2**63 - 1
_SEED_DERIVATION_VERSION = "amortized-pinn-seed-v1"


def derive_seed(base_seed: int, *components: SeedComponent) -> int:
    """Derive a stable non-negative 63-bit seed with SHA256.

    Parameters
    ----------
    base_seed:
        Explicit non-negative root seed. Boolean values are rejected even though
        ``bool`` is a Python integer subtype.
    *components:
        Ordered, non-empty string or non-negative integer namespace components,
        such as ``("graph", 2, "held-task-4", 0)``. Component order is part of
        the identity.

    Returns
    -------
    int
        Deterministic seed in ``[0, 2**63 - 2]``, safe for PyTorch and NumPy seed
        interfaces that accept signed 64-bit values.

    Notes
    -----
    Python's built-in ``hash`` is intentionally not used because it is salted per
    process. Canonical JSON plus a version tag makes this derivation stable across
    processes and platforms while allowing an explicit future format migration.
    """

    _validate_seed("base_seed", base_seed)
    canonical_components: list[SeedComponent] = []
    for index, component in enumerate(components):
        if isinstance(component, bool) or not isinstance(component, str | int):
            raise TypeError(f"Seed component {index} must be a string or integer")
        if isinstance(component, str):
            if not component:
                raise ValueError(f"Seed component {index} must not be empty")
        elif component < 0:
            raise ValueError(f"Integer seed component {index} must be non-negative")
        canonical_components.append(component)
    payload = {
        "version": _SEED_DERIVATION_VERSION,
        "base_seed": base_seed,
        "components": canonical_components,
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    digest = hashlib.sha256(encoded).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) % _MAX_DERIVED_SEED


@dataclass(frozen=True, slots=True, order=True)
class RunIdentity:
    """Complete identity of one metric-producing deployment.

    ``training_seed`` identifies an independently initialized and trained model.
    ``task`` identifies a deployment problem evaluated with that model.
    ``deployment_seed`` identifies repeated deployment optimization or sampling
    for the same training model and task. None of these levels is silently
    collapsed in the raw record key.
    """

    experiment: str
    arm: str
    training_seed: int
    task: str
    deployment_seed: int

    def __post_init__(self) -> None:
        for name, value in (
            ("experiment", self.experiment),
            ("arm", self.arm),
            ("task", self.task),
        ):
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string")
        _validate_seed("training_seed", self.training_seed)
        _validate_seed("deployment_seed", self.deployment_seed)


@dataclass(frozen=True, slots=True)
class MetricRecord:
    """One finite scalar metric associated with a complete run identity.

    Parameters
    ----------
    identity:
        Experiment, arm, training seed, task, and deployment seed identity.
    metric:
        Non-empty metric name such as ``"oracle_best_rel_l2"``.
    value:
        Finite scalar value. Integers are converted to float; booleans are
        rejected.
    is_hit:
        Optional explicit threshold outcome for the *same deployment*. Hit
        semantics differ across paper experiments, so the statistics layer never
        guesses a threshold or lower/higher direction from ``value``.
    """

    identity: RunIdentity
    metric: str
    value: float
    is_hit: bool | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.identity, RunIdentity):
            raise TypeError("identity must be a RunIdentity")
        if not isinstance(self.metric, str) or not self.metric:
            raise ValueError("metric must be a non-empty string")
        if isinstance(self.value, bool) or not isinstance(self.value, int | float):
            raise TypeError("value must be a finite real scalar, not bool")
        numeric_value = float(self.value)
        if not isfinite(numeric_value):
            raise ValueError("value must be finite")
        if self.is_hit is not None and not isinstance(self.is_hit, bool):
            raise TypeError("is_hit must be bool or None")
        object.__setattr__(self, "value", numeric_value)


@dataclass(frozen=True, slots=True)
class HitConditionedMetricRecord:
    """One non-negative metric observed only when a deployment succeeds.

    This record is intended for time-to-target quantities such as ``n_tau``.
    ``value`` is a finite, non-negative scalar when ``is_hit`` is true and must
    be ``None`` when ``is_hit`` is false. In particular, a failed deployment
    must not be assigned its maximum optimization step.
    """

    identity: RunIdentity
    metric: str
    value: float | None
    is_hit: bool

    def __post_init__(self) -> None:
        if not isinstance(self.identity, RunIdentity):
            raise TypeError("identity must be a RunIdentity")
        if not isinstance(self.metric, str) or not self.metric:
            raise ValueError("metric must be a non-empty string")
        if not isinstance(self.is_hit, bool):
            raise TypeError("is_hit must be bool")
        if not self.is_hit:
            if self.value is not None:
                raise ValueError("A failed deployment must have value=None")
            return
        if self.value is None:
            raise ValueError("A successful deployment must have a finite value")
        if isinstance(self.value, bool) or not isinstance(self.value, int | float):
            raise TypeError("value must be a finite non-negative real scalar or None")
        numeric_value = float(self.value)
        if not isfinite(numeric_value) or numeric_value < 0.0:
            raise ValueError("Successful value must be finite and non-negative")
        object.__setattr__(self, "value", numeric_value)


@dataclass(frozen=True, slots=True)
class TaskAggregate:
    """Deployment-seed reduction for one task under one training seed."""

    task: str
    value: float
    hit_rate: float | None
    n_deployments: int


@dataclass(frozen=True, slots=True)
class TrainingSeedAggregate:
    """Equal-task reduction for one independently trained model."""

    training_seed: int
    value: float
    hit_rate: float | None
    tasks: tuple[TaskAggregate, ...]


@dataclass(frozen=True, slots=True)
class AggregateSummary:
    """Balanced aggregate for one experiment/arm/metric group.

    ``sample_standard_deviation`` is the Bessel-corrected sample standard
    deviation across training-seed aggregates and is ``None`` for one seed.
    ``hit_rate`` is ``None`` when the input records do not contain explicit hit
    labels.
    """

    experiment: str
    arm: str
    metric: str
    reducer: ReducerName
    value: float
    sample_standard_deviation: float | None
    hit_rate: float | None
    training_seeds: tuple[TrainingSeedAggregate, ...]

    @property
    def n_training_seeds(self) -> int:
        """Return the number of independent training replications."""

        return len(self.training_seeds)


@dataclass(frozen=True, slots=True)
class HitConditionedTaskAggregate:
    """Median successful value and hit counts for one task.

    ``denominator`` counts deployment repetitions and ``numerator`` counts the
    subset that reached the target. ``value`` is the median over that successful
    subset, or ``None`` when ``numerator`` is zero.
    """

    task: str
    value: float | None
    numerator: int
    denominator: int
    hit_rate: float


@dataclass(frozen=True, slots=True)
class HitConditionedTrainingSeedAggregate:
    """Equal-task conditional median for one independently trained model."""

    training_seed: int
    value: float | None
    numerator: int
    denominator: int
    hit_rate: float
    tasks: tuple[HitConditionedTaskAggregate, ...]


@dataclass(frozen=True, slots=True)
class HitConditionedAggregateSummary:
    """Hierarchical median among hits with an auditable success denominator.

    Successful deployment values are reduced in this order: median within each
    task, median across hit-containing tasks within a training seed, and median
    across hit-containing independent training seeds. An all-failure group has
    ``value=None``. ``sample_standard_deviation`` is computed only across the
    finite training-seed conditional medians and is therefore ``None`` for fewer
    than two hit-containing seeds.

    All tasks and seeds must use the same number of deployment repetitions. As
    a result, ``hit_rate == numerator / denominator`` also gives every task and
    independent seed equal weight.
    """

    experiment: str
    arm: str
    metric: str
    reducer: Literal["median"]
    value: float | None
    sample_standard_deviation: float | None
    numerator: int
    denominator: int
    hit_rate: float
    training_seeds: tuple[HitConditionedTrainingSeedAggregate, ...]

    @property
    def n_training_seeds(self) -> int:
        """Return the number of independent training replications."""

        return len(self.training_seeds)


def aggregate_metric_group(
    records: Sequence[MetricRecord] | Iterable[MetricRecord],
    *,
    reducer: ReducerName = "mean",
) -> AggregateSummary:
    """Aggregate one homogeneous experiment/arm/metric group hierarchically.

    All training seeds must contain the same task set, and every task must have
    the same number of deployment repetitions across training seeds. These
    balance checks prevent a silently changing evaluation protocol. Deployment
    seed *values* may differ because they may be SHA-derived from the training
    seed; only their count must agree.

    Duplicate ``(RunIdentity, metric)`` keys, non-finite values, mixed hit-label
    availability, heterogeneous groups, or unbalanced task designs raise.
    """

    materialized = tuple(records)
    if not materialized:
        raise ValueError("At least one MetricRecord is required")
    _validate_unique_records(materialized)
    reduce_values = _reducer(reducer)

    group_keys = {
        (record.identity.experiment, record.identity.arm, record.metric) for record in materialized
    }
    if len(group_keys) != 1:
        raise ValueError("aggregate_metric_group requires one experiment/arm/metric group")
    experiment, arm, metric = next(iter(group_keys))

    hit_availability = {record.is_hit is not None for record in materialized}
    if len(hit_availability) != 1:
        raise ValueError("Hit labels must be present for every record or for none")
    has_hits = hit_availability == {True}

    nested: dict[int, dict[str, list[MetricRecord]]] = defaultdict(lambda: defaultdict(list))
    for record in materialized:
        nested[record.identity.training_seed][record.identity.task].append(record)

    training_seed_ids = sorted(nested)
    expected_tasks = set(nested[training_seed_ids[0]])
    expected_deployment_counts = {
        task: len(nested[training_seed_ids[0]][task]) for task in expected_tasks
    }
    training_aggregates: list[TrainingSeedAggregate] = []
    for training_seed in training_seed_ids:
        task_records = nested[training_seed]
        if set(task_records) != expected_tasks:
            raise ValueError("Every training seed must evaluate the same task set")
        task_aggregates: list[TaskAggregate] = []
        for task in sorted(task_records):
            deployments = sorted(
                task_records[task], key=lambda record: record.identity.deployment_seed
            )
            if len(deployments) != expected_deployment_counts[task]:
                raise ValueError(
                    "Every training seed must use the same deployment count for each task"
                )
            task_value = reduce_values([record.value for record in deployments])
            task_hit_rate = (
                statistics.fmean(float(record.is_hit) for record in deployments)
                if has_hits
                else None
            )
            task_aggregates.append(
                TaskAggregate(
                    task=task,
                    value=task_value,
                    hit_rate=task_hit_rate,
                    n_deployments=len(deployments),
                )
            )
        seed_value = reduce_values([aggregate.value for aggregate in task_aggregates])
        seed_hit_rate = (
            statistics.fmean(
                _required_hit_rate(aggregate.hit_rate) for aggregate in task_aggregates
            )
            if has_hits
            else None
        )
        training_aggregates.append(
            TrainingSeedAggregate(
                training_seed=training_seed,
                value=seed_value,
                hit_rate=seed_hit_rate,
                tasks=tuple(task_aggregates),
            )
        )

    independent_values = [aggregate.value for aggregate in training_aggregates]
    value = reduce_values(independent_values)
    sample_standard_deviation = (
        statistics.stdev(independent_values) if len(independent_values) >= 2 else None
    )
    hit_rate = (
        statistics.fmean(
            _required_hit_rate(aggregate.hit_rate) for aggregate in training_aggregates
        )
        if has_hits
        else None
    )
    _validate_finite_aggregate("aggregate value", value)
    if sample_standard_deviation is not None:
        _validate_finite_aggregate("sample standard deviation", sample_standard_deviation)
    if hit_rate is not None:
        _validate_finite_aggregate("hit rate", hit_rate)
        if not 0.0 <= hit_rate <= 1.0:
            raise RuntimeError("Hierarchical hit rate is outside [0,1]")
    return AggregateSummary(
        experiment=experiment,
        arm=arm,
        metric=metric,
        reducer=reducer,
        value=value,
        sample_standard_deviation=sample_standard_deviation,
        hit_rate=hit_rate,
        training_seeds=tuple(training_aggregates),
    )


def aggregate_records(
    records: Sequence[MetricRecord] | Iterable[MetricRecord],
    *,
    reducer: ReducerName = "mean",
) -> tuple[AggregateSummary, ...]:
    """Aggregate any number of experiment/arm/metric groups in stable order."""

    materialized = tuple(records)
    if not materialized:
        raise ValueError("At least one MetricRecord is required")
    _validate_unique_records(materialized)
    groups: dict[tuple[str, str, str], list[MetricRecord]] = defaultdict(list)
    for record in materialized:
        key = (record.identity.experiment, record.identity.arm, record.metric)
        groups[key].append(record)
    return tuple(aggregate_metric_group(groups[key], reducer=reducer) for key in sorted(groups))


def aggregate_hit_conditioned_metric_group(
    records: Sequence[HitConditionedMetricRecord] | Iterable[HitConditionedMetricRecord],
) -> HitConditionedAggregateSummary:
    """Aggregate one time-to-target group without imputing failed deployments.

    The design must be balanced: every independent training seed evaluates the
    same task set, and every task has the same number of deployment repetitions.
    Successful values are reduced by median at the deployment, task, and
    independent-seed levels. Failed values remain ``None`` and contribute only
    to the explicit hit numerator and denominator.

    Parameters
    ----------
    records:
        Homogeneous records for one experiment, arm, and metric. Each identity
        retains the training seed, task, and deployment seed.

    Returns
    -------
    HitConditionedAggregateSummary
        Conditional median, sample standard deviation across hit-containing
        training seeds, and exact hit counts/rate. An all-failure group has a
        missing conditional median and a zero hit rate.
    """

    materialized = tuple(records)
    if not materialized:
        raise ValueError("At least one HitConditionedMetricRecord is required")
    _validate_unique_hit_conditioned_records(materialized)
    group_keys = {
        (record.identity.experiment, record.identity.arm, record.metric) for record in materialized
    }
    if len(group_keys) != 1:
        raise ValueError(
            "aggregate_hit_conditioned_metric_group requires one experiment/arm/metric group"
        )
    experiment, arm, metric = next(iter(group_keys))

    nested: dict[int, dict[str, list[HitConditionedMetricRecord]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for record in materialized:
        nested[record.identity.training_seed][record.identity.task].append(record)

    training_seed_ids = sorted(nested)
    expected_tasks = set(nested[training_seed_ids[0]])
    expected_repetitions = len(nested[training_seed_ids[0]][next(iter(expected_tasks))])
    if expected_repetitions <= 0:
        raise RuntimeError("Internal error: a task has no deployment records")

    training_aggregates: list[HitConditionedTrainingSeedAggregate] = []
    for training_seed in training_seed_ids:
        task_records = nested[training_seed]
        if set(task_records) != expected_tasks:
            raise ValueError("Every training seed must evaluate the same task set")
        task_aggregates: list[HitConditionedTaskAggregate] = []
        for task in sorted(task_records):
            deployments = sorted(
                task_records[task], key=lambda record: record.identity.deployment_seed
            )
            if len(deployments) != expected_repetitions:
                raise ValueError("Every task and training seed must use the same deployment count")
            successful_values = [
                _required_success_value(record) for record in deployments if record.is_hit
            ]
            numerator = len(successful_values)
            denominator = len(deployments)
            task_aggregates.append(
                HitConditionedTaskAggregate(
                    task=task,
                    value=_median_or_none(successful_values),
                    numerator=numerator,
                    denominator=denominator,
                    hit_rate=numerator / denominator,
                )
            )

        seed_values = [
            aggregate.value for aggregate in task_aggregates if aggregate.value is not None
        ]
        seed_numerator = sum(aggregate.numerator for aggregate in task_aggregates)
        seed_denominator = sum(aggregate.denominator for aggregate in task_aggregates)
        training_aggregates.append(
            HitConditionedTrainingSeedAggregate(
                training_seed=training_seed,
                value=_median_or_none(seed_values),
                numerator=seed_numerator,
                denominator=seed_denominator,
                hit_rate=seed_numerator / seed_denominator,
                tasks=tuple(task_aggregates),
            )
        )

    independent_values = [
        aggregate.value for aggregate in training_aggregates if aggregate.value is not None
    ]
    numerator = sum(aggregate.numerator for aggregate in training_aggregates)
    denominator = sum(aggregate.denominator for aggregate in training_aggregates)
    value = _median_or_none(independent_values)
    sample_standard_deviation = (
        statistics.stdev(independent_values) if len(independent_values) >= 2 else None
    )
    if value is not None:
        _validate_finite_aggregate("conditional aggregate value", value)
    if sample_standard_deviation is not None:
        _validate_finite_aggregate(
            "conditional sample standard deviation", sample_standard_deviation
        )
    return HitConditionedAggregateSummary(
        experiment=experiment,
        arm=arm,
        metric=metric,
        reducer="median",
        value=value,
        sample_standard_deviation=sample_standard_deviation,
        numerator=numerator,
        denominator=denominator,
        hit_rate=numerator / denominator,
        training_seeds=tuple(training_aggregates),
    )


def aggregate_hit_conditioned_records(
    records: Sequence[HitConditionedMetricRecord] | Iterable[HitConditionedMetricRecord],
) -> tuple[HitConditionedAggregateSummary, ...]:
    """Aggregate multiple hit-conditioned groups in stable key order."""

    materialized = tuple(records)
    if not materialized:
        raise ValueError("At least one HitConditionedMetricRecord is required")
    _validate_unique_hit_conditioned_records(materialized)
    groups: dict[tuple[str, str, str], list[HitConditionedMetricRecord]] = defaultdict(list)
    for record in materialized:
        key = (record.identity.experiment, record.identity.arm, record.metric)
        groups[key].append(record)
    return tuple(aggregate_hit_conditioned_metric_group(groups[key]) for key in sorted(groups))


def _reducer(name: ReducerName) -> Callable[[Sequence[float]], float]:
    if name == "mean":
        return statistics.fmean
    if name == "median":
        return statistics.median
    raise ValueError("reducer must be 'mean' or 'median'")


def _validate_unique_records(records: Sequence[MetricRecord]) -> None:
    seen: set[tuple[RunIdentity, str]] = set()
    for index, record in enumerate(records):
        if not isinstance(record, MetricRecord):
            raise TypeError(f"records[{index}] must be a MetricRecord")
        key = (record.identity, record.metric)
        if key in seen:
            raise ValueError(f"Duplicate metric key: {record.identity!r}, metric={record.metric!r}")
        seen.add(key)


def _validate_unique_hit_conditioned_records(
    records: Sequence[HitConditionedMetricRecord],
) -> None:
    """Validate record types and reject repeated deployment/metric identities."""

    seen: set[tuple[RunIdentity, str]] = set()
    for index, record in enumerate(records):
        if not isinstance(record, HitConditionedMetricRecord):
            raise TypeError(f"records[{index}] must be a HitConditionedMetricRecord")
        key = (record.identity, record.metric)
        if key in seen:
            raise ValueError(
                f"Duplicate hit-conditioned metric key: {record.identity!r}, "
                f"metric={record.metric!r}"
            )
        seen.add(key)


def _required_success_value(record: HitConditionedMetricRecord) -> float:
    """Return a successful value after enforcing the record invariant."""

    if not record.is_hit or record.value is None:
        raise RuntimeError("Internal error: successful record has no value")
    return record.value


def _median_or_none(values: Sequence[float]) -> float | None:
    """Return a finite median, preserving an empty successful set as missing."""

    if not values:
        return None
    result = float(statistics.median(values))
    _validate_finite_aggregate("conditional median", result)
    return result


def _validate_seed(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, not bool")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")


def _required_hit_rate(value: float | None) -> float:
    if value is None:
        raise RuntimeError("Internal error: required hit rate is absent")
    return value


def _validate_finite_aggregate(name: str, value: float) -> None:
    if not isfinite(value):
        raise FloatingPointError(f"{name} is not finite")
