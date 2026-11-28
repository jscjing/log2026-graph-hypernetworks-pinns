"""Aggregate matched Fisher depths over seeds and render compact scientific plots.

Scalar uncertainty is sample standard deviation across independent seeds after
equal averaging over held cases and fields. H1 error maps average absolute
errors, not signed predictions. All field coordinates are nondimensional.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from numpy.typing import NDArray

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from .fisher_hop_plots import COLORS, field_figure
from .fisher_hop_replication import SEEDS
from .fisher_hop_sweep import DEPTHS, _write_json


def metric_cube(
    summaries: list[dict[str, Any]], metric: str
) -> tuple[NDArray[np.float64], list[int]]:
    """Return [seed, depth, checkpoint] equal-case means and checkpoint steps.

    Each stored relative L2 already equally averages u and v. Residual MSE
    equally averages both equations. Require all declared seeds/depths/cases
    and matching inference depths; partial evidence cannot enter a final plot.
    """
    if [summary["seed"] for summary in summaries] != list(SEEDS):
        raise ValueError("Expected the five declared seeds in protocol order")
    steps = [row["step"] for row in summaries[0]["results"][0]["deployments"][0]["measurements"]]
    values = np.empty((len(SEEDS), len(DEPTHS), len(steps)), dtype=np.float64)
    for seed_index, summary in enumerate(summaries):
        if summary["status"] != "complete":
            raise ValueError("All seed runs must be complete")
        records = sorted(summary["results"], key=lambda row: row["train_depth"])
        if [record["train_depth"] for record in records] != list(DEPTHS):
            raise ValueError("Each seed must contain all five depths")
        for depth_index, record in enumerate(records):
            if record["status"] != "complete" or record["read_depth"] != record["train_depth"]:
                raise ValueError("Require completed, matched-depth records")
            cases = record["deployments"]
            if [case["case"] for case in cases] != ["H1", "H2", "H3", "H4"]:
                raise ValueError("Every depth must contain H1-H4")
            if any([row["step"] for row in case["measurements"]] != steps for case in cases):
                raise ValueError("Measurement checkpoints must align")
            values[seed_index, depth_index] = np.mean(
                [[row[metric] for row in case["measurements"]] for case in cases], axis=0
            )
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Error and loss measurements must be finite and nonnegative")
    return values, steps


def summarize_metric(values: NDArray[np.float64]) -> dict[str, Any]:
    """Compute mean, sample SD and paired improvements relative to depth two.

    Input axes are [seed, depth, checkpoint]. Positive paired improvement
    means that a depth has lower error than depth two in the same seed.
    """
    paired = values[:, 1:2, :] - values
    return {
        "per_seed": values.tolist(),
        "mean": values.mean(axis=0).tolist(),
        "sample_sd": values.std(axis=0, ddof=1).tolist(),
        "paired_improvement_over_depth2_mean": paired.mean(axis=0).tolist(),
        "paired_improvement_over_depth2_sd": paired.std(axis=0, ddof=1).tolist(),
    }


def metric_figure(values: NDArray[np.float64], steps: list[int], label: str) -> Figure:
    """Plot five seed trajectories, means and sample-SD whiskers at each step."""
    figure, axes = plt.subplots(
        1, len(steps), figsize=(3.6 * len(steps), 3.1), layout="constrained", squeeze=False
    )
    for step_index, step in enumerate(steps):
        axis = axes[0, step_index]
        panel = values[:, :, step_index]
        mean, spread = panel.mean(axis=0), panel.std(axis=0, ddof=1)
        for seed_index, seed in enumerate(SEEDS):
            axis.plot(
                DEPTHS,
                panel[seed_index],
                color=COLORS[seed_index],
                alpha=0.5,
                lw=0.85,
                marker="o",
                markersize=2.5,
                label=f"Seed {seed}",
            )
        axis.errorbar(
            DEPTHS,
            mean,
            yerr=spread,
            color="#172538",
            lw=1.7,
            marker="o",
            markersize=4.5,
            capsize=3,
            label="Mean ± SD",
            zorder=5,
        )
        axis.set_title(f"{step:,} adaptation steps", loc="left", fontsize=10, pad=9)
        axis.set(xlabel="Message-passing rounds", ylabel=label, xticks=DEPTHS)
        axis.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
        axis.grid(axis="y", color="#e5e7eb", lw=0.6)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=8)
    figure.legend(
        *axes[0, -1].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=6,
        frameon=False,
        fontsize=8,
    )
    return figure


def mean_absolute_errors(
    predictions: NDArray[np.floating], reference: NDArray[np.floating]
) -> NDArray[np.float64]:
    """Average |prediction-reference| over seeds, with no cancellation.

    Predictions: [seed, depth, checkpoint, time, space, field]. Reference:
    [time, space, field]. Returns [depth, checkpoint, time, space, field].
    """
    if predictions.ndim != 6 or predictions.shape[-3:] != reference.shape:
        raise ValueError("Prediction/reference field axes do not align")
    if not np.isfinite(predictions).all() or not np.isfinite(reference).all():
        raise ValueError("Field maps must contain finite values")
    return np.abs(predictions.astype(np.float64) - reference).mean(axis=0)


def truth_error_figure(
    reference: NDArray[np.floating],
    errors: NDArray[np.float64],
    x: NDArray[np.floating],
    t: NDArray[np.floating],
) -> Figure:
    """Place H1 truth beside five seed-mean error maps at one checkpoint.

    Reference axes: [time, space, field]; errors: [depth, time, space, field].
    Reference and error bars are separate and vertical. Each field's five error
    panels share a linear scale from zero to their common maximum. No smoothing.
    """
    figure = plt.figure(figsize=(12.4, 4.15), layout="constrained")
    grid = figure.add_gridspec(2, 9, width_ratios=[1, 0.045, 0.4, 1, 1, 1, 1, 1, 0.045])
    extent = (float(x[0]), float(x[-1]), float(t[0]), float(t[-1]))
    for field_index, name in enumerate(("u", "v")):
        truth = reference[..., field_index]
        axis = figure.add_subplot(grid[field_index, 0])
        rendered_truth = axis.imshow(
            truth,
            origin="lower",
            extent=extent,
            aspect="auto",
            cmap="rainbow",
            interpolation="nearest",
            vmin=float(truth.min()),
            vmax=float(truth.max()),
        )
        axis.set(xlabel="x", ylabel=f"{name}\nt")
        if field_index == 0:
            axis.set_title("Ground truth", fontsize=10)
        axis.tick_params(labelsize=8)
        value_bar = figure.colorbar(rendered_truth, cax=figure.add_subplot(grid[field_index, 1]))
        value_bar.set_label("Field value", fontsize=8)
        value_bar.ax.tick_params(labelsize=7)
        maximum = max(float(errors[..., field_index].max()), np.finfo(np.float32).eps)
        for depth_index, depth in enumerate(DEPTHS):
            axis = figure.add_subplot(grid[field_index, depth_index + 3])
            rendered_error = axis.imshow(
                errors[depth_index, ..., field_index],
                origin="lower",
                extent=extent,
                aspect="auto",
                cmap="rainbow",
                interpolation="nearest",
                vmin=0.0,
                vmax=maximum,
            )
            axis.set(xlabel="x", yticks=[])
            if field_index == 0:
                axis.set_title(f"{depth} hop" if depth == 1 else f"{depth} hops", fontsize=10)
            axis.tick_params(labelsize=8)
        error_bar = figure.colorbar(rendered_error, cax=figure.add_subplot(grid[field_index, -1]))
        error_bar.set_label("Mean absolute error", fontsize=8)
        error_bar.ax.tick_params(labelsize=7)
    return figure


def load_field_arrays(output: Path) -> dict[str, np.ndarray]:
    """Load aligned H1 display arrays, preserving [seed, depth, step, t, x, field]."""
    predictions = []
    common = None
    for seed in SEEDS:
        seed_fields = []
        for depth in DEPTHS:
            with np.load(output / f"seed-{seed}" / f"depth-{depth}-H1-fields.npz") as data:
                if int(data["seed"]) != seed or int(data["train_depth"]) != depth:
                    raise ValueError("Stored field identity differs from its selected seed/depth")
                if int(data["read_depth"]) != depth:
                    raise ValueError("Field plots require matched training/inference depth")
                selected = {key: data[key] for key in ("steps", "x", "t", "reference")}
                if common is None:
                    common = selected
                elif any(not np.array_equal(common[key], selected[key]) for key in common):
                    raise ValueError("All field panels require identical grids and references")
                seed_fields.append(data["predictions"])
        predictions.append(np.stack(seed_fields))
    assert common is not None
    return {**common, "predictions": np.stack(predictions)}


def render_ensemble(output: Path, destination: Path | None = None) -> Path:
    """Read the complete five-seed cohort and save figures, statistics and captions.

    The destination must be new. This function does not change input records.
    Full-grid scalar metrics and downsampled display fields remain distinct.
    """
    summaries = [
        json.loads((output / f"seed-{seed}" / "summary.json").read_text()) for seed in SEEDS
    ]
    error_values, steps = metric_cube(summaries, "relative_l2")
    loss_values, loss_steps = metric_cube(summaries, "physics_loss")
    arrays = load_field_arrays(output)
    if steps != loss_steps or steps != arrays["steps"].tolist():
        raise ValueError("Metric and field checkpoints differ")
    errors = mean_absolute_errors(arrays["predictions"], arrays["reference"])
    destination = destination or output / "figures"
    destination.mkdir(parents=True, exist_ok=False)
    statistics = {
        "seeds": SEEDS,
        "depths": DEPTHS,
        "steps": steps,
        "relative_l2": summarize_metric(error_values),
        "physics_loss": summarize_metric(loss_values),
    }
    _write_json(destination / "statistics.json", statistics, exclusive=True)
    figures = {
        "accuracy": metric_figure(error_values, steps, "Relative $L_2$ error"),
        "physics_loss": metric_figure(loss_values, steps, "Residual MSE"),
    }
    for step_index, step in enumerate(steps):
        figures[f"H1_error_step{step:04d}"] = truth_error_figure(
            arrays["reference"], errors[:, step_index], arrays["x"], arrays["t"]
        )
    fields = [
        {
            "reference": arrays["reference"],
            "x": arrays["x"],
            "t": arrays["t"],
            "final": arrays["predictions"][0, index, -1],
            "train_depth": np.array(depth),
        }
        for index, depth in enumerate(DEPTHS)
    ]
    figures["H1_seed101_final_fields"] = field_figure(fields, absolute_error=False)
    for name, figure in figures.items():
        figure.savefig(destination / f"{name}.png", dpi=170, facecolor="white")
        figure.savefig(destination / f"{name}.pdf", facecolor="white")
        plt.close(figure)
    lines = [
        "# Fisher matched-depth replication",
        "",
        "Seeds 101, 202, 303, 404, 505. Training and inference use the same depth.",
        "",
    ]
    for key, title in (("relative_l2", "Relative L2 error"), ("physics_loss", "Residual MSE")):
        lines.extend(
            [
                f"## {title}",
                "",
                "Mean ± sample standard deviation across five seeds.",
                "",
                "| Depth | " + " | ".join(f"{step} steps" for step in steps) + " |",
                "|---|" + "---|" * len(steps),
            ]
        )
        for depth_index, depth in enumerate(DEPTHS):
            mean = statistics[key]["mean"][depth_index]
            spread = statistics[key]["sample_sd"][depth_index]
            lines.append(
                f"| {depth} | "
                + " | ".join(
                    f"{value:.5g} ± {sd:.3g}" for value, sd in zip(mean, spread, strict=True)
                )
                + " |"
            )
        lines.append("")
    lines.extend(
        [
            "## Figure captions",
            "",
            "Accuracy: full-grid relative L2, equally averaged over u/v and H1–H4 within each "
            "seed. Thin curves are independent seeds; bold curves and whiskers are mean and "
            "sample SD, not confidence intervals. "
            "The horizontal axis is matched propagation depth.",
            "",
            "Residual MSE: mean over both equations on the same fixed 32 × 32 midpoint grid "
            "at each post-update checkpoint, then averaged over H1–H4 and seeds.",
            "",
            "H1 errors: ground truth beside the seed-mean absolute error at each depth. "
            "Absolute values are taken before averaging seeds. Rows are u and v. The reference "
            "bar follows the left column; the error bar is at the far right. Rainbow scales "
            "are linear and shared across depths per row, separately for each checkpoint. "
            "Display arrays use 51 time points and 128 periodic spatial points.",
            "",
            "H1 prediction fields: ground truth and all depths for predeclared seed 101 after "
            "the fixed final adaptation step, on shared field-value scales.",
            "",
            "## Scope",
            "",
            "Depth comparisons hold parameter count and optimizer updates fixed, not compute "
            "time. Seed variability is measured within this Fisher protocol; the four held "
            "PDE instances are not independent training seeds.",
            "",
        ]
    )
    with (destination / "results.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    return destination


def main() -> None:
    """Render the completed five-seed cohort into a new destination."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    print(render_ensemble(args.output, args.destination))


if __name__ == "__main__":
    main()
