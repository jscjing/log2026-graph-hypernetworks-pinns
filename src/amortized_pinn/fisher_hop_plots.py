"""Compact error curves and rainbow fields for a completed Fisher hop sweep.

All plotted errors use the full evaluation grid. Field panels use the stored
H1 display grid [time, space, field], with nondimensional axes and (u, v)
field order. Panels compare fixed final adaptation steps, never best steps.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

COLORS = ("#2563eb", "#0f9488", "#df8b16", "#b25080", "#7254ba")


def accuracy_figure(records: list[dict[str, Any]]) -> Figure:
    """Plot mean and individual held-case errors against training depth."""
    final_step = records[0]["deployments"][0]["steps_completed"]
    steps = sorted({0, final_step} | ({500} if final_step >= 500 else set()))
    figure, axes = plt.subplots(
        1, len(steps), figsize=(3.3 * len(steps), 3.0), squeeze=False, layout="constrained"
    )
    depths = [record["train_depth"] for record in records]
    for index, step in enumerate(steps):
        axis = axes[0, index]
        values = np.array(
            [
                [
                    next(row["relative_l2"] for row in case["evaluations"] if row["step"] == step)
                    for case in record["deployments"]
                ]
                for record in records
            ]
        )
        for case in range(values.shape[1]):
            axis.plot(depths, values[:, case], color=COLORS[index], alpha=0.18, lw=0.8)
            axis.scatter(depths, values[:, case], color=COLORS[index], alpha=0.35, s=13)
        axis.plot(
            depths,
            values.mean(axis=1),
            color=COLORS[index],
            marker="o",
            lw=1.8,
            markersize=5,
            label="H1–H4 mean",
        )
        axis.set_title(f"{step:,} adaptation steps", loc="left", fontsize=9, pad=8)
        axis.set(
            xlabel="Message-passing rounds",
            ylabel="Relative $L_2$ error",
            xticks=depths,
            yscale="log",
        )
        axis.grid(axis="y", color="#e5e7eb", lw=0.6)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0, -1].legend(frameon=False, fontsize=8, loc="lower left")
    return figure


def cross_depth_figure(records: list[dict[str, Any]]) -> Figure:
    """Plot zero-adaptation error versus read depth, one line per trained model."""
    figure, axis = plt.subplots(figsize=(6.4, 3.6), layout="constrained")
    for record in records:
        depth = record["train_depth"]
        rows = record["cross_depth"]
        x = [row["read_depth"] for row in rows]
        y = [row["mean_relative_l2"] for row in rows]
        color = COLORS[depth - 1]
        axis.plot(x, y, marker="o", markersize=3, lw=1.6, color=color, label=f"Train K={depth}")
        axis.scatter(
            [depth],
            [y[x.index(depth)]],
            s=65,
            facecolors="white",
            edgecolors=color,
            linewidths=1.8,
            zorder=5,
        )
    axis.set(
        xlabel="Read-time message-passing rounds",
        ylabel="Relative $L_2$ error",
        xticks=[1, 2, 3, 4, 5],
        yscale="log",
    )
    axis.grid(axis="y", color="#e5e7eb", lw=0.6)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    return figure


def field_figure(fields: list[dict[str, np.ndarray]], *, absolute_error: bool) -> Figure:
    """Compare final H1 fields or absolute errors with vertical rainbow bars.

    Each row is one physical field. Reference/prediction share one linear value
    scale per row across every depth; errors use [0, max error] per row. Images
    use no smoothing. No equation or edge is changed in this comparison.
    """
    reference = fields[0]["reference"]
    columns = len(fields) if absolute_error else len(fields) + 1
    figure = plt.figure(figsize=(1.65 * columns + 0.6, 4.0), layout="constrained")
    grid = figure.add_gridspec(2, columns + 1, width_ratios=[1] * columns + [0.055])
    extent = (
        float(fields[0]["x"][0]),
        float(fields[0]["x"][-1]),
        float(fields[0]["t"][0]),
        float(fields[0]["t"][-1]),
    )
    for field_index, name in enumerate(("u", "v")):
        predicted = [data["final"][..., field_index] for data in fields]
        truth = reference[..., field_index]
        if absolute_error:
            panels = [np.abs(value - truth) for value in predicted]
            low, high = 0.0, max(float(value.max()) for value in panels)
        else:
            panels = [truth, *predicted]
            low = min(float(value.min()) for value in panels)
            high = max(float(value.max()) for value in panels)
        labels = [f"{int(data['train_depth'])} hop" for data in fields]
        if not absolute_error:
            labels.insert(0, "Reference")
        for column, (value, label) in enumerate(zip(panels, labels, strict=True)):
            axis = figure.add_subplot(grid[field_index, column])
            image = axis.imshow(
                value,
                origin="lower",
                extent=extent,
                aspect="auto",
                cmap="rainbow",
                vmin=low,
                vmax=high,
                interpolation="nearest",
            )
            if field_index == 0:
                axis.set_title(label, fontsize=9)
            axis.set_xlabel("x", fontsize=9)
            if column == 0:
                axis.set_ylabel(f"{name}\nt", fontsize=9)
            else:
                axis.set_yticklabels([])
            axis.tick_params(labelsize=8)
        colorbar = figure.colorbar(
            image, cax=figure.add_subplot(grid[field_index, -1]), orientation="vertical"
        )
        colorbar.set_label("Absolute error" if absolute_error else "Field value", fontsize=8)
        colorbar.ax.tick_params(labelsize=7)
    return figure


def render_hop_results(output: Path, destination: Path | None = None) -> Path:
    """Read a completed sweep and write figures plus a compact numeric table.

    Destination must not exist. Raw experiment records are never changed.
    Only complete records from summary.json are used; partial runs raise.
    """
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    records = sorted(summary["results"], key=lambda row: row["train_depth"])
    if summary["status"] != "complete" or any(row["status"] != "complete" for row in records):
        raise ValueError("Figures require a completed sweep")
    destination = destination or output / "figures"
    destination.mkdir(parents=True, exist_ok=False)
    fields = []
    for record in records:
        with np.load(output / f"depth-{record['train_depth']}-H1-fields.npz") as data:
            fields.append({key: data[key] for key in data.files})
    if any(not np.array_equal(data["reference"], fields[0]["reference"]) for data in fields):
        raise ValueError("H1 field comparisons require identical references")
    figures = {
        "accuracy_by_depth": accuracy_figure(records),
        "cross_depth_inference": cross_depth_figure(records),
        "H1_final_fields": field_figure(fields, absolute_error=False),
        "H1_absolute_errors": field_figure(fields, absolute_error=True),
    }
    for name, figure in figures.items():
        figure.savefig(destination / f"{name}.png", dpi=160, facecolor="white")
        figure.savefig(destination / f"{name}.pdf", facecolor="white")
        plt.close(figure)
    final_step = records[0]["deployments"][0]["steps_completed"]
    steps = sorted({0, final_step} | ({500} if final_step >= 500 else set()))
    lines = [
        "# Fisher hop sweep",
        "",
        f"Seed {summary['seed']}; CPU; one independent seed.",
        "",
        "| Train depth | " + " | ".join(f"Error at {step} steps" for step in steps) + " |",
        "|---|" + "---|" * len(steps),
    ]
    for record in records:
        values = [
            np.mean(
                [
                    next(row["relative_l2"] for row in case["evaluations"] if row["step"] == step)
                    for case in record["deployments"]
                ]
            )
            for step in steps
        ]
        lines.append(
            f"| {record['train_depth']} | " + " | ".join(f"{v:.6f}" for v in values) + " |"
        )
    lines.extend(
        [
            "",
            "Errors use the complete reference grids, equally averaged over u/v and H1–H4.",
            "Faint accuracy curves show held-case variation, not uncertainty over seeds.",
            "",
            "Cross-depth curves freeze each trained model and change only read-time rounds.",
            "Open circles mark matched training/read depths. No adaptation is performed.",
            "",
            f"Field maps show H1 after {final_step:,} adaptation steps, for every declared depth.",
            "Rows use shared linear rainbow scales. Error maps show absolute error.",
            "The PDE and initial conditions are identical across columns.",
            "",
        ]
    )
    (destination / "results.md").write_text("\n".join(lines), encoding="utf-8")
    return destination


def main() -> None:
    """Render a completed result directory without overwriting earlier figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    print(render_hop_results(args.output, args.destination))


if __name__ == "__main__":
    main()
