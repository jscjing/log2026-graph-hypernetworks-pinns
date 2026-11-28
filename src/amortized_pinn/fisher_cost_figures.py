"""Compact figures for the matched five-seed Fisher decoder comparison.

Seed means are the independent observations. Solution arrays use axes
[checkpoint, time, space, field], with field order (u,v). All solution maps use
rainbow and shared linear scales. Figure functions do not read or write files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import NullFormatter

METHODS = ("scratch", "iwata", "graph_m2")
LABELS = {"scratch": "Scratch", "iwata": "Iwata-style", "graph_m2": "Graph"}
COLORS = {"scratch": "#8593A4", "iwata": "#DA9656", "graph_m2": "#536CC1"}
CHECKPOINTS = (0, 500, 3000)


def accuracy_figure(accuracy: dict[str, Any]) -> Figure:
    """Plot relative L2 seed means at fixed adaptation budgets on logarithmic Y axes."""
    figure, axes = plt.subplots(1, 3, figsize=(7.1, 2.55), layout="constrained")
    offsets = np.linspace(-0.13, 0.13, 5)
    for axis, step in zip(axes, CHECKPOINTS, strict=True):
        for index, method in enumerate(METHODS):
            values = np.asarray(
                [row["checkpoints"][str(step)]["mean"] for row in accuracy[method]["seeds"]]
            )
            if values.shape != (5,) or not np.isfinite(values).all() or np.any(values <= 0):
                raise ValueError("Require five finite positive seed means per method")
            axis.scatter(index + offsets, values, s=23, c=COLORS[method], alpha=0.75)
            axis.scatter(index, values.mean(), marker="D", s=26, c="#25334B", zorder=4)
        axis.set_yscale("log")
        tick_values = {
            0: [0.05, 0.1, 0.2, 0.5],
            500: [0.01, 0.02, 0.05, 0.1],
            3000: [0.002, 0.003, 0.005, 0.01],
        }[step]
        axis.set_yticks(tick_values, [f"{value:g}" for value in tick_values])
        axis.yaxis.set_minor_formatter(NullFormatter())
        axis.set_xticks(range(3), [LABELS[method] for method in METHODS], fontsize=8)
        axis.set_xlim(-0.45, 2.45)
        axis.set_title("Initialization" if step == 0 else f"{step:,} updates", fontsize=10)
        axis.grid(axis="y", which="major", color="#E5E9EF", lw=0.7)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(axis="y", labelsize=8)
    axes[0].set_ylabel("Relative $L^2$ error", fontsize=10)
    return figure


def load_fields(path: Path, step: int = 3000) -> dict[str, np.ndarray]:
    """Load one H1 snapshot at a declared step; return [time,space,field] arrays."""
    with np.load(path, allow_pickle=False) as archive:
        indices = np.flatnonzero(archive["steps"] == step)
        if len(indices) != 1:
            raise ValueError(f"Expected exactly one checkpoint at {step}: {path}")
        data = {
            "x": archive["x"].copy(),
            "t": archive["t"].copy(),
            "reference": archive["reference"].copy(),
            "prediction": archive["predictions"][indices[0]].copy(),
        }
    expected = (len(data["t"]), len(data["x"]), 2)
    if data["reference"].shape != expected or data["prediction"].shape != expected:
        raise ValueError("Field arrays must have axes [time,space,(u,v)]")
    if not all(np.isfinite(value).all() for value in data.values()):
        raise ValueError("Non-finite field data")
    return data


def field_figure(graph: dict[str, np.ndarray], iwata: dict[str, np.ndarray]) -> Figure:
    """Compare reference and final predictions for fixed H1/seed 101, using rainbow."""
    for key in ("x", "t", "reference"):
        if graph[key].shape != iwata[key].shape or not np.allclose(
            graph[key], iwata[key], rtol=1e-7, atol=1e-8
        ):
            raise ValueError("Solution comparisons require the same reference and grid")
    fields = (graph["reference"], graph["prediction"], iwata["prediction"])
    errors = tuple(np.abs(value - fields[0]) for value in fields[1:])
    lower, upper = min(float(x.min()) for x in fields), max(float(x.max()) for x in fields)
    error_upper = max(float(x.max()) for x in errors)
    if upper <= lower or error_upper <= 0:
        raise ValueError("Require nonconstant fields and a nonzero error scale")
    figure = plt.figure(figsize=(8.1, 3.0), layout="constrained")
    grid = figure.add_gridspec(2, 8, width_ratios=[1, 1, 1, 0.075, 0.23, 1, 1, 0.075])
    titles = ("Reference", "Graph", "Iwata-style", "Graph error", "Iwata-style error")
    columns = (0, 1, 2, 5, 6)
    for row, variable in enumerate(("u", "v")):
        for index, (column, values) in enumerate(zip(columns, fields + errors, strict=True)):
            axis = figure.add_subplot(grid[row, column])
            image = axis.pcolormesh(
                graph["x"],
                graph["t"],
                values[:, :, row],
                shading="auto",
                cmap="rainbow",
                vmin=lower if index < 3 else 0,
                vmax=upper if index < 3 else error_upper,
                rasterized=True,
            )
            if index == 0:
                axis.set_ylabel(f"${variable}$    $t$", fontsize=9)
            else:
                axis.set_yticklabels([])
            if row == 0:
                axis.set_title(titles[index], fontsize=9)
                axis.set_xticklabels([])
            else:
                axis.set_xlabel("$x$", fontsize=9)
            axis.tick_params(labelsize=7, length=2)
            if row == 0 and index == 2:
                bar = figure.colorbar(image, cax=figure.add_subplot(grid[:, 3]))
                bar.set_label("Field value", fontsize=8)
                bar.ax.tick_params(labelsize=7)
            if row == 0 and index == 4:
                bar = figure.colorbar(image, cax=figure.add_subplot(grid[:, 7]))
                bar.set_label("Absolute error", fontsize=8)
                bar.ax.tick_params(labelsize=7)
    return figure


def report_text(summary: dict[str, Any]) -> str:
    """Format seed-level accuracy and uncensored cost statistics as a compact report."""
    lines = [
        "# Fisher conditional-decoder and amortization comparison",
        "",
        "Five seeds (101, 202, 303, 404, 505); four held cases per seed. "
        "Each seed's case mean is one independent observation. "
        "All method comparisons below use the matched Node A cohort.",
        "",
        "## Fixed-budget accuracy",
        "",
        "| Method | Initialization | 500 updates | 3000 updates |",
        "| --- | ---: | ---: | ---: |",
    ]
    for arm in METHODS:
        cells = [LABELS[arm]]
        for step in CHECKPOINTS:
            value = summary["accuracy"][arm]["checkpoints"][str(step)]
            cells.append(f"{value['mean']:.4g} ± {value['sample_sd']:.2g}")
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Steps to common accuracy",
        "",
        "First scheduled hit, evaluated every 100 updates including zero. "
        "The median uses successful deployments only and must be read with its reach count.",
        "",
        "| Target relative L2 | Method | Reached / 20 | Median successful updates |",
        "| ---: | --- | ---: | ---: |",
    ]
    for threshold in (0.1, 0.01, 0.005):
        for arm in METHODS:
            rows = summary["accuracy"][arm]["seeds"]
            hits = [
                value
                for row in rows
                for value in row["steps_to_tau"][str(threshold)]["case_steps"]
                if value is not None
            ]
            median = f"{np.median(hits):g}" if hits else "NR"
            lines.append(f"| {threshold:g} | {LABELS[arm]} | {len(hits)} | {median} |")
    lines += [
        "",
        "## Pretraining and break-even",
        "",
        "| Method | Pretraining seconds (mean ± sample SD) |",
        "| --- | ---: |",
    ]
    for arm in ("iwata", "graph_m2"):
        value = summary["timing"][arm]["meta_seconds"]
        lines.append(f"| {LABELS[arm]} | {value['mean']:.1f} ± {value['sample_sd']:.1f} |")
    lines += [
        "",
        "A finite within-seed break-even requires all four cases to reach the target "
        "for both methods and positive mean query-time savings. Query cost includes "
        "encoding, target copying/optimizer setup, and optimizer time. "
        "One-time setup and pretraining are included in the cost difference.",
        "",
        "| Target | Method | Seed | Query seconds | Scratch seconds | Break-even queries |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for threshold in (0.1, 0.01, 0.005):
        for arm in ("iwata", "graph_m2"):
            for row in summary["timing"][arm]["thresholds"][str(threshold)]["break_even_by_seed"]:
                query = f"{row['query_seconds']:.3f}" if "query_seconds" in row else "—"
                scratch = (
                    f"{row['scratch_query_seconds']:.3f}" if "scratch_query_seconds" in row else "—"
                )
                count = row["break_even_queries"]
                reason = row["reason"].replace("_", " ")
                result = str(count) if count is not None else reason
                lines.append(
                    f"| {threshold:g} | {LABELS[arm]} | {row['seed']} | "
                    f"{query} | {scratch} | {result} |"
                )
    lines += [
        "",
        "## Interpretation limits",
        "",
        "Reference-grid thresholds are retrospective diagnostics, not available online "
        "stopping rules. Reference generation and diagnostic evaluation time are recorded "
        "separately and excluded from solver cost. Break-even uses the four equally weighted "
        "held cases to estimate mean cost for additional distinct problems in this regime; "
        "it does not measure that many additional solves. Iwata-style changes the "
        "decoder architecture as well as conditioning; it is a complete-method comparison, "
        "not an adjacency ablation.",
        "",
    ]
    return "\n".join(lines)


def latex_tables(summary: dict[str, Any]) -> str:
    """Format exact five-seed statistics as separate manuscript tables."""
    names = {"scratch": "From scratch", "iwata": "Iwata-style", "graph_m2": "Operator graph"}
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{@{}lccc@{}}",
        r"\toprule",
        r"Method & Initialization & Step 500 & Step 3000 \\",
        r"\midrule",
    ]
    for arm in METHODS:
        cells = [names[arm]]
        for step in CHECKPOINTS:
            value = summary["accuracy"][arm]["checkpoints"][str(step)]
            cells.append(f"${value['mean'] * 1000:.2f}\\pm{value['sample_sd'] * 1000:.2f}$")
        lines.append(" & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\normalsize",
        r"\caption{Matched-device Fisher--KPP external-method comparison. Relative",
        r"$L_2$ errors in units of $10^{-3}$: mean $\pm$ sample SD over five seed means.}",
        r"\label{tab:fisher-iwata-accuracy}",
        r"\end{table}",
        "",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}clrrl@{}}",
        r"\toprule",
        r"$\tau$ & Method & Reached / 20 & Median $n_\tau$ & $N^*$ by seed \\",
        r"\midrule",
    ]
    for index, threshold in enumerate((0.1, 0.01, 0.005)):
        if index:
            lines.append(r"\addlinespace")
        for arm in METHODS:
            rows = summary["accuracy"][arm]["seeds"]
            hits = [
                value
                for row in rows
                for value in row["steps_to_tau"][str(threshold)]["case_steps"]
                if value is not None
            ]
            median = f"{np.median(hits):g}" if hits else "---"
            counts = "---"
            if arm != "scratch":
                counts_by_seed = []
                for row in summary["timing"][arm]["thresholds"][str(threshold)][
                    "break_even_by_seed"
                ]:
                    if row["break_even_queries"] is not None:
                        counts_by_seed.append(str(row["break_even_queries"]))
                    elif row["reason"] == "threshold_censored":
                        counts_by_seed.append(r"\dagger")
                    else:
                        counts_by_seed.append(r"\infty")
                counts = "$" + ",\\,".join(counts_by_seed) + "$"
            lines.append(
                f"{threshold:g} & {names[arm]} & {len(hits)} & {median} & {counts}" + r" \\"
            )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\normalsize",
        r"\caption{Common-accuracy attainment and break-even query counts.",
        r"Medians condition on attainment; $N^*$ follows seed order 101--505.",
        r"$\dagger$: at least one case is unreached; $\infty$: no positive mean time saving.}",
        r"\label{tab:fisher-iwata-cost}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    """Render completed-cohort figures and a report into one new output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--timing-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    graph = load_fields(args.timing_root / "graph_m2-seed-101" / "H1-fields.npz")
    iwata = load_fields(args.timing_root / "iwata-seed-101" / "H1-fields.npz")
    figures = {
        "fisher_iwata_accuracy": accuracy_figure(summary["accuracy"]),
        "fisher_iwata_fields": field_figure(graph, iwata),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    for name, figure in figures.items():
        for extension in ("pdf", "png"):
            figure.savefig(args.output / f"{name}.{extension}", dpi=180, bbox_inches="tight")
        plt.close(figure)
    (args.output / "results.md").write_text(report_text(summary), encoding="utf-8")
    (args.output / "tables.tex").write_text(latex_tables(summary), encoding="utf-8")


if __name__ == "__main__":
    main()
