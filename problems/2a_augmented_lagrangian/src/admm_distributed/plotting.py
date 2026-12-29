"""Vector figures for the 2a report from the saved result CSVs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

P_RUNS = {
    "consensus": {1: "consensus_p1", 2: "consensus_p2", 4: "consensus_p4"},
    "sharing": {1: "sharing_p1", 2: "sharing_p2", 4: "sharing_p4"},
}
COLORS = {"consensus": "#1b9e77", "sharing": "#d95f02"}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9.5,
            "axes.labelsize": 9.5,
            "axes.titlesize": 9.5,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "savefig.bbox": "tight",
        }
    )


def _aggregate_quality(
    traces: pd.DataFrame,
    run: str,
    x_column: str,
    grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    subset = traces[traces["run"] == run]
    curves = []
    for _, seed_trace in subset.groupby("partition_seed"):
        seed_trace = seed_trace.sort_values("iteration")
        x = seed_trace[x_column].to_numpy(dtype=float)
        gap = np.maximum(seed_trace["gap"].to_numpy(dtype=float), 1e-12)
        curve = np.full(grid.shape, np.nan)
        mask = grid <= x[-1]
        curve[mask] = np.interp(grid[mask], x, np.log10(gap))
        curves.append(curve)
    stacked = np.vstack(curves)
    finite = np.any(np.isfinite(stacked), axis=0)
    median = np.full(grid.shape, np.nan)
    lower = np.full(grid.shape, np.nan)
    upper = np.full(grid.shape, np.nan)
    if np.any(finite):
        median[finite] = np.nanmedian(stacked[:, finite], axis=0)
        lower[finite] = np.nanmin(stacked[:, finite], axis=0)
        upper[finite] = np.nanmax(stacked[:, finite], axis=0)
    return median, lower, upper


def _quality_figure(
    traces: pd.DataFrame,
    x_column: str,
    grid: np.ndarray,
    xlabel: str,
    output: Path,
) -> None:
    _style()
    fig, ax = plt.subplots(figsize=(6.4, 3.7))
    for algorithm in ("consensus", "sharing"):
        median, lower, upper = _aggregate_quality(
            traces, P_RUNS[algorithm][4], x_column, grid
        )
        color = COLORS[algorithm]
        ax.fill_between(grid, 10 ** lower, 10 ** upper, color=color, alpha=0.16, linewidth=0)
        ax.plot(grid, 10 ** median, color=color, linewidth=1.7, label=algorithm)
    ax.axhline(1e-3, color="#555555", linestyle="--", linewidth=1.0, label="target gap")
    ax.set_yscale("log")
    ax.set_ylim(2e-4, 0.6)
    ax.set_xlim(grid[0], grid[-1])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"objective gap $F(x)-F^\star$")
    ax.grid(True, which="major", axis="y", color="#dddddd", linewidth=0.6)
    ax.legend(ncol=3, frameon=False, loc="upper right")
    fig.savefig(output)
    plt.close(fig)


def make_quality_vs_time(traces: pd.DataFrame, output: Path) -> None:
    maximum = float(traces.loc[traces["workers"] == 4, "opt_seconds"].max())
    grid = np.linspace(0.0, max(0.01, maximum * 1.02), 400)
    _quality_figure(traces, "opt_seconds", grid, "optimization time (s)", output)


def make_quality_vs_work(traces: pd.DataFrame, output: Path) -> None:
    maximum = float(traces.loc[traces["workers"] == 4, "local_solves"].max())
    grid = np.linspace(0.0, max(10.0, maximum * 1.02), 400)
    _quality_figure(
        traces, "local_solves", grid, "local subproblem solves", output
    )


def make_scaling(summary: pd.DataFrame, output: Path) -> None:
    _style()
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for algorithm in ("consensus", "sharing"):
        workers = [1, 2, 4]
        medians = []
        for p in workers:
            run = P_RUNS[algorithm][p]
            medians.append(float(summary.loc[summary["run"] == run, "time_to_target"].median()))
        color = COLORS[algorithm]
        ax.plot(workers, medians, marker="o", color=color, linewidth=1.6, label=algorithm)
        for p in workers:
            run = P_RUNS[algorithm][p]
            points = summary.loc[summary["run"] == run, "time_to_target"].to_numpy(dtype=float)
            jitter = np.linspace(-0.07, 0.07, len(points)) if len(points) > 1 else [0.0]
            ax.scatter(
                p + np.asarray(jitter),
                points,
                color=color,
                edgecolor="white",
                linewidth=0.4,
                s=20,
                zorder=3,
            )
    ax.set_yscale("log")
    ax.set_xticks([1, 2, 4], ["1", "2", "4"])
    ax.set_xlabel("workers $P$")
    ax.set_ylabel("optimization time to target (s)")
    ax.grid(True, which="major", axis="y", color="#dddddd", linewidth=0.6)
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
    )
    fig.savefig(output)
    plt.close(fig)


def make_primal_residual(traces: pd.DataFrame, output: Path) -> None:
    _style()
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    maximum = int(traces.loc[traces["workers"] == 4, "iteration"].max())
    grid = np.arange(5, maximum + 1)
    for algorithm in ("consensus", "sharing"):
        subset = traces[traces["run"] == P_RUNS[algorithm][4]]
        curves = []
        for _, seed_trace in subset.groupby("partition_seed"):
            seed_trace = seed_trace.sort_values("iteration")
            x = seed_trace["iteration"].to_numpy(dtype=float)
            residual = np.maximum(seed_trace["primal_residual"].to_numpy(dtype=float), 1e-12)
            curve = np.full(grid.shape, np.nan)
            mask = grid <= x[-1]
            curve[mask] = np.interp(grid[mask], x, np.log10(residual))
            curves.append(curve)
        stacked = np.vstack(curves)
        finite = np.any(np.isfinite(stacked), axis=0)
        median = np.full(grid.shape, np.nan)
        lower = np.full(grid.shape, np.nan)
        upper = np.full(grid.shape, np.nan)
        if np.any(finite):
            median[finite] = np.nanmedian(stacked[:, finite], axis=0)
            lower[finite] = np.nanmin(stacked[:, finite], axis=0)
            upper[finite] = np.nanmax(stacked[:, finite], axis=0)
        color = COLORS[algorithm]
        ax.fill_between(grid, 10 ** lower, 10 ** upper, color=color, alpha=0.16, linewidth=0)
        ax.plot(grid, 10 ** median, color=color, linewidth=1.7, label=algorithm)
    ax.axhline(1e-4, color="#555555", linestyle="--", linewidth=1.0, label="target residual")
    ax.set_yscale("log")
    ax.set_xlim(grid[0], grid[-1])
    ax.set_xlabel("ADMM iterations")
    ax.set_ylabel("primal (constraint) residual")
    ax.grid(True, which="major", axis="y", color="#dddddd", linewidth=0.6)
    ax.legend(ncol=3, frameon=False, loc="lower left")
    fig.savefig(output)
    plt.close(fig)


def make_all(
    summary_path: Path,
    traces_path: Path,
    figure_dir: Path,
) -> list[Path]:
    summary = pd.read_csv(summary_path)
    traces = pd.read_csv(traces_path)
    figure_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        figure_dir / "2a_quality_vs_time.pdf",
        figure_dir / "2a_quality_vs_solves.pdf",
        figure_dir / "2a_scaling.pdf",
        figure_dir / "2a_primal_residual.pdf",
    ]
    make_quality_vs_time(traces, outputs[0])
    make_quality_vs_work(traces, outputs[1])
    make_scaling(summary, outputs[2])
    make_primal_residual(traces, outputs[3])
    return outputs
