"""Vector figures for the 1b report from the saved result CSVs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

H_RUNS = {
    1: "h1_p4_random",
    4: "h4_p4_random",
    16: "h16_p4_random",
}
H_COLORS = {1: "#1b9e77", 4: "#d95f02", 16: "#7570b3"}
WORKER_RUNS = {1: "h4_p1_random", 2: "h4_p2_random", 4: "h4_p4_random"}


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
    x_scale: float,
    grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    subset = traces[traces["run"] == run]
    curves = []
    for _, seed_trace in subset.groupby("train_seed"):
        seed_trace = seed_trace.sort_values("round")
        x = seed_trace[x_column].to_numpy(dtype=float) / x_scale
        gap = np.maximum(seed_trace["gap"].to_numpy(dtype=float), 1e-12)
        log_gap = np.log10(gap)
        curve = np.full(grid.shape, np.nan)
        mask = grid <= x[-1]
        curve[mask] = np.interp(grid[mask], x, log_gap)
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
    x_scale: float,
    grid: np.ndarray,
    xlabel: str,
    output: Path,
) -> None:
    _style()
    fig, ax = plt.subplots(figsize=(6.4, 3.7))
    for local_steps, run in H_RUNS.items():
        median, lower, upper = _aggregate_quality(
            traces, run, x_column, x_scale, grid
        )
        color = H_COLORS[local_steps]
        ax.fill_between(
            grid,
            10 ** lower,
            10 ** upper,
            color=color,
            alpha=0.16,
            linewidth=0,
        )
        ax.plot(grid, 10 ** median, color=color, linewidth=1.7, label=f"$H={local_steps}$")

    ax.axhline(1e-3, color="#555555", linestyle="--", linewidth=1.0, label="target gap")
    ax.set_yscale("log")
    ax.set_ylim(2e-4, 0.6)
    ax.set_xlim(grid[0], grid[-1])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"objective gap $F(w)-F^\star$")
    ax.grid(True, which="major", axis="y", color="#dddddd", linewidth=0.6)
    ax.legend(ncol=2, frameon=False, loc="upper right")
    fig.savefig(output)
    plt.close(fig)


def make_quality_vs_time(traces: pd.DataFrame, output: Path) -> None:
    grid = np.linspace(0.0, 3.0, 500)
    _quality_figure(traces, "opt_seconds", 1.0, grid, "optimization time (s)", output)


def make_quality_vs_work(traces: pd.DataFrame, output: Path) -> None:
    grid = np.linspace(0.0, 2.0, 500)
    _quality_figure(
        traces,
        "sample_gradients",
        1e6,
        grid,
        "sample gradients (millions)",
        output,
    )


def make_scaling(summary: pd.DataFrame, output: Path) -> None:
    _style()
    workers = [1, 2, 4]
    runs = [WORKER_RUNS[p] for p in workers]
    target_medians = []
    setup_medians = []
    target_points = []
    setup_points = []
    for run in runs:
        subset = summary[summary["run"] == run]
        target_medians.append(float(subset["time_to_target"].median()))
        setup_medians.append(float(subset["setup_seconds"].median()))
        target_points.append(subset["time_to_target"].to_numpy(dtype=float))
        setup_points.append(subset["setup_seconds"].to_numpy(dtype=float))

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
    x = np.arange(len(workers))
    bar_color = "#4c72b0"

    ax = axes[0]
    ax.bar(x, target_medians, width=0.58, color=bar_color, alpha=0.82)
    for index, points in enumerate(target_points):
        jitter = np.linspace(-0.12, 0.12, len(points)) if len(points) > 1 else [0.0]
        ax.scatter(index + np.asarray(jitter), points, color="#222222", s=14, zorder=3)
    baseline = target_medians[0]
    for index, value in enumerate(target_medians):
        multiplier = baseline / value
        ax.annotate(
            f"{multiplier:.2f}$\\times$",
            (index, value),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    ax.set_xticks(x, [str(p) for p in workers])
    ax.set_xlabel("workers $P$")
    ax.set_ylabel("optimization time to target (s)")
    ax.set_title("(a) target time")
    ax.set_ylim(0, max(target_medians) * 1.35)

    ax = axes[1]
    ax.bar(x, setup_medians, width=0.58, color="#8c8c8c", alpha=0.82)
    for index, points in enumerate(setup_points):
        jitter = np.linspace(-0.12, 0.12, len(points)) if len(points) > 1 else [0.0]
        ax.scatter(index + np.asarray(jitter), points, color="#222222", s=14, zorder=3)
    ax.set_xticks(x, [str(p) for p in workers])
    ax.set_xlabel("workers $P$")
    ax.set_ylabel("worker startup time (s)")
    ax.set_title("(b) one-time startup")
    ax.set_ylim(0, max(setup_medians) * 1.25 + 0.5)

    fig.tight_layout()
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
    outputs = [figure_dir / "1b_quality_vs_time.pdf", figure_dir / "1b_quality_vs_work.pdf"]
    make_quality_vs_time(traces, outputs[0])
    make_quality_vs_work(traces, outputs[1])
    outputs.append(figure_dir / "1b_scaling.pdf")
    make_scaling(summary, outputs[2])
    return outputs
