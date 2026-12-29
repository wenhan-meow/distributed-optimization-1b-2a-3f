"""Vector figures for the 3f SDDP report from the saved result CSVs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUNS = {1: "sddp_p1", 2: "sddp_p2", 4: "sddp_p4"}
QUALITY_RUN = "sddp_p4"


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


def _seed_group(frame: pd.DataFrame):
    for _, group in frame.groupby("seed"):
        yield group.sort_values("iteration")


def make_bounds(traces: pd.DataFrame, output: Path) -> None:
    _style()
    frame = traces[traces["run"] == QUALITY_RUN]
    fig, ax = plt.subplots(figsize=(6.4, 3.7))
    lower_values = []
    upper_points = []
    for seed_trace in _seed_group(frame):
        iterations = seed_trace["iteration"].to_numpy(dtype=float)
        lower = seed_trace["lower_bound"].to_numpy(dtype=float)
        lower_values.append(lower)
        upper_mask = seed_trace["upper_bound"].notna().to_numpy()
        if upper_mask.any():
            upper_points.append(
                np.column_stack(
                    [
                        iterations[upper_mask],
                        seed_trace["upper_bound"].to_numpy(dtype=float)[upper_mask],
                    ]
                )
            )
    lower_stack = np.vstack(lower_values)
    lower_median = np.median(lower_stack, axis=0)
    lower_min = np.min(lower_stack, axis=0)
    lower_max = np.max(lower_stack, axis=0)
    iterations = np.arange(lower_stack.shape[1])
    ax.fill_between(iterations, lower_min, lower_max, color="#1b9e77", alpha=0.16, linewidth=0)
    ax.plot(iterations, lower_median, color="#1b9e77", linewidth=1.7, label="lower bound")
    all_upper = np.vstack([points[:, 1] for points in upper_points])
    upper_iterations = np.unique(np.concatenate([points[:, 0] for points in upper_points]))
    upper_median = []
    upper_low = []
    upper_high = []
    for iteration in upper_iterations:
        values = []
        for points in upper_points:
            match = points[np.isclose(points[:, 0], iteration), 1]
            if match.size:
                values.append(match[0])
        upper_median.append(np.median(values))
        upper_low.append(np.min(values))
        upper_high.append(np.max(values))
    ax.errorbar(
        upper_iterations,
        upper_median,
        yerr=[np.asarray(upper_median) - np.asarray(upper_low), np.asarray(upper_high) - np.asarray(upper_median)],
        color="#d95f02",
        marker="o",
        markersize=4,
        linewidth=1.4,
        capsize=2,
        label="best upper bound",
    )
    ax.axhline(1220.0, color="#555555", linestyle=":", linewidth=1.0, label="exact optimum")
    ax.set_xlabel("SDDP iteration")
    ax.set_ylabel("objective value")
    ax.grid(True, which="major", axis="y", color="#dddddd", linewidth=0.6)
    ax.legend(frameon=False, loc="center right")
    fig.savefig(output)
    plt.close(fig)


def make_gap_vs_work(traces: pd.DataFrame, output: Path) -> None:
    _style()
    frame = traces[traces["run"] == QUALITY_RUN]
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.3))
    for ax, x_column, xlabel in (
        (axes[0], "opt_seconds", "optimization time (s)"),
        (axes[1], "stage_lp_solves", "stage LP solves"),
    ):
        for seed_trace in _seed_group(frame):
            checkpoints = seed_trace[seed_trace["upper_bound"].notna()]
            ax.plot(
                checkpoints[x_column].to_numpy(dtype=float),
                checkpoints["relative_gap"].to_numpy(dtype=float),
                marker="o",
                markersize=3.5,
                linewidth=1.2,
            )
        ax.axhline(0.03, color="#555555", linestyle="--", linewidth=1.0)
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("certified relative gap")
        ax.grid(True, which="major", axis="y", color="#dddddd", linewidth=0.6)
    axes[0].set_title("(a) quality vs time")
    axes[1].set_title("(b) quality vs work")
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def make_scaling(summary: pd.DataFrame, output: Path) -> None:
    _style()
    workers = [1, 2, 4]
    target = [summary.loc[summary["run"] == RUNS[p], "time_to_target"].median() for p in workers]
    setup = [summary.loc[summary["run"] == RUNS[p], "setup_seconds"].median() for p in workers]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
    x = np.arange(len(workers))
    ax = axes[0]
    ax.bar(x, target, width=0.58, color="#4c72b0", alpha=0.85)
    baseline = target[0]
    for index, value in enumerate(target):
        ax.annotate(
            f"{baseline / value:.2f}$\\times$",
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
    ax.set_ylim(0, max(target) * 1.3)
    ax = axes[1]
    ax.bar(x, setup, width=0.58, color="#8c8c8c", alpha=0.85)
    ax.set_xticks(x, [str(p) for p in workers])
    ax.set_xlabel("workers $P$")
    ax.set_ylabel("worker startup time (s)")
    ax.set_title("(b) one-time startup")
    ax.set_ylim(0, max(setup) * 1.25 + 0.5)
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def make_all(summary_path: Path, traces_path: Path, figure_dir: Path) -> list[Path]:
    summary = pd.read_csv(summary_path)
    traces = pd.read_csv(traces_path)
    figure_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        figure_dir / "3f_bounds.pdf",
        figure_dir / "3f_gap_vs_work.pdf",
        figure_dir / "3f_scaling.pdf",
    ]
    make_bounds(traces, outputs[0])
    make_gap_vs_work(traces, outputs[1])
    make_scaling(summary, outputs[2])
    return outputs
