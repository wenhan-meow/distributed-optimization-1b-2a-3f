"""Experiment orchestration, reference-cache handling, and CSV export."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .data import Dataset, load_a9a
from .local_sgd import TrainConfig, TrainingResult, train_local_sgd
from .logistic import fit_reference

REPO_ROOT = Path(__file__).resolve().parents[4]


def load_config(path: Path | str) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("configuration file must contain a mapping")
    return config


def _reference_metadata(
    dataset: Dataset,
    lam: float,
    objective_value: float,
    gradient_norm: float,
    theta: np.ndarray,
    nit: int,
    success: bool,
    message: str,
) -> dict:
    return {
        "data_name": dataset.name,
        "source": dataset.source,
        "data_sha256": dataset.sha256,
        "n_samples": dataset.n_samples,
        "n_features": dataset.n_features,
        "lambda": lam,
        "objective": objective_value,
        "gradient_norm": gradient_norm,
        "iterations": nit,
        "success": success,
        "message": message,
        "theta": theta.tolist(),
    }


def load_or_compute_reference(dataset: Dataset, lam: float, path: Path) -> float:
    """Read a cached reference objective, or compute and cache it.

    A cached file is accepted only when the data hash, dimensions, and
    regularization coefficient match.  Reference weights are stored so that
    the optimality check can be independently rerun.
    """
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if (
            payload.get("data_sha256") == dataset.sha256
            and payload.get("n_samples") == dataset.n_samples
            and payload.get("n_features") == dataset.n_features
            and float(payload.get("lambda", -1.0)) == float(lam)
            and "objective" in payload
        ):
            return float(payload["objective"])

    solution = fit_reference(dataset.X, dataset.y, lam)
    if not solution.success:
        raise RuntimeError(f"reference solver did not converge: {solution.message}")
    metadata = _reference_metadata(
        dataset,
        lam,
        solution.objective,
        solution.gradient_norm,
        solution.theta,
        solution.nit,
        solution.success,
        solution.message,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
    return solution.objective


def _resolve(path: Path | str) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return REPO_ROOT / candidate


def _run_definitions(config: dict) -> list[dict]:
    runs = config.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("config must define a non-empty 'runs' list")
    names = [run.get("name") for run in runs]
    if any(not name for name in names):
        raise ValueError("every run needs a name")
    if len(set(names)) != len(names):
        raise ValueError("run names must be unique")
    return runs


def _make_train_config(defaults: dict, run: dict, seed: int) -> TrainConfig:
    merged = dict(defaults)
    merged.update({key: value for key, value in run.items() if key != "name"})
    merged["train_seed"] = int(seed)
    return TrainConfig(
        name=str(run["name"]),
        workers=int(merged["workers"]),
        local_steps=int(merged["local_steps"]),
        batch_size=int(merged["batch_size"]),
        batch_mode=str(merged["batch_mode"]),
        max_epochs=int(merged["max_epochs"]),
        lr0=float(merged["lr0"]),
        lr_t0=float(merged["lr_t0"]),
        lam=float(merged["lam"]),
        target_gap=float(merged["target_gap"]),
        eval_every=int(merged["eval_every"]),
        partition=str(merged["partition"]),
        partition_seed=int(merged["partition_seed"]),
        train_seed=int(merged["train_seed"]),
        execution=str(merged["execution"]),
    )


def _trace_rows(result: TrainingResult, replicate_index: int) -> list[dict]:
    rows = []
    for checkpoint in result.trace:
        row = {
            "run": result.config.name,
            "replicate_index": replicate_index,
            "train_seed": result.config.train_seed,
            "workers": result.config.workers,
            "local_steps": result.config.local_steps,
            "partition": result.config.partition,
            "execution": result.config.execution,
        }
        row.update(checkpoint)
        rows.append(row)
    return rows


def execute_config(
    config: dict,
    *,
    only: set[str] | None = None,
    seeds_override: list[int] | None = None,
    serial_override: bool = False,
) -> tuple[list[dict], list[dict], float]:
    """Run the configured experiments and return (summary rows, trace rows, F*)."""
    data_cfg = config["data"]
    training_cfg = dict(config["training"])
    training_cfg["lam"] = config["model"]["regularization"]

    runs = _run_definitions(config)
    if only:
        runs = [run for run in runs if run["name"] in only]
        missing = only - {run["name"] for run in runs}
        if missing:
            raise ValueError(f"unknown run(s): {sorted(missing)}")

    dataset = load_a9a(
        _resolve(data_cfg["root"]),
        n_samples=int(data_cfg["n_samples"]),
        download=bool(data_cfg.get("download", True)),
    )
    reference_path = _resolve(config["reference"]["path"])
    reference_objective = load_or_compute_reference(
        dataset,
        float(training_cfg["lam"]),
        reference_path,
    )

    seeds = [int(seed) for seed in (seeds_override or training_cfg["seeds"])]
    summary_rows: list[dict] = []
    trace_rows: list[dict] = []

    for run in runs:
        for replicate_index, seed in enumerate(seeds):
            actual_config = _make_train_config(training_cfg, run, seed)
            if serial_override:
                actual_config = replace(actual_config, execution="serial")
            result = train_local_sgd(
                dataset.X,
                dataset.y,
                actual_config,
                reference_objective,
            )
            summary = result.summary_row()
            summary["replicate_index"] = replicate_index
            summary_rows.append(summary)
            trace_rows.extend(_trace_rows(result, replicate_index))
            elapsed = result.final_wall_seconds + result.setup_seconds
            status = "reached" if result.reached else "not-reached"
            print(
                f"{actual_config.name:<22} seed={seed} "
                f"rounds={result.final_round:<5} gap={result.final_gap:.3e} "
                f"opt={result.final_opt_seconds:.3f}s setup={result.setup_seconds:.3f}s "
                f"elapsed={elapsed:.3f}s {status}",
                flush=True,
            )

    return summary_rows, trace_rows, reference_objective


def write_results(
    config: dict,
    summary_rows: list[dict],
    trace_rows: list[dict],
    *,
    summary_path: Path | None = None,
    trace_path: Path | None = None,
) -> tuple[Path, Path]:
    outputs = config.get("outputs", {})
    summary_target = summary_path or _resolve(
        outputs.get("summary", "results/1b_stochastic_gradient/summary.csv")
    )
    trace_target = trace_path or _resolve(
        outputs.get("traces", "results/1b_stochastic_gradient/traces.csv")
    )
    summary_target.parent.mkdir(parents=True, exist_ok=True)
    trace_target.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(summary_target, index=False)
    pd.DataFrame(trace_rows).to_csv(trace_target, index=False)
    return summary_target, trace_target
