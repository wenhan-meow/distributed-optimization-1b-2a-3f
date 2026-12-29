"""Orchestration, reference caching, and CSV export for the 2a experiments."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .admm import ADMMConfig, ADMMResult, run_admm
from .data import Dataset, load_communities
from .lasso import LassoReference, fit_lasso_reference

REPO_ROOT = Path(__file__).resolve().parents[4]


def load_config(path: Path | str) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("configuration file must contain a mapping")
    return config


def _resolve(path: Path | str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate


def reference_metadata(
    dataset: Dataset,
    lam: float,
    lambda_fraction: float,
    reference,
) -> dict:
    return {
        "data_name": dataset.name,
        "source": dataset.source,
        "data_sha256": dataset.sha256,
        "n_samples": dataset.n_samples,
        "n_features": dataset.n_features,
        "preprocessing": "features centered and unit L2 norm; target centered and unit L2 norm",
        "lambda": lam,
        "lambda_fraction_of_max": lambda_fraction,
        "lambda_max": reference.lambda_max,
        "objective": reference.objective,
        "support_size": reference.support_size,
        "sweeps": reference.sweeps,
        "kkt_residual": reference.kkt_residual,
        "weights": reference.x.tolist(),
    }


def load_or_compute_reference(
    dataset: Dataset,
    lam: float,
    lambda_fraction: float,
    path: Path,
):
    """Return cached reference weights/objective if they match this problem."""
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if (
            payload.get("data_sha256") == dataset.sha256
            and payload.get("n_samples") == dataset.n_samples
            and payload.get("n_features") == dataset.n_features
            and float(payload.get("lambda", -1.0)) == float(lam)
            and "weights" in payload
            and "objective" in payload
        ):
            return LassoReference(
                x=np.asarray(payload["weights"], dtype=np.float64),
                objective=float(payload["objective"]),
                lambda_max=float(payload["lambda_max"]),
                support_size=int(payload["support_size"]),
                sweeps=int(payload["sweeps"]),
                kkt_residual=float(payload["kkt_residual"]),
            )

    reference = fit_lasso_reference(dataset.A, dataset.b, lam)
    metadata = reference_metadata(dataset, lam, lambda_fraction, reference)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
    return reference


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


def _make_config(defaults: dict, run: dict, seed: int, lam: float, rho: float) -> ADMMConfig:
    merged = dict(defaults)
    merged.update({key: value for key, value in run.items() if key not in {"name", "algorithm", "workers"}})
    return ADMMConfig(
        name=str(run["name"]),
        algorithm=str(run["algorithm"]),
        workers=int(run["workers"]),
        rho=float(merged["rho"]),
        lam=float(lam),
        target_gap=float(merged["target_gap"]),
        target_residual=float(merged["target_residual"]),
        eval_every=int(merged["eval_every"]),
        max_iterations=int(merged["max_iterations"]),
        inner_tol=float(merged["inner_tol"]),
        inner_max_sweeps=int(merged["inner_max_sweeps"]),
        partition_seed=int(seed),
        execution=str(merged["execution"]),
    )


def _trace_rows(result: ADMMResult, replicate_index: int) -> list[dict]:
    rows = []
    for checkpoint in result.trace:
        row = {
            "run": result.config.name,
            "algorithm": result.config.algorithm,
            "replicate_index": replicate_index,
            "partition_seed": result.config.partition_seed,
            "workers": result.config.workers,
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
    data_cfg = config["data"]
    training_cfg = dict(config["training"])
    rho = float(config["penalty"]["rho"])
    training_cfg["rho"] = rho
    lambda_fraction = float(config["model"]["lambda_fraction_of_max"])

    runs = _run_definitions(config)
    if only:
        runs = [run for run in runs if run["name"] in only]
        missing = only - {run["name"] for run in runs}
        if missing:
            raise ValueError(f"unknown run(s): {sorted(missing)}")

    dataset = load_communities(
        _resolve(data_cfg["root"]),
        download=bool(data_cfg.get("download", True)),
    )
    lambda_max = float(np.max(np.abs(dataset.A.T @ dataset.b)))
    lam = lambda_fraction * lambda_max
    reference = load_or_compute_reference(
        dataset,
        lam,
        lambda_fraction,
        _resolve(config["reference"]["path"]),
    )

    seeds = [int(seed) for seed in (seeds_override or training_cfg["seeds"])]
    summary_rows: list[dict] = []
    trace_rows: list[dict] = []

    for run in runs:
        for replicate_index, seed in enumerate(seeds):
            actual_config = _make_config(training_cfg, run, seed, lam, rho)
            if serial_override:
                actual_config = replace(actual_config, execution="serial")
            result = run_admm(dataset.A, dataset.b, actual_config, reference.objective)
            summary = result.summary_row()
            summary["replicate_index"] = replicate_index
            summary_rows.append(summary)
            trace_rows.extend(_trace_rows(result, replicate_index))
            elapsed = result.final_wall_seconds + result.setup_seconds
            status = "reached" if result.reached else "not-reached"
            print(
                f"{actual_config.name:<18} seed={seed} "
                f"iter={result.final_iteration:<5} gap={result.final_gap:.3e} "
                f"res={result.final_primal_residual:.3e} "
                f"opt={result.final_opt_seconds:.3f}s setup={result.setup_seconds:.3f}s "
                f"elapsed={elapsed:.3f}s {status}",
                flush=True,
            )

    return summary_rows, trace_rows, float(reference.objective)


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
        outputs.get("summary", "results/2a_augmented_lagrangian/summary.csv")
    )
    trace_target = trace_path or _resolve(
        outputs.get("traces", "results/2a_augmented_lagrangian/traces.csv")
    )
    summary_target.parent.mkdir(parents=True, exist_ok=True)
    trace_target.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(summary_target, index=False)
    pd.DataFrame(trace_rows).to_csv(trace_target, index=False)
    return summary_target, trace_target
