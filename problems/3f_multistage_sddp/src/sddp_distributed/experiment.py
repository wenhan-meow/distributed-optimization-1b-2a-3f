"""Experiment orchestration and CSV output for 3f."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .model import InventoryInstance, exact_scenario_tree
from .sddp import SDDPConfig, SDDPResult, run_sddp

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


def build_instance(config: dict) -> InventoryInstance:
    data = config["instance"]
    stages = int(data["stages"])
    demands = tuple(np.asarray(data["demands"], dtype=np.float64) for _ in range(stages))
    probabilities = tuple(
        np.asarray(data["probabilities"], dtype=np.float64) for _ in range(stages)
    )
    return InventoryInstance(
        demands=demands,
        probabilities=probabilities,
        order_capacity=float(data["order_capacity"]),
        order_cost=float(data["order_cost"]),
        holding_cost=float(data["holding_cost"]),
        shortage_cost=float(data["shortage_cost"]),
        initial_inventory=float(data.get("initial_inventory", 0.0)),
    )


def load_or_compute_exact(instance: InventoryInstance, path: Path) -> float:
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if payload.get("n_stages") == instance.n_stages:
            return float(payload["objective"])
    exact = exact_scenario_tree(instance)
    metadata = {
        "n_stages": instance.n_stages,
        "demands": [demand.tolist() for demand in instance.demands],
        "probabilities": [probability.tolist() for probability in instance.probabilities],
        "order_capacity": instance.order_capacity,
        "order_cost": instance.order_cost,
        "holding_cost": instance.holding_cost,
        "shortage_cost": instance.shortage_cost,
        "initial_inventory": instance.initial_inventory,
        "n_nodes": exact.n_nodes,
        "n_variables": exact.n_variables,
        "objective": exact.objective,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
    return exact.objective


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


def _make_config(defaults: dict, run: dict, seed: int) -> SDDPConfig:
    return SDDPConfig(
        name=str(run["name"]),
        workers=int(run["workers"]),
        forward_paths=int(defaults["forward_paths"]),
        cut_states=int(defaults["cut_states"]),
        max_iterations=int(defaults["max_iterations"]),
        ub_every=int(defaults["ub_every"]),
        target_gap=float(defaults["target_gap"]),
        seed=int(seed),
        execution=str(defaults["execution"]),
    )


def _trace_rows(result: SDDPResult, replicate_index: int) -> list[dict]:
    rows = []
    for checkpoint in result.trace:
        row = {
            "run": result.config.name,
            "replicate_index": replicate_index,
            "seed": result.config.seed,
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
):
    algorithm = config["algorithm"]
    runs = _run_definitions(config)
    if only:
        runs = [run for run in runs if run["name"] in only]
        missing = only - {run["name"] for run in runs}
        if missing:
            raise ValueError(f"unknown run(s): {sorted(missing)}")
    instance = build_instance(config)
    exact_objective = load_or_compute_exact(instance, _resolve(config["reference"]["path"]))
    seeds = [int(seed) for seed in (seeds_override or algorithm["seeds"])]
    summary_rows: list[dict] = []
    trace_rows: list[dict] = []

    for run in runs:
        for replicate_index, seed in enumerate(seeds):
            actual_config = _make_config(algorithm, run, seed)
            if serial_override:
                actual_config = replace(actual_config, execution="serial")
            result = run_sddp(instance, actual_config)
            summary = result.summary_row()
            summary["replicate_index"] = replicate_index
            summary["exact_objective"] = exact_objective
            summary["lower_bound_vs_exact_relative"] = float(
                (result.final_lower_bound - exact_objective)
                / max(1.0, abs(exact_objective))
            )
            summary["upper_bound_vs_exact_relative"] = float(
                (result.final_upper_bound - exact_objective)
                / max(1.0, abs(exact_objective))
            )
            summary_rows.append(summary)
            trace_rows.extend(_trace_rows(result, replicate_index))
            status = "reached" if result.reached else "not-reached"
            print(
                f"{actual_config.name:<12} seed={seed} iter={result.final_iteration:<3} "
                f"LB={result.final_lower_bound:.3f} UB={result.final_upper_bound:.3f} "
                f"gap={result.final_relative_gap:.3%} cuts={result.final_cut_count} "
                f"solves={result.final_stage_lp_solves} "
                f"opt={result.final_opt_seconds:.2f}s setup={result.setup_seconds:.2f}s {status}",
                flush=True,
            )
    return summary_rows, trace_rows, exact_objective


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
        outputs.get("summary", "results/3f_multistage_sddp/summary.csv")
    )
    trace_target = trace_path or _resolve(
        outputs.get("traces", "results/3f_multistage_sddp/traces.csv")
    )
    summary_target.parent.mkdir(parents=True, exist_ok=True)
    trace_target.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(summary_target, index=False)
    pd.DataFrame(trace_rows).to_csv(trace_target, index=False)
    return summary_target, trace_target
