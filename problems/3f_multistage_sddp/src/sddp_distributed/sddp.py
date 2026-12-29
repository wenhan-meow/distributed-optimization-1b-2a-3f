"""Synchronous parallel SDDP for the finite multistage inventory model."""

from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import dataclass, field

import numpy as np

from .model import (
    InventoryInstance,
    averaged_cut,
    enumerate_demand_paths,
    lower_bound,
    sample_path_indices,
    simulate_path,
    solve_stage,
)

_FLOAT_BYTES = 8


@dataclass(frozen=True)
class SDDPConfig:
    name: str
    workers: int
    forward_paths: int
    cut_states: int
    max_iterations: int
    ub_every: int
    target_gap: float
    seed: int
    execution: str


@dataclass
class SDDPResult:
    config: SDDPConfig
    n_stages: int
    n_scenarios: int
    setup_seconds: float = 0.0
    final_iteration: int = 0
    final_lower_bound: float = float("nan")
    final_upper_bound: float = float("nan")
    final_gap: float = float("nan")
    final_relative_gap: float = float("nan")
    final_cut_count: int = 0
    final_stage_lp_solves: int = 0
    final_opt_seconds: float = 0.0
    final_wall_seconds: float = 0.0
    final_communication_rounds: int = 0
    final_communication_bytes: int = 0
    n_ub_evaluations: int = 0
    reached: bool = False
    iterations_to_target: int | None = None
    lower_bound_at_target: float | None = None
    upper_bound_at_target: float | None = None
    relative_gap_at_target: float | None = None
    cut_count_at_target: int | None = None
    stage_lp_solves_to_target: int | None = None
    time_to_target: float | None = None
    wall_time_to_target: float | None = None
    communication_rounds_to_target: int | None = None
    communication_bytes_to_target: int | None = None
    trace: list[dict[str, object]] = field(default_factory=list)

    def summary_row(self) -> dict[str, object]:
        cfg = self.config
        return {
            "run": cfg.name,
            "execution": cfg.execution,
            "workers": cfg.workers,
            "forward_paths": cfg.forward_paths,
            "cut_states": cfg.cut_states,
            "max_iterations": cfg.max_iterations,
            "ub_every": cfg.ub_every,
            "target_gap": cfg.target_gap,
            "seed": cfg.seed,
            "n_stages": self.n_stages,
            "n_scenarios": self.n_scenarios,
            "reached": self.reached,
            "iterations_to_target": self.iterations_to_target,
            "lower_bound_at_target": self.lower_bound_at_target,
            "upper_bound_at_target": self.upper_bound_at_target,
            "relative_gap_at_target": self.relative_gap_at_target,
            "cut_count_at_target": self.cut_count_at_target,
            "stage_lp_solves_to_target": self.stage_lp_solves_to_target,
            "time_to_target": self.time_to_target,
            "wall_time_to_target": self.wall_time_to_target,
            "communication_rounds_to_target": self.communication_rounds_to_target,
            "communication_bytes_to_target": self.communication_bytes_to_target,
            "final_iteration": self.final_iteration,
            "final_lower_bound": self.final_lower_bound,
            "final_upper_bound": self.final_upper_bound,
            "final_gap": self.final_gap,
            "final_relative_gap": self.final_relative_gap,
            "final_cut_count": self.final_cut_count,
            "final_stage_lp_solves": self.final_stage_lp_solves,
            "final_opt_seconds": self.final_opt_seconds,
            "final_wall_seconds": self.final_wall_seconds,
            "final_communication_rounds": self.final_communication_rounds,
            "final_communication_bytes": self.final_communication_bytes,
            "setup_seconds": self.setup_seconds,
            "n_ub_evaluations": self.n_ub_evaluations,
        }


def _cut_parameters(cuts: list[list[tuple[float, float]]]) -> int:
    return sum(len(cut_list) for cut_list in cuts[2:])


def _cut_broadcast_bytes(
    cuts: list[list[tuple[float, float]]],
    workers: int,
) -> int:
    if workers <= 1:
        return 0
    return int(workers * 2 * _cut_parameters(cuts) * _FLOAT_BYTES)


def _split(items: list, workers: int) -> list[list]:
    """Split into contiguous chunks so concatenating results preserves order."""
    if workers <= 1:
        return [items]
    n_items = len(items)
    base, remainder = divmod(n_items, workers)
    chunks: list[list] = []
    start = 0
    for index in range(workers):
        size = base + (1 if index < remainder else 0)
        chunks.append(items[start : start + size])
        start += size
    return chunks


def _empty_cuts(n_stages: int) -> list[list[tuple[float, float]]]:
    cuts: list[list[tuple[float, float]]] = [[] for _ in range(n_stages + 2)]
    for stage in range(2, n_stages + 1):
        cuts[stage] = [(0.0, 0.0)]
    return cuts


def _cut_counts(cuts: list[list[tuple[float, float]]]) -> list[int]:
    return [len(cuts[stage]) for stage in range(2, len(cuts))]


def _relative_gap(upper: float, lower: float) -> float:
    return float((upper - lower) / max(1.0, abs(upper)))


def _make_trace(
    *,
    iteration: int,
    lower: float,
    upper: float | None,
    cuts: list[list[tuple[float, float]]],
    stage_lp_solves: int,
    ub_evaluations: int,
    communication_rounds: int,
    communication_bytes: int,
    opt_seconds: float,
    wall_seconds: float,
    target_gap: float,
) -> dict[str, object]:
    if upper is None:
        gap = None
        relative = None
        reached = False
    else:
        gap = float(upper - lower)
        relative = _relative_gap(upper, lower)
        reached = bool(relative <= target_gap)
    return {
        "iteration": iteration,
        "lower_bound": lower,
        "upper_bound": upper,
        "gap": gap,
        "relative_gap": relative,
        "cut_counts": _cut_counts(cuts),
        "total_cuts": _cut_parameters(cuts),
        "stage_lp_solves": stage_lp_solves,
        "ub_evaluations": ub_evaluations,
        "communication_rounds": communication_rounds,
        "communication_bytes": communication_bytes,
        "opt_seconds": opt_seconds,
        "wall_seconds": wall_seconds,
        "reached": reached,
    }


def _record_target(result: SDDPResult, trace_row: dict[str, object]) -> None:
    if result.reached or not bool(trace_row["reached"]):
        return
    result.reached = True
    result.iterations_to_target = int(trace_row["iteration"])
    result.lower_bound_at_target = float(trace_row["lower_bound"])
    result.upper_bound_at_target = float(trace_row["upper_bound"])
    result.relative_gap_at_target = float(trace_row["relative_gap"])
    result.cut_count_at_target = int(trace_row["total_cuts"])
    result.stage_lp_solves_to_target = int(trace_row["stage_lp_solves"])
    result.time_to_target = float(trace_row["opt_seconds"])
    result.wall_time_to_target = float(trace_row["wall_seconds"])
    result.communication_rounds_to_target = int(trace_row["communication_rounds"])
    result.communication_bytes_to_target = int(trace_row["communication_bytes"])


def _finalize(result: SDDPResult, trace_row: dict[str, object]) -> None:
    result.final_iteration = int(trace_row["iteration"])
    result.final_lower_bound = float(trace_row["lower_bound"])
    if trace_row["upper_bound"] is not None:
        result.final_upper_bound = float(trace_row["upper_bound"])
        result.final_gap = float(trace_row["gap"])
        result.final_relative_gap = float(trace_row["relative_gap"])
    result.final_cut_count = int(trace_row["total_cuts"])
    result.final_stage_lp_solves = int(trace_row["stage_lp_solves"])
    result.final_opt_seconds = float(trace_row["opt_seconds"])
    result.final_wall_seconds = float(trace_row["wall_seconds"])
    result.final_communication_rounds = int(trace_row["communication_rounds"])
    result.final_communication_bytes = int(trace_row["communication_bytes"])
    result.n_ub_evaluations = int(trace_row["ub_evaluations"])


def _worker_main(connection, instance: InventoryInstance) -> None:
    try:
        connection.send(("ready",))
        while True:
            message = connection.recv()
            if message is None:
                break
            task = message[0]
            if task == "forward":
                _, cuts, seeds = message
                results = []
                for seed in seeds:
                    rng = np.random.default_rng(int(seed))
                    indices = sample_path_indices(instance, rng)
                    cost, states = simulate_path(instance, cuts, indices)
                    results.append((cost, states))
                connection.send(results)
            elif task == "backward":
                _, stage, incoming_states, future_cuts = message
                cut, count = averaged_cut(
                    instance,
                    stage=stage,
                    incoming_states=incoming_states,
                    future_cuts=future_cuts,
                )
                connection.send((cut[0], cut[1], count))
            elif task == "evaluate":
                _, cuts, paths = message
                costs = []
                for indices in paths:
                    cost, _ = simulate_path(instance, cuts, indices)
                    costs.append(cost)
                connection.send(costs)
            else:
                raise ValueError(f"unknown worker task: {task!r}")
    finally:
        connection.close()


class _SerialRuntime:
    def __init__(self, instance: InventoryInstance, workers: int):
        self.instance = instance

    def forward(self, cuts, seeds):
        results = []
        for seed in seeds:
            rng = np.random.default_rng(int(seed))
            indices = sample_path_indices(self.instance, rng)
            cost, states = simulate_path(self.instance, cuts, indices)
            results.append((cost, states))
        return results

    def backward(self, cuts, stage, incoming_states):
        # ``stage`` is zero-based.  The future-value cuts for that stage are
        # V_{stage+2}, i.e. cuts[stage+2].  Off-by-one here silently makes the
        # cuts invalid and can produce a lower bound above the true optimum.
        return averaged_cut(
            self.instance,
            stage=stage,
            incoming_states=incoming_states,
            future_cuts=cuts[stage + 2],
        )

    def evaluate(self, cuts, paths):
        return [simulate_path(self.instance, cuts, path)[0] for path in paths]

    def close(self):
        return None


class _ProcessRuntime:
    def __init__(self, instance: InventoryInstance, workers: int):
        self.workers = workers
        context = mp.get_context("spawn")
        self.connections = []
        self.processes = []
        self.setup_seconds = 0.0
        start = time.perf_counter()
        for _ in range(workers):
            parent_connection, child_connection = context.Pipe()
            process = context.Process(
                target=_worker_main,
                args=(child_connection, instance),
                daemon=True,
            )
            process.start()
            child_connection.close()
            self.processes.append(process)
            self.connections.append(parent_connection)
            ready = parent_connection.recv()
            if ready != ("ready",):
                raise RuntimeError(f"worker sent unexpected startup message {ready!r}")
        self.setup_seconds = time.perf_counter() - start

    def forward(self, cuts, seeds):
        chunks = _split(list(seeds), self.workers)
        for connection, chunk in zip(self.connections, chunks):
            connection.send(("forward", cuts, chunk))
        results = []
        for connection in self.connections:
            results.extend(connection.recv())
        return results

    def backward(self, cuts, stage, incoming_states):
        chunks = _split(list(incoming_states), self.workers)
        future_cuts = cuts[stage + 2]
        for connection, chunk in zip(self.connections, chunks):
            connection.send(("backward", stage, chunk, future_cuts))
        intercept_sum = slope_sum = 0.0
        count = 0
        for connection in self.connections:
            intercept, slope, chunk_count = connection.recv()
            intercept_sum += intercept * chunk_count
            slope_sum += slope * chunk_count
            count += chunk_count
        return intercept_sum / max(1, count), slope_sum / max(1, count), count

    def evaluate(self, cuts, paths):
        chunks = _split(list(paths), self.workers)
        for connection, chunk in zip(self.connections, chunks):
            connection.send(("evaluate", cuts, chunk))
        costs = []
        for connection in self.connections:
            costs.extend(connection.recv())
        return costs

    def close(self):
        for connection in self.connections:
            try:
                connection.send(None)
            except (BrokenPipeError, EOFError, OSError):
                pass
        for process in self.processes:
            process.join(timeout=5.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1.0)
        for connection in self.connections:
            connection.close()


def run_sddp(instance: InventoryInstance, config: SDDPConfig) -> SDDPResult:
    """Run synchronous SDDP with an exact finite-scenario policy upper bound."""
    if config.workers < 1:
        raise ValueError("workers must be positive")
    if config.forward_paths < config.cut_states or config.cut_states < 1:
        raise ValueError("cut_states must be between 1 and forward_paths")
    if config.ub_every < 1 or config.max_iterations < 1:
        raise ValueError("ub_every and max_iterations must be positive")
    if config.execution not in {"serial", "process"}:
        raise ValueError(f"unknown execution mode: {config.execution!r}")

    paths, path_probabilities = enumerate_demand_paths(instance)
    n_stages = instance.n_stages
    result = SDDPResult(
        config=config,
        n_stages=n_stages,
        n_scenarios=len(paths),
    )
    use_process = config.execution == "process" and config.workers > 1
    runtime = (
        _ProcessRuntime(instance, config.workers)
        if use_process
        else _SerialRuntime(instance, min(config.workers, 1))
    )
    if use_process:
        result.setup_seconds = runtime.setup_seconds

    cuts = _empty_cuts(n_stages)
    master_rng = np.random.default_rng(config.seed)
    stage_lp_solves = 0
    ub_evaluations = 0
    communication_rounds = 0
    communication_bytes = 0
    opt_seconds = 0.0
    best_upper = float("inf")
    wall_start = time.perf_counter()
    trace: list[dict[str, object]] = []
    final_trace: dict[str, object] | None = None

    def evaluate_upper() -> tuple[float, int]:
        nonlocal stage_lp_solves, ub_evaluations, communication_rounds, communication_bytes, opt_seconds
        nonlocal cuts
        start = time.perf_counter()
        costs = runtime.evaluate(cuts, paths)
        upper = float(np.dot(path_probabilities, np.asarray(costs, dtype=np.float64)))
        stage_lp_solves += len(paths) * n_stages
        ub_evaluations += 1
        if config.workers > 1:
            communication_rounds += 1
            communication_bytes += _cut_broadcast_bytes(cuts, config.workers)
        opt_seconds += time.perf_counter() - start
        return upper, len(paths) * n_stages

    def make_row(iteration: int, lower: float, upper: float | None) -> dict[str, object]:
        # Keep the best feasible policy found so far.  The current policy is
        # not necessarily monotone, but the minimum over evaluated policies is
        # still a valid upper bound.
        nonlocal best_upper
        if upper is not None:
            best_upper = min(best_upper, float(upper))
            upper = best_upper
        return _make_trace(
            iteration=iteration,
            lower=lower,
            upper=upper,
            cuts=cuts,
            stage_lp_solves=stage_lp_solves,
            ub_evaluations=ub_evaluations,
            communication_rounds=communication_rounds,
            communication_bytes=communication_bytes,
            opt_seconds=opt_seconds,
            wall_seconds=time.perf_counter() - wall_start,
            target_gap=config.target_gap,
        )

    try:
        stage_start = time.perf_counter()
        lower, count = lower_bound(instance, cuts)
        stage_lp_solves += count
        opt_seconds += time.perf_counter() - stage_start
        upper, _ = evaluate_upper()
        initial_row = make_row(0, lower, upper)
        trace.append(initial_row)
        final_trace = initial_row
        _record_target(result, initial_row)
        if not result.reached:
            for iteration in range(1, config.max_iterations + 1):
                iteration_start = time.perf_counter()
                seeds = [int(value) for value in master_rng.integers(0, 2**32, size=config.forward_paths)]
                if config.workers > 1:
                    communication_rounds += 1
                    communication_bytes += _cut_broadcast_bytes(cuts, config.workers)
                forward_results = runtime.forward(cuts, seeds)
                stage_lp_solves += config.forward_paths * n_stages
                selected = forward_results[: config.cut_states]
                for stage in range(n_stages, 1, -1):
                    incoming_states = [states[stage - 1] for _, states in selected]
                    if config.workers > 1:
                        communication_bytes += _cut_broadcast_bytes(cuts, config.workers)
                    cut_result = runtime.backward(cuts, stage - 1, incoming_states)
                    if len(cut_result) == 3:
                        intercept, slope, count = cut_result
                    else:  # serial runtime returns ((intercept, slope), count)
                        (intercept, slope), count = cut_result
                    cuts[stage].append((float(intercept), float(slope)))
                    stage_lp_solves += int(count)
                lb_start = time.perf_counter()
                lower, count = lower_bound(instance, cuts)
                stage_lp_solves += count
                # The whole forward/backward/lower-bound block is timing the
                # optimization loop; evaluation of the upper bound is timed
                # separately inside evaluate_upper().
                opt_seconds += time.perf_counter() - iteration_start
                should_evaluate = iteration % config.ub_every == 0 or iteration == config.max_iterations
                upper = None
                if should_evaluate:
                    upper, _ = evaluate_upper()
                row = make_row(iteration, lower, upper)
                trace.append(row)
                final_trace = row
                _record_target(result, row)
                if result.reached:
                    break
    finally:
        runtime.close()

    if final_trace is not None:
        _finalize(result, final_trace)
    result.trace = trace
    result.final_opt_seconds = opt_seconds
    result.final_wall_seconds = time.perf_counter() - wall_start
    return result
