"""Consensus and sharing ADMM for Lasso (course topic 2a).

Consensus ADMM splits the rows of the design matrix.  Sharing ADMM splits its
columns and keeps the prediction vector ``A x`` at the coordinator.  The
sharing ``x_i`` updates use the previous blocks (a Jacobi/parallel form), so a
sufficiently large penalty parameter is important for convergence.
"""

from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .data import feature_partition, row_partition
from .lasso import coordinate_descent, lasso_objective, soft_threshold

_FLOAT_BYTES = 8


@dataclass(frozen=True)
class ADMMConfig:
    name: str
    algorithm: str
    workers: int
    rho: float
    lam: float
    target_gap: float
    target_residual: float
    eval_every: int
    max_iterations: int
    inner_tol: float
    inner_max_sweeps: int
    partition_seed: int
    execution: str


@dataclass
class ADMMResult:
    config: ADMMConfig
    n_samples: int
    n_features: int
    reference_objective: float
    max_iterations: int
    setup_seconds: float = 0.0
    evaluation_seconds: float = 0.0
    final_iteration: int = 0
    final_objective: float = float("nan")
    final_gap: float = float("nan")
    final_primal_residual: float = float("nan")
    final_dual_residual: float = float("nan")
    final_opt_seconds: float = 0.0
    final_wall_seconds: float = 0.0
    final_communication_rounds: int = 0
    final_communication_bytes: int = 0
    final_local_solves: int = 0
    final_inner_sweeps: int = 0
    n_evaluations: int = 0
    reached: bool = False
    iterations_to_target: int | None = None
    communication_rounds_to_target: int | None = None
    communication_bytes_to_target: int | None = None
    local_solves_to_target: int | None = None
    inner_sweeps_to_target: int | None = None
    time_to_target: float | None = None
    wall_time_to_target: float | None = None
    objective_at_target: float | None = None
    gap_at_target: float | None = None
    primal_residual_at_target: float | None = None
    dual_residual_at_target: float | None = None
    trace: list[dict[str, object]] = field(default_factory=list)

    def summary_row(self) -> dict[str, object]:
        cfg = self.config
        return {
            "run": cfg.name,
            "algorithm": cfg.algorithm,
            "execution": cfg.execution,
            "workers": cfg.workers,
            "rho": cfg.rho,
            "lambda": cfg.lam,
            "partition_seed": cfg.partition_seed,
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "target_gap": cfg.target_gap,
            "target_residual": cfg.target_residual,
            "max_iterations": self.max_iterations,
            "reached": self.reached,
            "iterations_to_target": self.iterations_to_target,
            "communication_rounds_to_target": self.communication_rounds_to_target,
            "communication_bytes_to_target": self.communication_bytes_to_target,
            "local_solves_to_target": self.local_solves_to_target,
            "inner_sweeps_to_target": self.inner_sweeps_to_target,
            "time_to_target": self.time_to_target,
            "wall_time_to_target": self.wall_time_to_target,
            "objective_at_target": self.objective_at_target,
            "gap_at_target": self.gap_at_target,
            "primal_residual_at_target": self.primal_residual_at_target,
            "dual_residual_at_target": self.dual_residual_at_target,
            "final_iteration": self.final_iteration,
            "final_objective": self.final_objective,
            "final_gap": self.final_gap,
            "final_primal_residual": self.final_primal_residual,
            "final_dual_residual": self.final_dual_residual,
            "final_opt_seconds": self.final_opt_seconds,
            "final_wall_seconds": self.final_wall_seconds,
            "final_communication_rounds": self.final_communication_rounds,
            "final_communication_bytes": self.final_communication_bytes,
            "final_local_solves": self.final_local_solves,
            "final_inner_sweeps": self.final_inner_sweeps,
            "setup_seconds": self.setup_seconds,
            "evaluation_seconds": self.evaluation_seconds,
            "n_evaluations": self.n_evaluations,
            "reference_objective": self.reference_objective,
            "inner_tol": cfg.inner_tol,
            "inner_max_sweeps": cfg.inner_max_sweeps,
            "eval_every": cfg.eval_every,
        }


def _communication_rounds(iterations: int, workers: int) -> int:
    return iterations if workers > 1 else 0


def _communication_bytes(
    algorithm: str,
    iterations: int,
    workers: int,
    n_samples: int,
    n_features: int,
) -> int:
    if workers <= 1:
        return 0
    if algorithm == "consensus":
        return int(iterations * workers * 2 * n_features * _FLOAT_BYTES)
    if algorithm == "sharing":
        # Each worker receives an n-vector and returns an n-vector plus one
        # scalar (the local L1 norm used for the objective).
        return int(iterations * workers * (2 * n_samples + 1) * _FLOAT_BYTES)
    raise ValueError(f"unknown algorithm: {algorithm!r}")


def _new_result(
    config: ADMMConfig,
    *,
    n_samples: int,
    n_features: int,
    reference_objective: float,
    max_iterations: int,
) -> ADMMResult:
    return ADMMResult(
        config=config,
        n_samples=n_samples,
        n_features=n_features,
        reference_objective=reference_objective,
        max_iterations=max_iterations,
    )


def _make_checkpoint(
    *,
    algorithm: str,
    iteration: int,
    objective: float,
    reference_objective: float,
    primal_residual: float,
    dual_residual: float,
    workers: int,
    n_samples: int,
    n_features: int,
    local_solves: int,
    inner_sweeps: int,
    opt_seconds: float,
    wall_seconds: float,
    target_gap: float,
    target_residual: float,
) -> dict[str, object]:
    gap = objective - reference_objective
    return {
        "iteration": iteration,
        "objective": objective,
        "gap": gap,
        "primal_residual": primal_residual,
        "dual_residual": dual_residual,
        "communication_rounds": _communication_rounds(iteration, workers),
        "communication_bytes": _communication_bytes(
            algorithm, iteration, workers, n_samples, n_features
        ),
        "local_solves": local_solves,
        "inner_sweeps": inner_sweeps,
        "opt_seconds": opt_seconds,
        "wall_seconds": wall_seconds,
        "reached": bool(gap <= target_gap and primal_residual <= target_residual),
    }


def _maybe_record_target(result: ADMMResult, checkpoint: dict[str, object]) -> None:
    if result.reached or not bool(checkpoint["reached"]):
        return
    result.reached = True
    result.iterations_to_target = int(checkpoint["iteration"])
    result.communication_rounds_to_target = int(checkpoint["communication_rounds"])
    result.communication_bytes_to_target = int(checkpoint["communication_bytes"])
    result.local_solves_to_target = int(checkpoint["local_solves"])
    result.inner_sweeps_to_target = int(checkpoint["inner_sweeps"])
    result.time_to_target = float(checkpoint["opt_seconds"])
    result.wall_time_to_target = float(checkpoint["wall_seconds"])
    result.objective_at_target = float(checkpoint["objective"])
    result.gap_at_target = float(checkpoint["gap"])
    result.primal_residual_at_target = float(checkpoint["primal_residual"])
    result.dual_residual_at_target = float(checkpoint["dual_residual"])


def _finish_result(result: ADMMResult, checkpoint: dict[str, object]) -> None:
    result.final_iteration = int(checkpoint["iteration"])
    result.final_objective = float(checkpoint["objective"])
    result.final_gap = float(checkpoint["gap"])
    result.final_primal_residual = float(checkpoint["primal_residual"])
    result.final_dual_residual = float(checkpoint["dual_residual"])
    result.final_opt_seconds = float(checkpoint["opt_seconds"])
    result.final_wall_seconds = float(checkpoint["wall_seconds"])
    result.final_communication_rounds = int(checkpoint["communication_rounds"])
    result.final_communication_bytes = int(checkpoint["communication_bytes"])
    result.final_local_solves = int(checkpoint["local_solves"])
    result.final_inner_sweeps = int(checkpoint["inner_sweeps"])


def _consensus_worker(connection, A_part: np.ndarray, b_part: np.ndarray, rho: float) -> None:
    local_G = A_part.T @ A_part
    local_c = A_part.T @ b_part
    factor = cho_factor(local_G + rho * np.eye(A_part.shape[1]), lower=True)
    try:
        connection.send(("ready",))
        while True:
            message = connection.recv()
            if message is None:
                break
            z_minus_u = message
            local_x = cho_solve(factor, local_c + rho * z_minus_u)
            connection.send(local_x)
    finally:
        connection.close()


def _sharing_worker(
    connection,
    A_block: np.ndarray,
    *,
    local_lam: float,
    inner_tol: float,
    inner_max_sweeps: int,
) -> None:
    local_G = A_block.T @ A_block
    local_x = np.zeros(A_block.shape[1], dtype=np.float64)
    local_s = np.zeros(A_block.shape[0], dtype=np.float64)
    try:
        connection.send(("ready",))
        while True:
            message = connection.recv()
            if message is None:
                break
            q = message
            local_c = A_block.T @ (q + local_s)
            local_x, sweeps = coordinate_descent(
                local_G,
                local_c,
                local_lam,
                x0=local_x,
                tol=inner_tol,
                max_sweeps=inner_max_sweeps,
            )
            local_s = A_block @ local_x
            connection.send((local_s, float(np.sum(np.abs(local_x))), sweeps))
    finally:
        connection.close()


def _consensus_serial(
    A: np.ndarray,
    b: np.ndarray,
    config: ADMMConfig,
    reference_objective: float,
) -> ADMMResult:
    n, p = A.shape
    result = _new_result(
        config,
        n_samples=n,
        n_features=p,
        reference_objective=reference_objective,
        max_iterations=config.max_iterations,
    )
    row_parts = row_partition(n, config.workers, config.partition_seed)
    A_parts = [A[indices] for indices in row_parts]
    b_parts = [b[indices] for indices in row_parts]
    factors = [
        cho_factor(A_part.T @ A_part + config.rho * np.eye(p), lower=True)
        for A_part in A_parts
    ]
    local_c = [A_part.T @ b_part for A_part, b_part in zip(A_parts, b_parts)]
    local_x = [np.zeros(p, dtype=np.float64) for _ in range(config.workers)]
    z = np.zeros(p, dtype=np.float64)
    u = [np.zeros(p, dtype=np.float64) for _ in range(config.workers)]

    initial = _make_checkpoint(
        algorithm="consensus",
        iteration=0,
        objective=lasso_objective(A, b, z, config.lam),
        reference_objective=reference_objective,
        primal_residual=0.0,
        dual_residual=0.0,
        workers=config.workers,
        n_samples=n,
        n_features=p,
        local_solves=0,
        inner_sweeps=0,
        opt_seconds=0.0,
        wall_seconds=0.0,
        target_gap=config.target_gap,
        target_residual=config.target_residual,
    )
    result.trace.append(initial)
    result.n_evaluations = 1
    result.final_objective = float(initial["objective"])
    result.final_gap = float(initial["gap"])
    result.final_primal_residual = float(initial["primal_residual"])
    result.final_dual_residual = float(initial["dual_residual"])
    _maybe_record_target(result, initial)

    opt_seconds = 0.0
    wall_start = time.perf_counter()
    eval_seconds = 0.0
    final_checkpoint = initial
    previous_z = z.copy()
    inner_sweeps_total = 0
    try:
        for iteration in range(1, config.max_iterations + 1):
            round_start = time.perf_counter()
            local_x = [
                cho_solve(factors[rank], local_c[rank] + config.rho * (z - u[rank]))
                for rank in range(config.workers)
            ]
            z = soft_threshold(
                np.mean([local_x[rank] + u[rank] for rank in range(config.workers)], axis=0),
                config.lam / (config.rho * config.workers),
            )
            u = [u[rank] + local_x[rank] - z for rank in range(config.workers)]
            dual_residual = float(config.rho * config.workers * np.linalg.norm(z - previous_z))
            previous_z = z.copy()
            opt_seconds += time.perf_counter() - round_start

            if iteration % config.eval_every != 0 and iteration != config.max_iterations:
                continue
            eval_start = time.perf_counter()
            objective = lasso_objective(A, b, z, config.lam)
            primal_residual = float(
                max(np.linalg.norm(local_x[rank] - z) for rank in range(config.workers))
            )
            checkpoint = _make_checkpoint(
                algorithm="consensus",
                iteration=iteration,
                objective=objective,
                reference_objective=reference_objective,
                primal_residual=primal_residual,
                dual_residual=dual_residual,
                workers=config.workers,
                n_samples=n,
                n_features=p,
                local_solves=iteration * config.workers,
                inner_sweeps=inner_sweeps_total,
                opt_seconds=opt_seconds,
                wall_seconds=time.perf_counter() - wall_start,
                target_gap=config.target_gap,
                target_residual=config.target_residual,
            )
            eval_seconds += time.perf_counter() - eval_start
            result.n_evaluations += 1
            result.trace.append(checkpoint)
            _maybe_record_target(result, checkpoint)
            final_checkpoint = checkpoint
            if result.reached:
                break
    finally:
        _finish_result(result, final_checkpoint)

    result.evaluation_seconds = eval_seconds
    return result


def _consensus_process(
    A: np.ndarray,
    b: np.ndarray,
    config: ADMMConfig,
    reference_objective: float,
) -> ADMMResult:
    n, p = A.shape
    result = _new_result(
        config,
        n_samples=n,
        n_features=p,
        reference_objective=reference_objective,
        max_iterations=config.max_iterations,
    )
    row_parts = row_partition(n, config.workers, config.partition_seed)
    A_parts = [A[indices] for indices in row_parts]
    b_parts = [b[indices] for indices in row_parts]
    z = np.zeros(p, dtype=np.float64)
    u = [np.zeros(p, dtype=np.float64) for _ in range(config.workers)]
    local_x = [np.zeros(p, dtype=np.float64) for _ in range(config.workers)]
    context = mp.get_context("spawn")
    connections = []
    processes = []
    opt_seconds = 0.0
    eval_seconds = 0.0
    wall_start = 0.0
    previous_z = z.copy()
    final_checkpoint: dict[str, object] | None = None

    setup_start = time.perf_counter()
    try:
        for rank in range(config.workers):
            parent_connection, child_connection = context.Pipe()
            process = context.Process(
                target=_consensus_worker,
                args=(child_connection, A_parts[rank], b_parts[rank], config.rho),
                daemon=True,
            )
            process.start()
            child_connection.close()
            processes.append(process)
            connections.append(parent_connection)
            ready = parent_connection.recv()
            if ready != ("ready",):
                raise RuntimeError(f"worker {rank} sent unexpected startup message {ready!r}")
        result.setup_seconds = time.perf_counter() - setup_start

        initial = _make_checkpoint(
            algorithm="consensus",
            iteration=0,
            objective=lasso_objective(A, b, z, config.lam),
            reference_objective=reference_objective,
            primal_residual=0.0,
            dual_residual=0.0,
            workers=config.workers,
            n_samples=n,
            n_features=p,
            local_solves=0,
            inner_sweeps=0,
            opt_seconds=0.0,
            wall_seconds=0.0,
            target_gap=config.target_gap,
            target_residual=config.target_residual,
        )
        result.trace.append(initial)
        result.n_evaluations = 1
        result.final_objective = float(initial["objective"])
        result.final_gap = float(initial["gap"])
        result.final_primal_residual = float(initial["primal_residual"])
        result.final_dual_residual = float(initial["dual_residual"])
        _maybe_record_target(result, initial)
        wall_start = time.perf_counter()
        final_checkpoint = initial
        previous_z = z.copy()

        if not result.reached:
            for iteration in range(1, config.max_iterations + 1):
                round_start = time.perf_counter()
                for rank, connection in enumerate(connections):
                    connection.send(z - u[rank])
                local_x = [connection.recv() for connection in connections]
                z = soft_threshold(
                    np.mean([local_x[rank] + u[rank] for rank in range(config.workers)], axis=0),
                    config.lam / (config.rho * config.workers),
                )
                u = [u[rank] + local_x[rank] - z for rank in range(config.workers)]
                dual_residual = float(config.rho * config.workers * np.linalg.norm(z - previous_z))
                previous_z = z.copy()
                opt_seconds += time.perf_counter() - round_start

                if iteration % config.eval_every != 0 and iteration != config.max_iterations:
                    continue
                eval_start = time.perf_counter()
                objective = lasso_objective(A, b, z, config.lam)
                primal_residual = float(
                    max(np.linalg.norm(local_x[rank] - z) for rank in range(config.workers))
                )
                checkpoint = _make_checkpoint(
                    algorithm="consensus",
                    iteration=iteration,
                    objective=objective,
                    reference_objective=reference_objective,
                    primal_residual=primal_residual,
                    dual_residual=dual_residual,
                    workers=config.workers,
                    n_samples=n,
                    n_features=p,
                    local_solves=iteration * config.workers,
                    inner_sweeps=0,
                    opt_seconds=opt_seconds,
                    wall_seconds=time.perf_counter() - wall_start,
                    target_gap=config.target_gap,
                    target_residual=config.target_residual,
                )
                eval_seconds += time.perf_counter() - eval_start
                result.n_evaluations += 1
                result.trace.append(checkpoint)
                _maybe_record_target(result, checkpoint)
                final_checkpoint = checkpoint
                if result.reached:
                    break
    finally:
        for connection in connections:
            try:
                connection.send(None)
            except (BrokenPipeError, EOFError, OSError):
                pass
        for process in processes:
            process.join(timeout=5.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1.0)
        for connection in connections:
            connection.close()
        if final_checkpoint is not None:
            _finish_result(result, final_checkpoint)
            result.evaluation_seconds = eval_seconds
    return result


def _sharing_serial(
    A: np.ndarray,
    b: np.ndarray,
    config: ADMMConfig,
    reference_objective: float,
) -> ADMMResult:
    n, p = A.shape
    result = _new_result(
        config,
        n_samples=n,
        n_features=p,
        reference_objective=reference_objective,
        max_iterations=config.max_iterations,
    )
    feature_parts = feature_partition(p, config.workers, config.partition_seed)
    A_blocks = [A[:, indices] for indices in feature_parts]
    G_blocks = [A_block.T @ A_block for A_block in A_blocks]
    local_x = [
        np.zeros(A_block.shape[1], dtype=np.float64) for A_block in A_blocks
    ]
    local_s = [np.zeros(n, dtype=np.float64) for _ in range(config.workers)]
    s = np.zeros(n, dtype=np.float64)
    z = np.zeros(n, dtype=np.float64)
    u = np.zeros(n, dtype=np.float64)

    initial = _make_checkpoint(
        algorithm="sharing",
        iteration=0,
        objective=0.5 * np.dot(s - b, s - b),
        reference_objective=reference_objective,
        primal_residual=float(np.linalg.norm(s - z)),
        dual_residual=0.0,
        workers=config.workers,
        n_samples=n,
        n_features=p,
        local_solves=0,
        inner_sweeps=0,
        opt_seconds=0.0,
        wall_seconds=0.0,
        target_gap=config.target_gap,
        target_residual=config.target_residual,
    )
    result.trace.append(initial)
    result.n_evaluations = 1
    result.final_objective = float(initial["objective"])
    result.final_gap = float(initial["gap"])
    result.final_primal_residual = float(initial["primal_residual"])
    result.final_dual_residual = float(initial["dual_residual"])
    _maybe_record_target(result, initial)

    opt_seconds = 0.0
    wall_start = time.perf_counter()
    eval_seconds = 0.0
    final_checkpoint = initial
    previous_z = z.copy()
    inner_sweeps_total = 0
    local_lam = config.lam / config.rho
    try:
        for iteration in range(1, config.max_iterations + 1):
            round_start = time.perf_counter()
            q = z - u - s
            for block_index in range(config.workers):
                local_c = q + local_s[block_index]
                local_x[block_index], sweeps = coordinate_descent(
                    G_blocks[block_index],
                    A_blocks[block_index].T @ local_c,
                    local_lam,
                    x0=local_x[block_index],
                    tol=config.inner_tol,
                    max_sweeps=config.inner_max_sweeps,
                )
                inner_sweeps_total += sweeps
                local_s[block_index] = A_blocks[block_index] @ local_x[block_index]
            s = np.sum(local_s, axis=0)
            z = (b + config.rho * (s + u)) / (1.0 + config.rho)
            u = u + s - z
            dual_residual = float(config.rho * np.linalg.norm(A.T @ (z - previous_z)))
            previous_z = z.copy()
            opt_seconds += time.perf_counter() - round_start

            if iteration % config.eval_every != 0 and iteration != config.max_iterations:
                continue
            eval_start = time.perf_counter()
            objective = float(
                0.5 * np.dot(s - b, s - b)
                + config.lam * sum(np.sum(np.abs(x)) for x in local_x)
            )
            primal_residual = float(np.linalg.norm(s - z))
            checkpoint = _make_checkpoint(
                algorithm="sharing",
                iteration=iteration,
                objective=objective,
                reference_objective=reference_objective,
                primal_residual=primal_residual,
                dual_residual=dual_residual,
                workers=config.workers,
                n_samples=n,
                n_features=p,
                local_solves=iteration * config.workers,
                inner_sweeps=inner_sweeps_total,
                opt_seconds=opt_seconds,
                wall_seconds=time.perf_counter() - wall_start,
                target_gap=config.target_gap,
                target_residual=config.target_residual,
            )
            eval_seconds += time.perf_counter() - eval_start
            result.n_evaluations += 1
            result.trace.append(checkpoint)
            _maybe_record_target(result, checkpoint)
            final_checkpoint = checkpoint
            if result.reached:
                break
    finally:
        _finish_result(result, final_checkpoint)

    result.evaluation_seconds = eval_seconds
    return result


def _sharing_process(
    A: np.ndarray,
    b: np.ndarray,
    config: ADMMConfig,
    reference_objective: float,
) -> ADMMResult:
    n, p = A.shape
    result = _new_result(
        config,
        n_samples=n,
        n_features=p,
        reference_objective=reference_objective,
        max_iterations=config.max_iterations,
    )
    feature_parts = feature_partition(p, config.workers, config.partition_seed)
    A_blocks = [A[:, indices] for indices in feature_parts]
    s = np.zeros(n, dtype=np.float64)
    z = np.zeros(n, dtype=np.float64)
    u = np.zeros(n, dtype=np.float64)
    local_s = [np.zeros(n, dtype=np.float64) for _ in range(config.workers)]
    local_l1 = [0.0 for _ in range(config.workers)]
    context = mp.get_context("spawn")
    connections = []
    processes = []
    opt_seconds = 0.0
    eval_seconds = 0.0
    wall_start = 0.0
    previous_z = z.copy()
    inner_sweeps_total = 0
    final_checkpoint: dict[str, object] | None = None
    local_lam = config.lam / config.rho

    setup_start = time.perf_counter()
    try:
        for rank in range(config.workers):
            parent_connection, child_connection = context.Pipe()
            process = context.Process(
                target=_sharing_worker,
                args=(child_connection, A_blocks[rank]),
                kwargs={
                    "local_lam": local_lam,
                    "inner_tol": config.inner_tol,
                    "inner_max_sweeps": config.inner_max_sweeps,
                },
                daemon=True,
            )
            process.start()
            child_connection.close()
            processes.append(process)
            connections.append(parent_connection)
            ready = parent_connection.recv()
            if ready != ("ready",):
                raise RuntimeError(f"worker {rank} sent unexpected startup message {ready!r}")
        result.setup_seconds = time.perf_counter() - setup_start

        initial = _make_checkpoint(
            algorithm="sharing",
            iteration=0,
            objective=0.5 * np.dot(s - b, s - b),
            reference_objective=reference_objective,
            primal_residual=float(np.linalg.norm(s - z)),
            dual_residual=0.0,
            workers=config.workers,
            n_samples=n,
            n_features=p,
            local_solves=0,
            inner_sweeps=0,
            opt_seconds=0.0,
            wall_seconds=0.0,
            target_gap=config.target_gap,
            target_residual=config.target_residual,
        )
        result.trace.append(initial)
        result.n_evaluations = 1
        result.final_objective = float(initial["objective"])
        result.final_gap = float(initial["gap"])
        result.final_primal_residual = float(initial["primal_residual"])
        result.final_dual_residual = float(initial["dual_residual"])
        _maybe_record_target(result, initial)
        wall_start = time.perf_counter()
        final_checkpoint = initial
        previous_z = z.copy()

        if not result.reached:
            for iteration in range(1, config.max_iterations + 1):
                round_start = time.perf_counter()
                q = z - u - s
                for connection in connections:
                    connection.send(q)
                received = [connection.recv() for connection in connections]
                for rank, (block_s, block_l1, sweeps) in enumerate(received):
                    local_s[rank] = block_s
                    local_l1[rank] = float(block_l1)
                    inner_sweeps_total += int(sweeps)
                s = np.sum(local_s, axis=0)
                z = (b + config.rho * (s + u)) / (1.0 + config.rho)
                u = u + s - z
                dual_residual = float(config.rho * np.linalg.norm(A.T @ (z - previous_z)))
                previous_z = z.copy()
                opt_seconds += time.perf_counter() - round_start

                if iteration % config.eval_every != 0 and iteration != config.max_iterations:
                    continue
                eval_start = time.perf_counter()
                objective = float(0.5 * np.dot(s - b, s - b) + config.lam * sum(local_l1))
                primal_residual = float(np.linalg.norm(s - z))
                checkpoint = _make_checkpoint(
                    algorithm="sharing",
                    iteration=iteration,
                    objective=objective,
                    reference_objective=reference_objective,
                    primal_residual=primal_residual,
                    dual_residual=dual_residual,
                    workers=config.workers,
                    n_samples=n,
                    n_features=p,
                    local_solves=iteration * config.workers,
                    inner_sweeps=inner_sweeps_total,
                    opt_seconds=opt_seconds,
                    wall_seconds=time.perf_counter() - wall_start,
                    target_gap=config.target_gap,
                    target_residual=config.target_residual,
                )
                eval_seconds += time.perf_counter() - eval_start
                result.n_evaluations += 1
                result.trace.append(checkpoint)
                _maybe_record_target(result, checkpoint)
                final_checkpoint = checkpoint
                if result.reached:
                    break
    finally:
        for connection in connections:
            try:
                connection.send(None)
            except (BrokenPipeError, EOFError, OSError):
                pass
        for process in processes:
            process.join(timeout=5.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1.0)
        for connection in connections:
            connection.close()
        if final_checkpoint is not None:
            _finish_result(result, final_checkpoint)
            result.evaluation_seconds = eval_seconds
    return result


def run_admm(
    A: np.ndarray,
    b: np.ndarray,
    config: ADMMConfig,
    reference_objective: float,
) -> ADMMResult:
    """Dispatch to consensus/sharing, serial/process implementation."""
    if A.ndim != 2 or b.ndim != 1 or A.shape[0] != b.shape[0]:
        raise ValueError("A and b have incompatible shapes")
    if config.workers < 1:
        raise ValueError("workers must be positive")
    if config.rho <= 0.0:
        raise ValueError("rho must be positive")
    if config.algorithm not in {"consensus", "sharing"}:
        raise ValueError(f"unknown algorithm: {config.algorithm!r}")
    if config.execution not in {"serial", "process"}:
        raise ValueError(f"unknown execution mode: {config.execution!r}")
    # P=1 has no inter-process exchange; use the direct loop for both algorithms.
    use_process = config.execution == "process" and config.workers > 1
    if config.algorithm == "consensus":
        if use_process:
            return _consensus_process(A, b, config, reference_objective)
        return _consensus_serial(A, b, config, reference_objective)
    if use_process:
        return _sharing_process(A, b, config, reference_objective)
    return _sharing_serial(A, b, config, reference_objective)
