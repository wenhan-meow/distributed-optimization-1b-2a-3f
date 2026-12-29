"""Synchronous mini-batch SGD / Local SGD trainers for 1b.

The primary execution mode uses persistent worker processes so that wall-clock
measurements include real inter-process model exchange.  A serial mode is also
provided for tests and quick numerical checks; its workers run sequentially, so
its timings must not be used as parallel speedups.
"""

from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
from scipy.special import expit

from .data import make_partitions
from .logistic import objective

_FLOAT_BYTES = 8


@dataclass(frozen=True)
class TrainConfig:
    """All algorithm parameters for one run."""

    name: str
    workers: int
    local_steps: int
    batch_size: int
    batch_mode: str
    max_epochs: int
    lr0: float
    lr_t0: float
    lam: float
    target_gap: float
    eval_every: int
    partition: str
    partition_seed: int
    train_seed: int
    execution: str

    @property
    def local_batch(self) -> int:
        if self.batch_mode == "global":
            if self.batch_size % self.workers != 0:
                raise ValueError(
                    f"global batch size {self.batch_size} is not divisible by "
                    f"workers={self.workers}"
                )
            return self.batch_size // self.workers
        if self.batch_mode == "per_worker":
            return self.batch_size
        raise ValueError(f"unknown batch_mode: {self.batch_mode!r}")

    @property
    def total_batch(self) -> int:
        return self.local_batch * self.workers


@dataclass
class TrainingResult:
    """Summary plus the quality trace for one replicated run."""

    config: TrainConfig
    n_samples: int
    n_features: int
    reference_objective: float
    max_rounds: int
    local_batch: int
    total_batch: int
    setup_seconds: float = 0.0
    evaluation_seconds: float = 0.0
    final_round: int = 0
    final_objective: float = float("nan")
    final_gap: float = float("nan")
    final_opt_seconds: float = 0.0
    final_wall_seconds: float = 0.0
    final_communication_rounds: int = 0
    final_communication_bytes: int = 0
    final_sample_gradients: int = 0
    final_local_steps_per_worker: int = 0
    final_local_drift_mean: float = 0.0
    n_evaluations: int = 0
    reached: bool = False
    rounds_to_target: int | None = None
    local_steps_to_target: int | None = None
    sample_gradients_to_target: int | None = None
    communication_rounds_to_target: int | None = None
    communication_bytes_to_target: int | None = None
    time_to_target: float | None = None
    wall_time_to_target: float | None = None
    objective_at_target: float | None = None
    gap_at_target: float | None = None
    local_drift_at_target: float | None = None
    trace: list[dict[str, object]] = field(default_factory=list)

    def summary_row(self) -> dict[str, object]:
        """Flatten the result into one CSV-friendly row."""
        cfg = self.config
        return {
            "run": cfg.name,
            "execution": cfg.execution,
            "workers": cfg.workers,
            "local_steps": cfg.local_steps,
            "batch_mode": cfg.batch_mode,
            "batch_size": cfg.batch_size,
            "local_batch": self.local_batch,
            "total_batch": self.total_batch,
            "partition": cfg.partition,
            "partition_seed": cfg.partition_seed,
            "train_seed": cfg.train_seed,
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "lambda": cfg.lam,
            "lr0": cfg.lr0,
            "lr_t0": cfg.lr_t0,
            "target_gap": cfg.target_gap,
            "max_epochs": cfg.max_epochs,
            "max_rounds": self.max_rounds,
            "reached": self.reached,
            "rounds_to_target": self.rounds_to_target,
            "local_steps_to_target": self.local_steps_to_target,
            "sample_gradients_to_target": self.sample_gradients_to_target,
            "communication_rounds_to_target": self.communication_rounds_to_target,
            "communication_bytes_to_target": self.communication_bytes_to_target,
            "time_to_target": self.time_to_target,
            "wall_time_to_target": self.wall_time_to_target,
            "objective_at_target": self.objective_at_target,
            "gap_at_target": self.gap_at_target,
            "local_drift_at_target": self.local_drift_at_target,
            "final_round": self.final_round,
            "final_objective": self.final_objective,
            "final_gap": self.final_gap,
            "final_opt_seconds": self.final_opt_seconds,
            "final_wall_seconds": self.final_wall_seconds,
            "final_communication_rounds": self.final_communication_rounds,
            "final_communication_bytes": self.final_communication_bytes,
            "final_sample_gradients": self.final_sample_gradients,
            "final_local_steps_per_worker": self.final_local_steps_per_worker,
            "final_local_drift_mean": self.final_local_drift_mean,
            "setup_seconds": self.setup_seconds,
            "evaluation_seconds": self.evaluation_seconds,
            "n_evaluations": self.n_evaluations,
            "reference_objective": self.reference_objective,
        }


def _batch_gradient(
    X: np.ndarray,
    y: np.ndarray,
    theta: np.ndarray,
    lam: float,
) -> np.ndarray:
    """Gradient of the logistic loss on one mini-batch."""
    z = X @ theta[1:] + theta[0]
    residual = expit(z) - y
    grad = np.empty_like(theta, dtype=np.float64)
    grad[0] = np.mean(residual)
    grad[1:] = (X.T @ residual) / X.shape[0] + lam * theta[1:]
    return grad


def _local_steps(
    X: np.ndarray,
    y: np.ndarray,
    theta: np.ndarray,
    *,
    local_steps: int,
    local_batch: int,
    round_index: int,
    lr0: float,
    lr_t0: float,
    lam: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply ``local_steps`` local SGD updates to a copy of ``theta``."""
    updated = theta.copy()
    n_local = X.shape[0]
    if local_batch > n_local:
        raise ValueError(f"local_batch={local_batch} exceeds shard size {n_local}")

    for h in range(local_steps):
        step_index = round_index * local_steps + h
        learning_rate = lr0 / np.sqrt(1.0 + step_index / lr_t0)
        batch_indices = rng.integers(0, n_local, size=local_batch)
        batch_X = X[batch_indices]
        batch_y = y[batch_indices]
        updated -= learning_rate * _batch_gradient(batch_X, batch_y, updated, lam)
    return updated


def _mean_local_model(local_models: Iterable[np.ndarray]) -> np.ndarray:
    models = list(local_models)
    if not models:
        raise RuntimeError("no local models to average")
    return np.mean(models, axis=0)


def _local_drift(local_models: Iterable[np.ndarray], mean_model: np.ndarray) -> float:
    models = list(local_models)
    return float(np.mean([np.mean((model - mean_model) ** 2) for model in models]))


def _communication_rounds(rounds: int, workers: int) -> int:
    return rounds if workers > 1 else 0


def _communication_bytes(rounds: int, workers: int, model_dimension: int) -> int:
    if workers <= 1:
        return 0
    # Master-worker exchange: send the shared model to every worker and return
    # every local model.  This is the payload counted in the report; transport
    # protocol overhead is not included.
    return int(rounds * workers * 2 * model_dimension * _FLOAT_BYTES)


def _checkpoint(
    theta: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    *,
    lam: float,
    reference_objective: float,
    target_gap: float,
    rounds: int,
    local_steps: int,
    total_batch: int,
    workers: int,
    model_dimension: int,
    opt_seconds: float,
    wall_seconds: float,
    local_drift: float,
) -> dict[str, object]:
    value = objective(theta, X, y, lam)
    gap = value - reference_objective
    return {
        "round": rounds,
        "local_steps_per_worker": rounds * local_steps,
        "sample_gradients": rounds * local_steps * total_batch,
        "communication_rounds": _communication_rounds(rounds, workers),
        "communication_bytes": _communication_bytes(rounds, workers, model_dimension),
        "opt_seconds": opt_seconds,
        "wall_seconds": wall_seconds,
        "objective": value,
        "gap": gap,
        "local_drift": local_drift,
        "reached": bool(gap <= target_gap),
    }


def _new_result(
    config: TrainConfig,
    *,
    n_samples: int,
    n_features: int,
    reference_objective: float,
    max_rounds: int,
) -> TrainingResult:
    return TrainingResult(
        config=config,
        n_samples=n_samples,
        n_features=n_features,
        reference_objective=reference_objective,
        max_rounds=max_rounds,
        local_batch=config.local_batch,
        total_batch=config.total_batch,
        final_communication_rounds=0,
    )


def _maybe_record_target(
    result: TrainingResult,
    checkpoint: dict[str, object],
    *,
    local_steps: int,
    total_batch: int,
    workers: int,
    model_dimension: int,
) -> None:
    if result.reached or not bool(checkpoint["reached"]):
        return
    round_index = int(checkpoint["round"])
    result.reached = True
    result.rounds_to_target = round_index
    result.local_steps_to_target = round_index * local_steps
    result.sample_gradients_to_target = round_index * local_steps * total_batch
    result.communication_rounds_to_target = _communication_rounds(round_index, workers)
    result.communication_bytes_to_target = _communication_bytes(
        round_index, workers, model_dimension
    )
    result.time_to_target = float(checkpoint["opt_seconds"])
    result.wall_time_to_target = float(checkpoint["wall_seconds"])
    result.objective_at_target = float(checkpoint["objective"])
    result.gap_at_target = float(checkpoint["gap"])
    result.local_drift_at_target = float(checkpoint["local_drift"])


def _train_serial(
    X: np.ndarray,
    y: np.ndarray,
    partitions: list[np.ndarray],
    config: TrainConfig,
    reference_objective: float,
    max_rounds: int,
) -> TrainingResult:
    result = _new_result(
        config,
        n_samples=X.shape[0],
        n_features=X.shape[1],
        reference_objective=reference_objective,
        max_rounds=max_rounds,
    )
    shard_X = [X[indices] for indices in partitions]
    shard_y = [y[indices] for indices in partitions]
    rngs = [np.random.default_rng(config.train_seed + 1009 * rank) for rank in range(config.workers)]
    theta = np.zeros(X.shape[1] + 1, dtype=np.float64)

    initial = _checkpoint(
        theta,
        X,
        y,
        lam=config.lam,
        reference_objective=reference_objective,
        target_gap=config.target_gap,
        rounds=0,
        local_steps=config.local_steps,
        total_batch=config.total_batch,
        workers=config.workers,
        model_dimension=theta.size,
        opt_seconds=0.0,
        wall_seconds=0.0,
        local_drift=0.0,
    )
    result.trace.append(initial)
    result.n_evaluations = 1
    _maybe_record_target(
        result,
        initial,
        local_steps=config.local_steps,
        total_batch=config.total_batch,
        workers=config.workers,
        model_dimension=theta.size,
    )
    if result.reached:
        result.final_round = 0
        result.final_objective = float(initial["objective"])
        result.final_gap = float(initial["gap"])
        result.final_opt_seconds = 0.0
        result.final_wall_seconds = 0.0
        result.final_communication_rounds = 0
        result.final_communication_bytes = 0
        result.final_sample_gradients = 0
        result.final_local_steps_per_worker = 0
        result.final_local_drift_mean = 0.0
        return result

    opt_seconds = 0.0
    wall_start = time.perf_counter()
    eval_seconds = 0.0
    drift_sum = 0.0
    drift_weight = 0
    final_checkpoint = initial

    try:
        for round_index in range(max_rounds):
            round_start = time.perf_counter()
            local_models = [
                _local_steps(
                    shard_X[rank],
                    shard_y[rank],
                    theta,
                    local_steps=config.local_steps,
                    local_batch=result.local_batch,
                    round_index=round_index,
                    lr0=config.lr0,
                    lr_t0=config.lr_t0,
                    lam=config.lam,
                    rng=rngs[rank],
                )
                for rank in range(config.workers)
            ]
            theta = _mean_local_model(local_models)
            drift = _local_drift(local_models, theta)
            opt_seconds += time.perf_counter() - round_start
            drift_sum += drift
            drift_weight += 1

            rounds = round_index + 1
            should_evaluate = rounds % config.eval_every == 0 or rounds == max_rounds
            if not should_evaluate:
                continue

            eval_start = time.perf_counter()
            checkpoint = _checkpoint(
                theta,
                X,
                y,
                lam=config.lam,
                reference_objective=reference_objective,
                target_gap=config.target_gap,
                rounds=rounds,
                local_steps=config.local_steps,
                total_batch=config.total_batch,
                workers=config.workers,
                model_dimension=theta.size,
                opt_seconds=opt_seconds,
                wall_seconds=time.perf_counter() - wall_start,
                local_drift=drift,
            )
            eval_seconds += time.perf_counter() - eval_start
            result.n_evaluations += 1
            result.trace.append(checkpoint)
            result.final_objective = float(checkpoint["objective"])
            result.final_gap = float(checkpoint["gap"])
            result.final_round = rounds
            result.final_opt_seconds = opt_seconds
            result.final_wall_seconds = time.perf_counter() - wall_start
            result.final_communication_rounds = int(checkpoint["communication_rounds"])
            result.final_communication_bytes = int(checkpoint["communication_bytes"])
            result.final_sample_gradients = int(checkpoint["sample_gradients"])
            result.final_local_steps_per_worker = int(checkpoint["local_steps_per_worker"])
            _maybe_record_target(
                result,
                checkpoint,
                local_steps=config.local_steps,
                total_batch=config.total_batch,
                workers=config.workers,
                model_dimension=theta.size,
            )
            final_checkpoint = checkpoint
            if result.reached:
                break
    finally:
        result.final_round = int(final_checkpoint["round"])
        result.final_objective = float(final_checkpoint["objective"])
        result.final_gap = float(final_checkpoint["gap"])
        result.final_opt_seconds = opt_seconds
        result.final_wall_seconds = time.perf_counter() - wall_start
        result.final_communication_rounds = int(final_checkpoint["communication_rounds"])
        result.final_communication_bytes = int(final_checkpoint["communication_bytes"])
        result.final_sample_gradients = int(final_checkpoint["sample_gradients"])
        result.final_local_steps_per_worker = int(final_checkpoint["local_steps_per_worker"])
        result.final_local_drift_mean = (
            drift_sum / drift_weight if drift_weight else 0.0
        )
        result.evaluation_seconds = eval_seconds

    return result


def _worker_main(
    connection,
    X_shard: np.ndarray,
    y_shard: np.ndarray,
    rank: int,
    local_steps: int,
    local_batch: int,
    lr0: float,
    lr_t0: float,
    lam: float,
    train_seed: int,
) -> None:
    """Persistent worker: receive a shared model, do local steps, reply."""
    rng = np.random.default_rng(train_seed + 1009 * rank)
    try:
        connection.send(("ready", rank))
        while True:
            message = connection.recv()
            if message is None:
                break
            round_index, theta = message
            updated = _local_steps(
                X_shard,
                y_shard,
                theta,
                local_steps=local_steps,
                local_batch=local_batch,
                round_index=round_index,
                lr0=lr0,
                lr_t0=lr_t0,
                lam=lam,
                rng=rng,
            )
            connection.send(updated)
    finally:
        connection.close()


def _train_process(
    X: np.ndarray,
    y: np.ndarray,
    partitions: list[np.ndarray],
    config: TrainConfig,
    reference_objective: float,
    max_rounds: int,
) -> TrainingResult:
    result = _new_result(
        config,
        n_samples=X.shape[0],
        n_features=X.shape[1],
        reference_objective=reference_objective,
        max_rounds=max_rounds,
    )
    theta = np.zeros(X.shape[1] + 1, dtype=np.float64)

    shard_X = [np.ascontiguousarray(X[indices]) for indices in partitions]
    shard_y = [np.ascontiguousarray(y[indices]) for indices in partitions]
    context = mp.get_context("spawn")
    connections = []
    processes = []
    opt_seconds = 0.0
    wall_start = 0.0
    eval_seconds = 0.0
    drift_sum = 0.0
    drift_weight = 0
    final_checkpoint: dict[str, object] | None = None

    setup_start = time.perf_counter()
    try:
        for rank in range(config.workers):
            parent_connection, child_connection = context.Pipe()
            process = context.Process(
                target=_worker_main,
                args=(
                    child_connection,
                    shard_X[rank],
                    shard_y[rank],
                    rank,
                    config.local_steps,
                    result.local_batch,
                    config.lr0,
                    config.lr_t0,
                    config.lam,
                    config.train_seed,
                ),
                daemon=True,
            )
            process.start()
            child_connection.close()
            processes.append(process)
            connections.append(parent_connection)
            ready = parent_connection.recv()
            if ready != ("ready", rank):
                raise RuntimeError(f"worker {rank} sent unexpected startup message {ready!r}")
        result.setup_seconds = time.perf_counter() - setup_start

        initial = _checkpoint(
            theta,
            X,
            y,
            lam=config.lam,
            reference_objective=reference_objective,
            target_gap=config.target_gap,
            rounds=0,
            local_steps=config.local_steps,
            total_batch=config.total_batch,
            workers=config.workers,
            model_dimension=theta.size,
            opt_seconds=0.0,
            wall_seconds=0.0,
            local_drift=0.0,
        )
        result.trace.append(initial)
        result.n_evaluations = 1
        _maybe_record_target(
            result,
            initial,
            local_steps=config.local_steps,
            total_batch=config.total_batch,
            workers=config.workers,
            model_dimension=theta.size,
        )

        wall_start = time.perf_counter()
        final_checkpoint = initial

        if not result.reached:
            for round_index in range(max_rounds):
                round_start = time.perf_counter()
                for connection in connections:
                    connection.send((round_index, theta))
                local_models = [connection.recv() for connection in connections]
                theta = _mean_local_model(local_models)
                drift = _local_drift(local_models, theta)
                opt_seconds += time.perf_counter() - round_start
                drift_sum += drift
                drift_weight += 1

                rounds = round_index + 1
                should_evaluate = rounds % config.eval_every == 0 or rounds == max_rounds
                if not should_evaluate:
                    continue

                eval_start = time.perf_counter()
                checkpoint = _checkpoint(
                    theta,
                    X,
                    y,
                    lam=config.lam,
                    reference_objective=reference_objective,
                    target_gap=config.target_gap,
                    rounds=rounds,
                    local_steps=config.local_steps,
                    total_batch=config.total_batch,
                    workers=config.workers,
                    model_dimension=theta.size,
                    opt_seconds=opt_seconds,
                    wall_seconds=time.perf_counter() - wall_start,
                    local_drift=drift,
                )
                eval_seconds += time.perf_counter() - eval_start
                result.n_evaluations += 1
                result.trace.append(checkpoint)
                result.final_round = rounds
                result.final_objective = float(checkpoint["objective"])
                result.final_gap = float(checkpoint["gap"])
                result.final_opt_seconds = opt_seconds
                result.final_wall_seconds = time.perf_counter() - wall_start
                result.final_communication_rounds = int(checkpoint["communication_rounds"])
                result.final_communication_bytes = int(checkpoint["communication_bytes"])
                result.final_sample_gradients = int(checkpoint["sample_gradients"])
                result.final_local_steps_per_worker = int(checkpoint["local_steps_per_worker"])
                _maybe_record_target(
                    result,
                    checkpoint,
                    local_steps=config.local_steps,
                    total_batch=config.total_batch,
                    workers=config.workers,
                    model_dimension=theta.size,
                )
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
            result.final_round = int(final_checkpoint["round"])
            result.final_objective = float(final_checkpoint["objective"])
            result.final_gap = float(final_checkpoint["gap"])
            result.final_opt_seconds = opt_seconds
            result.final_wall_seconds = time.perf_counter() - wall_start
            result.final_communication_rounds = int(final_checkpoint["communication_rounds"])
            result.final_communication_bytes = int(final_checkpoint["communication_bytes"])
            result.final_sample_gradients = int(final_checkpoint["sample_gradients"])
            result.final_local_steps_per_worker = int(final_checkpoint["local_steps_per_worker"])
            result.final_local_drift_mean = drift_sum / drift_weight if drift_weight else 0.0
            result.evaluation_seconds = eval_seconds

    return result


def train_local_sgd(
    X: np.ndarray,
    y: np.ndarray,
    config: TrainConfig,
    reference_objective: float,
) -> TrainingResult:
    """Run one configuration and return the full quality trace.

    ``execution='process'`` uses persistent worker processes when
    ``workers > 1``.  ``execution='serial'`` simulates workers sequentially;
    its timings must not be presented as parallel speedups.
    """
    if X.ndim != 2 or y.ndim != 1:
        raise ValueError("X must be 2-D and y must be 1-D")
    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y have different numbers of rows")
    if config.workers < 1:
        raise ValueError("workers must be positive")
    if config.local_steps < 1:
        raise ValueError("local_steps must be positive")
    if config.batch_size < 1:
        raise ValueError("batch_size must be positive")
    if config.local_batch > X.shape[0] // config.workers:
        raise ValueError(
            f"local_batch={config.local_batch} exceeds shard size "
            f"{X.shape[0] // config.workers}"
        )

    n = X.shape[0]
    per_round = config.local_steps * config.total_batch
    max_rounds = int(np.floor(config.max_epochs * n / per_round))
    if max_rounds < 1:
        raise ValueError("max_epochs is too small to perform one local step round")

    if config.execution not in {"serial", "process"}:
        raise ValueError(f"unknown execution mode: {config.execution!r}")

    partitions = make_partitions(y, config.workers, config.partition, config.partition_seed)
    if config.execution == "serial" or config.workers == 1:
        return _train_serial(
            X,
            y,
            partitions,
            config,
            reference_objective,
            max_rounds,
        )
    return _train_process(
        X,
        y,
        partitions,
        config,
        reference_objective,
        max_rounds,
    )
