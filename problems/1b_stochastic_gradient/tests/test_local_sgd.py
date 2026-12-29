import numpy as np
import pytest

from sgd_distributed.data import make_partitions
from sgd_distributed.local_sgd import TrainConfig, train_local_sgd
from sgd_distributed.logistic import fit_reference, gradient, objective


def _toy_data(n=128, p=6, seed=4):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = (rng.random(n) < 0.35).astype(np.float64)
    lam = 0.01
    reference = fit_reference(X, y, lam)
    return X, y, lam, reference.objective


def _config(**overrides):
    values = dict(
        name="test",
        workers=2,
        local_steps=2,
        batch_size=32,
        batch_mode="global",
        max_epochs=1,
        lr0=0.1,
        lr_t0=100.0,
        lam=0.01,
        target_gap=0.0,
        eval_every=1,
        partition="random",
        partition_seed=1,
        train_seed=2,
        execution="serial",
    )
    values.update(overrides)
    return TrainConfig(**values)


def test_serial_run_reports_counts_and_trace():
    X, y, lam, f_star = _toy_data()
    config = _config(lam=lam)
    result = train_local_sgd(X, y, config, f_star)
    assert result.max_rounds == 2
    assert result.final_round == 2
    assert len(result.trace) == 3
    assert result.final_sample_gradients == 2 * 2 * 32
    assert result.final_communication_rounds == 2
    assert result.final_communication_bytes == 2 * 2 * 2 * (X.shape[1] + 1) * 8
    assert result.trace[-1]["sample_gradients"] == result.final_sample_gradients
    assert not result.reached
    assert result.time_to_target is None


def test_single_worker_has_no_communication_but_still_has_rounds():
    X, y, lam, f_star = _toy_data()
    config = _config(workers=1, lam=lam)
    result = train_local_sgd(X, y, config, f_star)
    assert result.final_communication_rounds == 0
    assert result.final_communication_bytes == 0
    assert result.final_round == result.max_rounds
    assert result.trace[-1]["communication_rounds"] == 0


def test_initial_target_is_reported_at_round_zero():
    X, y, lam, f_star = _toy_data()
    config = _config(lam=lam, target_gap=1e6)
    result = train_local_sgd(X, y, config, f_star)
    assert result.reached
    assert result.rounds_to_target == 0
    assert result.time_to_target == 0.0
    assert result.final_round == 0


def test_same_seed_is_deterministic():
    X, y, lam, f_star = _toy_data()
    config = _config(workers=4, lam=lam)
    first = train_local_sgd(X, y, config, f_star)
    second = train_local_sgd(X, y, config, f_star)
    first_objs = [row["objective"] for row in first.trace]
    second_objs = [row["objective"] for row in second.trace]
    assert np.allclose(first_objs, second_objs, rtol=0.0, atol=0.0)


def test_h1_equals_averaging_one_step_local_models():
    X, y, lam, f_star = _toy_data(n=8, p=4)
    config = _config(
        workers=2,
        local_steps=1,
        batch_size=8,
        max_epochs=1,
        lam=lam,
    )
    result = train_local_sgd(X, y, config, f_star)
    # n=16, global batch 8, H=1 => exactly one synchronous round.
    assert result.final_round == 1

    partitions = make_partitions(y, 2, config.partition, config.partition_seed)
    local_batch = 8 // 2
    eta = config.lr0 / np.sqrt(1.0 + 0.0 / config.lr_t0)
    local_models = []
    for rank, indices in enumerate(partitions):
        rng = np.random.default_rng(config.train_seed + 1009 * rank)
        batch = rng.integers(0, len(indices), local_batch)
        batch_X = X[indices[batch]]
        batch_y = y[indices[batch]]
        local_models.append(-eta * gradient(np.zeros(X.shape[1] + 1), batch_X, batch_y, lam))
    manual_objective = objective(np.mean(local_models, axis=0), X, y, lam)
    assert np.isclose(result.final_objective, manual_objective, rtol=1e-12, atol=1e-12)


def test_process_mode_matches_serial_objectives():
    X, y, lam, f_star = _toy_data()
    serial = train_local_sgd(X, y, _config(lam=lam, execution="serial"), f_star)
    process = train_local_sgd(X, y, _config(lam=lam, execution="process"), f_star)
    assert process.final_round == serial.final_round
    assert process.reached == serial.reached
    left = np.asarray([row["objective"] for row in serial.trace])
    right = np.asarray([row["objective"] for row in process.trace])
    assert np.allclose(left, right, rtol=1e-12, atol=1e-12)
    assert process.setup_seconds >= 0.0


def test_invalid_configuration_is_rejected():
    X, y, lam, f_star = _toy_data()
    with pytest.raises(ValueError):
        train_local_sgd(X, y, _config(lam=lam, batch_mode="unknown"), f_star)
    with pytest.raises(ValueError):
        train_local_sgd(X, y, _config(lam=lam, execution="unknown"), f_star)
