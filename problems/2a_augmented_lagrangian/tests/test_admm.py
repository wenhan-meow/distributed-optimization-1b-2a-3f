from dataclasses import replace

import numpy as np
import pytest

from admm_distributed.admm import ADMMConfig, run_admm
from admm_distributed.data import normalize_lasso_design
from admm_distributed.lasso import fit_lasso_reference


def _toy_problem(n=120, p=12, seed=0):
    rng = np.random.default_rng(seed)
    raw_A = rng.normal(size=(n, p))
    true_x = rng.normal(size=p)
    true_x[5:] = 0.0
    raw_b = raw_A @ true_x + 0.1 * rng.normal(size=n)
    A, b = normalize_lasso_design(raw_A, raw_b)
    lam = 0.05 * float(np.max(np.abs(A.T @ b)))
    reference = fit_lasso_reference(A, b, lam)
    return A, b, lam, reference.objective


def _config(algorithm, **overrides):
    values = dict(
        name=algorithm,
        algorithm=algorithm,
        workers=2,
        rho=5.0,
        lam=0.05,
        target_gap=1e-5,
        target_residual=1e-5,
        eval_every=1,
        max_iterations=2000,
        inner_tol=1e-9,
        inner_max_sweeps=300,
        partition_seed=2026,
        execution="serial",
    )
    values.update(overrides)
    return ADMMConfig(**values)


def test_consensus_reaches_target_and_counts_communication():
    A, b, lam, f_star = _toy_problem()
    config = _config("consensus", lam=lam)
    result = run_admm(A, b, config, f_star)
    assert result.reached
    assert result.final_gap <= config.target_gap
    assert result.final_primal_residual <= config.target_residual
    assert result.final_iteration == result.iterations_to_target
    assert result.final_communication_rounds == result.final_iteration
    assert result.final_communication_bytes == (
        result.final_iteration * 2 * 2 * A.shape[1] * 8
    )
    assert result.final_local_solves == result.final_iteration * 2
    assert result.final_inner_sweeps == 0


def test_sharing_reaches_target_and_counts_inner_sweeps():
    A, b, lam, f_star = _toy_problem()
    config = _config("sharing", lam=lam)
    result = run_admm(A, b, config, f_star)
    assert result.reached
    assert result.final_gap <= config.target_gap
    assert result.final_primal_residual <= config.target_residual
    assert result.final_communication_rounds == result.final_iteration
    assert result.final_communication_bytes == (
        result.final_iteration * 2 * (2 * A.shape[0] + 1) * 8
    )
    assert result.final_inner_sweeps > 0
    assert result.final_local_solves == result.final_iteration * 2


def test_single_worker_has_zero_communication():
    A, b, lam, f_star = _toy_problem()
    for algorithm in ("consensus", "sharing"):
        result = run_admm(A, b, _config(algorithm, lam=lam, workers=1), f_star)
        assert result.final_communication_rounds == 0
        assert result.final_communication_bytes == 0
        assert result.reached


@pytest.mark.parametrize("algorithm", ["consensus", "sharing"])
def test_process_mode_matches_serial_objectives(algorithm):
    A, b, lam, f_star = _toy_problem()
    serial = run_admm(A, b, _config(algorithm, lam=lam), f_star)
    process = run_admm(A, b, _config(algorithm, lam=lam, execution="process"), f_star)
    assert process.final_iteration == serial.final_iteration
    assert process.reached == serial.reached
    left = np.asarray([row["objective"] for row in serial.trace])
    right = np.asarray([row["objective"] for row in process.trace])
    assert np.allclose(left, right, rtol=1e-12, atol=1e-12)
    assert process.setup_seconds >= 0.0


def test_unreached_run_keeps_final_metrics():
    A, b, lam, f_star = _toy_problem()
    config = _config("consensus", lam=lam, target_gap=0.0, target_residual=0.0, max_iterations=2)
    result = run_admm(A, b, config, f_star)
    assert not result.reached
    assert result.iterations_to_target is None
    assert result.final_iteration == 2
    assert result.final_gap > 0.0


def test_invalid_configuration_is_rejected():
    A, b, lam, f_star = _toy_problem()
    with pytest.raises(ValueError):
        run_admm(A, b, replace(_config("consensus", lam=lam), algorithm="unknown"), f_star)
    with pytest.raises(ValueError):
        run_admm(A, b, _config("consensus", lam=lam, rho=0.0), f_star)
