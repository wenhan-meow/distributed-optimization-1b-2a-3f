import numpy as np

from admm_distributed.lasso import (
    coordinate_descent,
    fit_lasso_reference,
    kkt_residual,
    lasso_gram,
    lasso_objective,
    soft_threshold,
)


def test_soft_threshold():
    values = np.array([-2.0, -0.3, 0.0, 0.3, 2.0])
    assert np.allclose(soft_threshold(values, 0.5), [-1.5, 0.0, 0.0, 0.0, 1.5])


def test_orthonormal_problem_has_closed_form_solution():
    A = np.eye(5)
    b = np.array([0.2, -1.5, 0.8, 0.0, 2.5])
    lam = 0.4
    reference = fit_lasso_reference(A, b, lam)
    assert np.allclose(reference.x, soft_threshold(b, lam))
    assert reference.kkt_residual < 1e-10
    assert np.isclose(reference.objective, lasso_objective(A, b, reference.x, lam))


def test_coordinate_descent_warms_start_and_improves():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(40, 6))
    b = rng.normal(size=40)
    G, c = lasso_gram(A, b)
    lam = 0.2 * np.max(np.abs(c))
    cold, _ = coordinate_descent(G, c, lam, tol=1e-12)
    warm, sweeps = coordinate_descent(G, c, lam, x0=cold, tol=1e-12)
    assert sweeps == 1
    assert np.allclose(cold, warm)
    assert kkt_residual(G, c, lam, cold) < 1e-9
