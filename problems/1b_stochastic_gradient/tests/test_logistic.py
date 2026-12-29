import numpy as np

from sgd_distributed.logistic import (
    objective,
    objective_and_gradient,
    fit_reference,
)


def _toy_problem():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(80, 4))
    y = (rng.random(80) < 0.4).astype(np.float64)
    theta = rng.normal(size=5)
    return X, y, theta, 0.02


def test_gradient_matches_finite_difference():
    X, y, theta, lam = _toy_problem()
    value, grad = objective_and_gradient(theta, X, y, lam)
    assert np.isfinite(value)

    eps = 1e-6
    finite_difference = np.empty_like(theta)
    for j in range(theta.size):
        direction = np.zeros_like(theta)
        direction[j] = eps
        finite_difference[j] = (
            objective(theta + direction, X, y, lam)
            - objective(theta - direction, X, y, lam)
        ) / (2.0 * eps)

    assert np.allclose(grad, finite_difference, rtol=1e-6, atol=1e-8)


def test_reference_solution_is_stationary():
    X, y, _, lam = _toy_problem()
    solution = fit_reference(X, y, lam)
    assert solution.success
    assert solution.gradient_norm < 1e-7
    assert np.isfinite(solution.objective)
    assert solution.objective <= objective(np.zeros_like(solution.theta), X, y, lam)
