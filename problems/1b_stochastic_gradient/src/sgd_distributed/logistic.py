"""Regularized logistic regression primitives used by the 1b experiments.

The model is parameterized by ``theta = [intercept, w]``.  The intercept is not
regularized; the L2 penalty applies only to ``w``.  Labels are in ``{0, 1}``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


@dataclass(frozen=True)
class ReferenceSolution:
    """High-precision solution of the empirical objective."""

    theta: np.ndarray
    objective: float
    gradient_norm: float
    nit: int
    success: bool
    message: str


def objective(theta: np.ndarray, X: np.ndarray, y: np.ndarray, lam: float) -> float:
    """Full regularized logistic objective ``F(theta)``."""
    intercept = theta[0]
    w = theta[1:]
    z = X @ w + intercept
    data_loss = np.mean(np.logaddexp(0.0, z) - y * z)
    return float(data_loss + 0.5 * lam * np.dot(w, w))


def objective_and_gradient(
    theta: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    lam: float,
) -> tuple[float, np.ndarray]:
    """Return ``F(theta)`` and its gradient with respect to ``[b, w]``."""
    intercept = theta[0]
    w = theta[1:]
    z = X @ w + intercept
    data_loss = np.mean(np.logaddexp(0.0, z) - y * z)
    loss = float(data_loss + 0.5 * lam * np.dot(w, w))

    residual = expit(z) - y
    grad = np.empty_like(theta, dtype=np.float64)
    grad[0] = np.mean(residual)
    grad[1:] = (X.T @ residual) / X.shape[0] + lam * w
    return loss, grad


def gradient(
    theta: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    lam: float,
) -> np.ndarray:
    """Gradient of ``F(theta)``."""
    return objective_and_gradient(theta, X, y, lam)[1]


def fit_reference(
    X: np.ndarray,
    y: np.ndarray,
    lam: float,
    *,
    maxiter: int = 3000,
    gtol: float = 1e-10,
    ftol: float = 1e-15,
) -> ReferenceSolution:
    """Solve the convex objective with L-BFGS-B to a tight tolerance."""
    n, p = X.shape
    theta0 = np.zeros(p + 1, dtype=np.float64)
    result = minimize(
        objective_and_gradient,
        theta0,
        args=(X, y, lam),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": maxiter, "gtol": gtol, "ftol": ftol},
    )
    theta = np.asarray(result.x, dtype=np.float64)
    return ReferenceSolution(
        theta=theta,
        objective=float(result.fun),
        gradient_norm=float(np.linalg.norm(result.jac)),
        nit=int(getattr(result, "nit", 0)),
        success=bool(result.success),
        message=str(result.message),
    )
