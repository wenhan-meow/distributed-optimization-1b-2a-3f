"""Lasso objectives, a coordinate-descent reference solver, and KKT checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LassoReference:
    x: np.ndarray
    objective: float
    lambda_max: float
    support_size: int
    sweeps: int
    kkt_residual: float


def soft_threshold(value: np.ndarray | float, threshold: float) -> np.ndarray:
    values = np.asarray(value, dtype=np.float64)
    return np.sign(values) * np.maximum(np.abs(values) - threshold, 0.0)


def lasso_objective(A: np.ndarray, b: np.ndarray, x: np.ndarray, lam: float) -> float:
    residual = A @ x - b
    return float(0.5 * np.dot(residual, residual) + lam * np.sum(np.abs(x)))


def lasso_gram(A: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``G = A^T A`` and ``c = A^T b``."""
    return A.T @ A, A.T @ b


def coordinate_descent(
    G: np.ndarray,
    c: np.ndarray,
    lam: float,
    *,
    x0: np.ndarray | None = None,
    tol: float = 1e-10,
    max_sweeps: int = 5000,
) -> tuple[np.ndarray, int]:
    """Solve ``min 1/2 x^T G x - c^T x + lam ||x||_1`` by cyclic updates.

    The update at coordinate ``j`` starts from

    ``h_j = c_j - sum_{k != j} G_jk x_k``

    and sets ``x_j = soft(h_j, lam) / G_jj``.  The tolerance is on the largest
    absolute coordinate change in a sweep.  The Gram matrix is reused, so no
    data matrix is touched inside the loop.
    """
    if G.ndim != 2 or G.shape[0] != G.shape[1] or G.shape[0] != c.shape[0]:
        raise ValueError("G must be square and match c")
    n = c.shape[0]
    x = np.zeros(n, dtype=np.float64) if x0 is None else np.array(x0, dtype=np.float64, copy=True)
    if x.shape != (n,):
        raise ValueError("x0 has the wrong dimension")

    diagonal = np.diag(G)
    if np.any(diagonal <= 1e-15):
        raise ValueError("Gram matrix must have positive diagonal after standardization")

    sweeps = 0
    for sweeps in range(1, max_sweeps + 1):
        max_change = 0.0
        for j in range(n):
            # c_j - (G x)_j + G_jj x_j is c_j minus the contribution of
            # all other coordinates; the current x_j has to be added back.
            h = c[j] - G[j] @ x + diagonal[j] * x[j]
            if h > lam:
                new_value = (h - lam) / diagonal[j]
            elif h < -lam:
                new_value = (h + lam) / diagonal[j]
            else:
                new_value = 0.0
            change = abs(new_value - x[j])
            if change > max_change:
                max_change = change
            x[j] = new_value
        if max_change < tol:
            break
    return x, sweeps


def kkt_residual(G: np.ndarray, c: np.ndarray, lam: float, x: np.ndarray) -> float:
    """Maximum violation of the Lasso KKT conditions."""
    gradient = G @ x - c
    nonzero = np.abs(x) > 1e-12
    stationary = (
        np.max(np.abs(gradient[nonzero] + lam * np.sign(x[nonzero])))
        if np.any(nonzero)
        else 0.0
    )
    inactive = (
        np.max(np.maximum(np.abs(gradient[~nonzero]) - lam, 0.0))
        if np.any(~nonzero)
        else 0.0
    )
    return float(max(stationary, inactive))


def fit_lasso_reference(
    A: np.ndarray,
    b: np.ndarray,
    lam: float,
    *,
    tol: float = 1e-13,
    max_sweeps: int = 10000,
) -> LassoReference:
    """Compute a high-accuracy centralized Lasso solution."""
    G, c = lasso_gram(A, b)
    x, sweeps = coordinate_descent(G, c, lam, tol=tol, max_sweeps=max_sweeps)
    return LassoReference(
        x=x,
        objective=lasso_objective(A, b, x, lam),
        lambda_max=float(np.max(np.abs(c))),
        support_size=int(np.sum(np.abs(x) > 1e-10)),
        sweeps=sweeps,
        kkt_residual=kkt_residual(G, c, lam, x),
    )
