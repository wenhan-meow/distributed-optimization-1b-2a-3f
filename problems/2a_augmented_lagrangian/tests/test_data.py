import numpy as np
import pytest

from admm_distributed.data import (
    feature_partition,
    normalize_lasso_design,
    row_partition,
)


def test_normalization_centers_and_scales():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(20, 4)) + 3.0
    y = X[:, 0] + 0.2 * rng.normal(size=20)
    A, b = normalize_lasso_design(X, y)
    assert np.allclose(A.mean(axis=0), 0.0)
    assert np.allclose(np.linalg.norm(A, axis=0), 1.0)
    assert np.isclose(b.mean(), 0.0)
    assert np.isclose(np.linalg.norm(b), 1.0)


def test_partitions_cover_all_indices():
    rows = row_partition(20, 4, seed=7)
    assert [len(part) for part in rows] == [5, 5, 5, 5]
    assert np.array_equal(np.sort(np.concatenate(rows)), np.arange(20))

    features = feature_partition(14, 4, seed=7)
    assert sum(len(part) for part in features) == 14
    assert np.array_equal(np.sort(np.concatenate(features)), np.arange(14))


def test_partitions_are_deterministic():
    first = row_partition(20, 4, seed=7)
    second = row_partition(20, 4, seed=7)
    for left, right in zip(first, second):
        assert np.array_equal(left, right)


def test_normalization_rejects_constant_feature_or_target():
    X = np.ones((10, 3))
    y = np.arange(10, dtype=float)
    with pytest.raises(ValueError):
        normalize_lasso_design(X, y)
    X = np.arange(30, dtype=float).reshape(10, 3)
    with pytest.raises(ValueError):
        normalize_lasso_design(X, np.ones(10))
