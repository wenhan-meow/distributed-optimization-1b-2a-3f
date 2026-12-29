import numpy as np
import pytest

from sgd_distributed.data import (
    label_skewed_partition,
    make_partitions,
    random_partition,
    shard_label_rates,
)


def _labels(n=120, positives=48):
    y = np.zeros(n, dtype=np.float64)
    y[:positives] = 1.0
    return y


def test_random_partition_is_equal_and_covers_all_rows():
    n, workers = 120, 4
    shards = random_partition(n, workers, seed=11)
    assert [len(shard) for shard in shards] == [30, 30, 30, 30]
    merged = np.sort(np.concatenate(shards))
    assert np.array_equal(merged, np.arange(n))


def test_label_skew_partition_keeps_sizes_and_label_total():
    y = _labels()
    shards = label_skewed_partition(y, workers=4, seed=17)
    assert [len(shard) for shard in shards] == [30, 30, 30, 30]
    merged = np.sort(np.concatenate(shards))
    assert np.array_equal(merged, np.arange(len(y)))
    assert int(y.sum()) == int(sum(y[shard].sum() for shard in shards))

    rates = shard_label_rates(y, shards)
    assert rates[0] < rates[-1]
    assert max(rates) - min(rates) > 0.1
    assert all(0.0 <= rate <= 1.0 for rate in rates)


def test_partition_is_deterministic_for_seed():
    y = _labels()
    first = label_skewed_partition(y, workers=4, seed=17)
    second = label_skewed_partition(y, workers=4, seed=17)
    for left, right in zip(first, second):
        assert np.array_equal(left, right)


def test_partition_dispatch_and_validation():
    y = _labels()
    assert len(make_partitions(y, 2, "random", 5)) == 2
    assert len(make_partitions(y, 2, "label_skew", 5)) == 2
    with pytest.raises(ValueError):
        random_partition(len(y) + 1, 3, seed=1)
    with pytest.raises(ValueError):
        make_partitions(y, 2, "unknown", 5)
