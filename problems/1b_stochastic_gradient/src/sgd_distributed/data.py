"""Dataset loading and deterministic data partition helpers for 1b."""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

# a9a training data from the LIBSVM data page.  The SHA-256 guards the
# reproducibility of every reported reference value and curve.
A9A_URL = "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/a9a"
A9A_SHA256 = "F5D5FFD8D865FF41328E7EE043E4B020816914FF6843FF15B98905DDBEDCE906"
A9A_DEFAULT_N = 32560  # largest multiple of 4 not exceeding 32561


@dataclass(frozen=True)
class Dataset:
    name: str
    X: np.ndarray
    y: np.ndarray
    source: str
    sha256: str

    @property
    def n_samples(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.X.shape[1])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _download(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "sgd-distributed-course/0.1"})
    with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310 - fixed course URL
        payload = response.read()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    temporary.write_bytes(payload)
    temporary.replace(destination)


def parse_libsvm(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """Parse a dense binary LIBSVM file into ``X`` and ``y`` in ``{0, 1}``."""
    labels: list[int] = []
    rows: list[tuple[list[int], list[float]]] = []
    max_index = 0

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            parts = line.split()
            if not parts:
                continue
            label = int(float(parts[0]))
            if label not in (-1, 1):
                raise ValueError(f"{path}:{line_number}: expected -1/1 label, got {label}")
            labels.append(label)
            indices: list[int] = []
            values: list[float] = []
            for item in parts[1:]:
                index_text, value_text = item.split(":", 1)
                index = int(index_text)
                if index < 1:
                    raise ValueError(f"{path}:{line_number}: feature indices must be positive")
                indices.append(index)
                values.append(float(value_text))
                max_index = max(max_index, index)
            rows.append((indices, values))

    if not rows:
        raise ValueError(f"{path}: no data rows")

    X = np.zeros((len(rows), max_index), dtype=np.float64)
    for row_index, (indices, values) in enumerate(rows):
        if indices:
            X[row_index, np.asarray(indices, dtype=np.int64) - 1] = values
    y = (np.asarray(labels, dtype=np.int64) + 1) // 2
    return X, y.astype(np.float64), max_index


def load_a9a(
    root: Path | str,
    *,
    n_samples: int | None = A9A_DEFAULT_N,
    download: bool = True,
) -> Dataset:
    """Load the a9a training split, downloading and checking it when needed.

    The first ``n_samples`` rows are used.  ``A9A_DEFAULT_N`` keeps the number
    of rows divisible by 4, so all shards in the P=1,2,4 experiments have
    exactly the same size.
    """
    root_path = Path(root)
    path = root_path / "a9a"
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"{path} is missing and download=False")
        _download(A9A_URL, path)

    digest = _sha256(path)
    if digest != A9A_SHA256:
        if not download:
            raise ValueError(f"{path}: SHA-256 mismatch ({digest} != {A9A_SHA256})")
        path.unlink()
        _download(A9A_URL, path)
        digest = _sha256(path)
        if digest != A9A_SHA256:
            raise ValueError(f"{path}: SHA-256 mismatch after download ({digest} != {A9A_SHA256})")

    X, y, _ = parse_libsvm(path)
    if n_samples is not None:
        if n_samples < 1 or n_samples > X.shape[0]:
            raise ValueError(f"n_samples={n_samples} is outside [1, {X.shape[0]}]")
        X = X[:n_samples]
        y = y[:n_samples]

    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y have different numbers of rows")
    return Dataset(
        name="a9a",
        X=np.ascontiguousarray(X, dtype=np.float64),
        y=np.ascontiguousarray(y, dtype=np.float64),
        source=A9A_URL,
        sha256=digest,
    )


def random_partition(n: int, workers: int, seed: int) -> list[np.ndarray]:
    """Return equal-size disjoint shards covering all ``n`` rows."""
    if workers < 1:
        raise ValueError("workers must be positive")
    if n % workers != 0:
        raise ValueError(f"n={n} is not divisible by workers={workers}")
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(n)
    return [arr.copy() for arr in np.array_split(permutation, workers)]


def label_skewed_partition(
    y: np.ndarray,
    workers: int,
    seed: int,
    *,
    spread: float = 0.2,
) -> list[np.ndarray]:
    """Create equal-size shards whose positive rates differ.

    The shard sizes are equal and the positive counts sum to the total number
    of positives.  Positive rates are ``q - spread`` to ``q + spread`` (capped
    so every rate stays in ``[0, 1]``), where ``q`` is the overall positive
    rate.  This makes the partition comparable to a random partition while
    creating controlled label heterogeneity.
    """
    n = int(y.shape[0])
    if workers < 1:
        raise ValueError("workers must be positive")
    if n % workers != 0:
        raise ValueError(f"n={n} is not divisible by workers={workers}")
    if workers == 1:
        return [np.arange(n, dtype=np.int64)]

    y_int = np.asarray(y, dtype=np.int64)
    if not np.all((y_int == 0) | (y_int == 1)):
        raise ValueError("labels must be 0 or 1")

    size = n // workers
    q = float(y_int.mean())
    width = min(float(spread), q, 1.0 - q)
    target_rates = q + np.linspace(-width, width, workers)
    target_positive = np.rint(target_rates * size).astype(np.int64)

    total_positive = int(y_int.sum())
    difference = total_positive - int(target_positive.sum())
    while difference != 0:
        if difference > 0:
            candidates = np.flatnonzero(target_positive < size)
            if candidates.size == 0:
                raise RuntimeError("cannot place all positives")
            # Add to the shard that is currently furthest below the target rate.
            deficits = target_rates * size - target_positive
            shard = candidates[np.argmax(deficits[candidates])]
            target_positive[shard] += 1
            difference -= 1
        else:
            candidates = np.flatnonzero(target_positive > 0)
            if candidates.size == 0:
                raise RuntimeError("cannot place all negatives")
            excess = target_positive - target_rates * size
            shard = candidates[np.argmax(excess[candidates])]
            target_positive[shard] -= 1
            difference += 1

    if np.any(target_positive < 0) or np.any(target_positive > size):
        raise RuntimeError("invalid positive counts")
    if int(target_positive.sum()) != total_positive:
        raise RuntimeError("positive allocation does not cover the dataset")

    positives = np.flatnonzero(y_int == 1)
    negatives = np.flatnonzero(y_int == 0)
    rng = np.random.default_rng(seed)
    positives = rng.permutation(positives)
    negatives = rng.permutation(negatives)

    shards: list[np.ndarray] = []
    positive_offset = 0
    negative_offset = 0
    for positive_count in target_positive:
        positive_count = int(positive_count)
        negative_count = int(size - positive_count)
        pos = positives[positive_offset : positive_offset + positive_count]
        positive_offset += positive_count
        neg = negatives[negative_offset : negative_offset + negative_count]
        negative_offset += negative_count
        shard = np.concatenate([pos, neg])
        rng.shuffle(shard)
        shards.append(shard.astype(np.int64, copy=False))

    if positive_offset != positives.size or negative_offset != negatives.size:
        raise RuntimeError("partition does not cover the dataset")
    return shards


def make_partitions(
    y: np.ndarray,
    workers: int,
    kind: str,
    seed: int,
) -> list[np.ndarray]:
    """Dispatch random vs label-skewed partitioning."""
    if kind == "random":
        return random_partition(int(y.shape[0]), workers, seed)
    if kind == "label_skew":
        return label_skewed_partition(y, workers, seed)
    raise ValueError(f"unknown partition kind: {kind!r}")


def shard_label_rates(y: np.ndarray, shards: Iterable[np.ndarray]) -> list[float]:
    """Positive rate of each shard, for diagnostics and tests."""
    return [float(np.mean(y[shard])) for shard in shards]
