"""Load the UCI Communities and Crime regression benchmark for 2a."""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

COMMUNITIES_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "communities/communities.data"
)
COMMUNITIES_SHA256 = "09E0B5C07EAE24C1EFAB19B2EDEE05E160E7F5743B6F31E31EEC3D73624DA2EA"
COMMUNITIES_N_ROWS = 1994
COMMUNITIES_N_COLUMNS = 128


@dataclass(frozen=True)
class Dataset:
    name: str
    A: np.ndarray
    b: np.ndarray
    source: str
    sha256: str
    n_raw_rows: int
    n_raw_columns: int

    @property
    def n_samples(self) -> int:
        return int(self.A.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.A.shape[1])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _download(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "admm-distributed-course/0.1"})
    with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310 - fixed course URL
        payload = response.read()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    temporary.write_bytes(payload)
    temporary.replace(destination)


def normalize_lasso_design(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Center and normalize columns; return Lasso design and centered target.

    Each feature column is centered and divided by its L2 norm.  The target is
    centered and normalized in the same way.  Thus ``A^T A`` has unit diagonal
    and the objective in the report is well scaled without adding an intercept.
    """
    design = np.asarray(X, dtype=np.float64)
    target = np.asarray(y, dtype=np.float64).reshape(-1)
    if design.ndim != 2 or target.shape[0] != design.shape[0]:
        raise ValueError("X and y have incompatible shapes")
    design = design - design.mean(axis=0, keepdims=True)
    feature_norms = np.linalg.norm(design, axis=0)
    if np.any(feature_norms <= 1e-15):
        raise ValueError("one or more feature columns are constant")
    design = design / feature_norms

    target = target - target.mean()
    target_norm = np.linalg.norm(target)
    if target_norm <= 1e-15:
        raise ValueError("the regression target is constant")
    target = target / target_norm
    return np.ascontiguousarray(design), np.ascontiguousarray(target)


def _parse_communities(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = [line.rstrip("\n").split(",") for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != COMMUNITIES_N_ROWS or any(len(row) != COMMUNITIES_N_COLUMNS for row in rows):
        raise ValueError(
            f"{path}: expected {COMMUNITIES_N_ROWS} rows with {COMMUNITIES_N_COLUMNS} columns"
        )

    # Columns 0-4 are identifiers (state, county, community, name, fold);
    # columns 5-126 are the 122 numeric predictors; column 127 is the label.
    values = np.full((COMMUNITIES_N_ROWS, 128), np.nan, dtype=np.float64)
    for row_index, row in enumerate(rows):
        for column_index in range(5, 128):
            text = row[column_index]
            if text != "?":
                values[row_index, column_index] = float(text)

    X = values[:, 5:-1]
    y = values[:, -1]
    if np.isnan(y).any():
        raise ValueError("the target column contains missing values")

    medians = np.nanmedian(X, axis=0)
    missing_rows, missing_columns = np.where(np.isnan(X))
    if missing_rows.size:
        X[missing_rows, missing_columns] = medians[missing_columns]
    if np.isnan(X).any():
        raise ValueError("some predictors are missing and have no numeric median")
    return X, y


def load_communities(
    root: Path | str,
    *,
    download: bool = True,
    normalize: bool = True,
) -> Dataset:
    """Download/parse the benchmark and optionally return the Lasso design."""
    root_path = Path(root)
    path = root_path / "communities.data"
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"{path} is missing and download=False")
        _download(COMMUNITIES_URL, path)

    digest = _sha256(path)
    if digest != COMMUNITIES_SHA256:
        if not download:
            raise ValueError(f"{path}: SHA-256 mismatch ({digest} != {COMMUNITIES_SHA256})")
        path.unlink()
        _download(COMMUNITIES_URL, path)
        digest = _sha256(path)
        if digest != COMMUNITIES_SHA256:
            raise ValueError(
                f"{path}: SHA-256 mismatch after download ({digest} != {COMMUNITIES_SHA256})"
            )

    X, y = _parse_communities(path)
    if normalize:
        A, b = normalize_lasso_design(X, y)
    else:
        A = np.ascontiguousarray(X, dtype=np.float64)
        b = np.ascontiguousarray(y, dtype=np.float64)
    return Dataset(
        name="communities_and_crime",
        A=A,
        b=b,
        source=COMMUNITIES_URL,
        sha256=digest,
        n_raw_rows=int(X.shape[0]),
        n_raw_columns=COMMUNITIES_N_COLUMNS,
    )


def row_partition(n_rows: int, workers: int, seed: int) -> list[np.ndarray]:
    """Randomly shuffle rows and split them into ``workers`` approximately equal parts."""
    if workers < 1 or workers > n_rows:
        raise ValueError("invalid number of workers")
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(n_rows)
    return [part.astype(np.int64, copy=False) for part in np.array_split(permutation, workers)]


def feature_partition(n_features: int, workers: int, seed: int) -> list[np.ndarray]:
    """Randomly shuffle features and split them into ``workers`` nearly equal blocks."""
    if workers < 1 or workers > n_features:
        raise ValueError("invalid number of feature blocks")
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(n_features)
    return [part.astype(np.int64, copy=False) for part in np.array_split(permutation, workers)]
