"""Datasets for the mvnmle standard-error validation.

One job: return the four named problems the SE comparison runs on, as
``(names, X)`` with ``NaN`` marking missing cells. Deterministic (Rule 6): the
simulated set uses a fixed numpy seed, so R and Python always see the same
bytes (the driver ships the matrix to R; R draws nothing).

- ``apple``, ``missvals``: the classic Little & Rubin sets bundled with
  pystatistics (identical to R mvnmle's ``apple`` / ``missvals``).
- ``mar_scaled``: n=300, p=4, column scales 1 / 10 / 0.1 / 1000 (spanning 0.1 to
  1000) with offsets, MAR missingness on two columns driven by the fully
  observed first column, plus MCAR on the fourth.
- ``nhanes_cardio``: the 11-variable NHANES cardiometabolic extract from the
  central dataset store, in raw units (column SDs ~1 to ~100).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE.parent / "_shared")]
from problem_source import resolve_problem  # noqa: E402

MAR_SCALED_SEED = 20261207
DATASETS = ("apple", "missvals", "mar_scaled", "nhanes_cardio")


def mar_scaled() -> tuple[list[str], np.ndarray]:
    """Simulated MAR problem with column scales spanning 0.1 to 1000."""
    rng = np.random.default_rng(MAR_SCALED_SEED)
    n = 300
    R = np.array([[1, .5, .3, .2], [.5, 1, .4, .1],
                  [.3, .4, 1, .35], [.2, .1, .35, 1]])
    Z = rng.standard_normal((n, 4)) @ np.linalg.cholesky(R).T
    X = Z * np.array([1, 10, 0.1, 1000]) + np.array([5, -20, 0.3, 1e4])
    u = rng.random((n, 3))
    X[(Z[:, 0] > 0.5) & (u[:, 0] < 0.6), 1] = np.nan    # MAR on column a
    X[(Z[:, 0] < -0.3) & (u[:, 1] < 0.5), 2] = np.nan   # MAR on column a
    X[u[:, 2] < 0.15, 3] = np.nan                       # MCAR
    return ["a", "b", "c", "d"], X


def load(name: str) -> tuple[list[str], np.ndarray]:
    """Return ``(column names, X)`` for one of :data:`DATASETS`."""
    if name in ("apple", "missvals"):
        from pystatistics.mvnmle import datasets
        X = np.asarray(getattr(datasets, name), dtype=np.float64)
        return [f"x{i}" for i in range(X.shape[1])], X
    if name == "mar_scaled":
        return mar_scaled()
    if name == "nhanes_cardio":
        prob = resolve_problem("nhanes_cardio", 11)
        X = np.asarray(prob.X, dtype=np.float64)
        return [f"v{i}" for i in range(X.shape[1])], X
    raise ValueError(f"unknown SE dataset {name!r}; expected one of {DATASETS}")
