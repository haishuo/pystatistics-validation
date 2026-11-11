"""
Run the ML-imputer baseline (\\pkg{miceforest}: chained equations with LightGBM
gradient-boosted-tree conditionals) for the head-to-head scale comparison.

This is the GPU-capable ML imputer the paper positions against in Related Work:
it shares the chained-equations *loop* but replaces the classical conditional
models with gradient-boosted trees, and is not validated against \\R{}'s
\\pkg{mice}. Here we only time it---the claim is that classical MICE on the GPU is
viable at the scale where one would otherwise reach for an imputer like this, and
within a small factor of it---so this module's one job is "run miceforest,
measured," mirroring :func:`study_common.fit_mice`.

LightGBM exposes two devices; for typical tabular sizes its fast path is
multithreaded CPU rather than ``gpu`` (the OpenCL path pays off only on very large,
wide data), so we time whichever device is requested and report it honestly.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MiceforestRun:
    elapsed_s: float
    device: str
    failed: str | None = None        # populated (e.g. OOM) when the run did not complete


def _to_dataframe(X: np.ndarray, kinds):
    """Mixed numpy matrix -> pandas DataFrame with miceforest-ready dtypes:
    float for numeric columns, pandas ``category`` for categorical/ordered/binary
    (NaN preserved as the missing marker)."""
    import pandas as pd

    cols = {}
    for j, kind in enumerate(kinds):
        if kind == "numeric":
            cols[f"x{j}"] = X[:, j].astype(float)
        else:
            cols[f"x{j}"] = pd.Series(np.rint(X[:, j])).astype("category")
    return pd.DataFrame(cols)


def run_miceforest(
    X: np.ndarray,
    kinds,
    *,
    m: int,
    iterations: int,
    device: str,
    seed: int,
) -> MiceforestRun:
    """Time ``m`` miceforest imputations of ``iterations`` sweeps on ``X``.

    ``device`` is LightGBM's ``device_type`` (``'cpu'`` or ``'gpu'``). Returns the
    wall-clock; on a failure (e.g. out of memory at scale) returns it in
    ``failed`` rather than raising, so the scale sweep records the choke point.
    """
    import miceforest as mf

    df = _to_dataframe(X, kinds)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t0 = time.perf_counter()
            kernel = mf.ImputationKernel(df, num_datasets=m, random_state=seed)
            kernel.mice(iterations, device_type=device, verbose=False)
            elapsed = time.perf_counter() - t0
        return MiceforestRun(elapsed_s=elapsed, device=device)
    except Exception as exc:  # OOM / backend failure is a recorded data point
        return MiceforestRun(elapsed_s=float("nan"), device=device,
                             failed=f"{type(exc).__name__}: {str(exc)[:160]}")
