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

import multiprocessing as mp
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
    isolate: bool = False,
) -> MiceforestRun:
    """Time ``m`` miceforest imputations of ``iterations`` sweeps on ``X``.

    ``device`` is LightGBM's ``device_type`` (``'cpu'`` or ``'gpu'``). Returns the
    wall-clock; on a failure (e.g. out of memory at scale) returns it in
    ``failed`` rather than raising, so the scale sweep records the choke point.

    ``isolate=True`` runs the fit in a fresh spawned process (the timer still
    brackets only the fit, inside that process). LightGBM's OpenCL ``gpu`` device
    can abort the whole interpreter from native code instead of raising
    (observed on Forge at n=1M, after earlier failed OpenCL attempts in the same
    process); isolation turns that abort into a recorded failure.
    """
    if isolate:
        return _run_isolated(X, kinds, m=m, iterations=iterations,
                             device=device, seed=seed)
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


def _child(q, X, kinds, m, iterations, device, seed):
    q.put(run_miceforest(X, kinds, m=m, iterations=iterations,
                         device=device, seed=seed))


def _run_isolated(X, kinds, *, m, iterations, device, seed) -> MiceforestRun:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_child,
                    args=(q, X, tuple(kinds), m, iterations, device, seed))
    p.start()
    result = None
    while result is None and (p.is_alive() or not q.empty()):
        try:
            result = q.get(timeout=5)
        except Exception:  # queue.Empty: keep waiting while the child lives
            pass
    p.join()
    if result is not None:
        return result
    return MiceforestRun(elapsed_s=float("nan"), device=device,
                         failed=f"process aborted (exit code {p.exitcode})")
