"""Default CPU fit of the NHANES panel on its raw (unstandardized) columns.

One job: record whether ``mlest(X, backend='cpu')`` with library defaults
converges on the ``nhanes_cardio`` extract when the columns are passed in their
original units. Every other mvnmle driver standardizes the columns before
fitting (``curate.standardize_columns``), so none of them exercises the
badly-scaled-input path that pystatistics 8.0.0 changed (internal column
standardization, direct-method ``max_iter`` default 100 -> 500). This driver is
the evidence for that change.

Two fits per run, so the two 8.0.0 changes can be told apart:
  * ``default``      -- ``max_iter=None`` (the installed version's default);
  * ``max_iter=500`` -- the 8.0.0 default, pinned, so a 7.0.0 run shows whether
                        the extra iterations alone would have been enough.

Run once per pinned version (both from PyPI), e.g.
    python raw_scale_default_fit.py               # writes raw_scale_nhanes_v<ver>.json

Writes to ``artifacts/mvnmle/v<installed version>/runs/`` (or
``VALIDATION_ARTIFACT_ROOT``), guarded against overwriting committed evidence.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
sys.path[:0] = [str(_HERE.parent / "_shared")]
from problem_source import resolve_problem  # noqa: E402
from artifact_root import artifact_root  # noqa: E402
from artifact_guard import guard_artifact_path  # noqa: E402

import pystatistics  # noqa: E402
from pystatistics.mvnmle import mlest  # noqa: E402
from pystatsval.device import env_manifest, require_pypi  # noqa: E402

DATASET, P = "nhanes_cardio", 11


def _fit(X: np.ndarray, max_iter: int | None) -> dict:
    """Fit once on the CPU and return what the claim needs."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t = time.perf_counter()
        res = mlest(X, backend="cpu", max_iter=max_iter)
        wall = time.perf_counter() - t
    info = dict(res.info) if res.info else {}
    return {
        "max_iter_arg": max_iter,
        "converged": bool(res.converged),
        "n_iter": int(res.n_iter),
        "loglik": float(res.loglik),
        "wall_s": wall,
        "backend_name": res.backend_name,
        "standardized": info.get("standardized"),
        "n_function_evals": info.get("n_function_evals"),
        "result_warnings": [str(w) for w in (getattr(res, "warnings", None) or [])],
        "emitted_warnings": [f"{w.category.__name__}: {w.message}" for w in caught],
        "mu": np.asarray(res.muhat, float).tolist(),
        "sigma_diag": np.diag(np.asarray(res.sigmahat, float)).tolist(),
    }


def main() -> int:
    env = env_manifest(device="cpu")
    require_pypi(env)
    prob = resolve_problem(DATASET, P)
    X = np.asarray(prob.X, dtype=np.float64)          # raw units, NOT standardized
    sd = np.nanstd(X, axis=0)
    records = [_fit(X, None), _fit(X, 500)]
    for r in records:
        print(f"max_iter={r['max_iter_arg']}: converged={r['converged']} "
              f"n_iter={r['n_iter']} loglik={r['loglik']:.6f} "
              f"warnings={r['emitted_warnings']}", flush=True)
    payload = {
        "study": "raw_scale_default_fit",
        "dataset": DATASET, "p": P, "n": int(X.shape[0]),
        "column_sd_min": float(sd.min()), "column_sd_max": float(sd.max()),
        "pystatistics_version": pystatistics.__version__,
        "env": env,
        "records": records,
    }
    out_dir = artifact_root(_REPO) / "mvnmle" / f"v{pystatistics.__version__}" / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"raw_scale_nhanes_v{pystatistics.__version__.replace('.', '')}.json"
    guard_artifact_path(out)
    out.write_text(json.dumps(payload, indent=2, default=str))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
