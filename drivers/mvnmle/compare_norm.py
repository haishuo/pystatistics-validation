"""CPU head-to-head against R's ``norm`` (EM) on the redistributable problems.

One job: for each (dataset, p) cell, fit the unrestricted incomplete-data MVN
MLE with pystatistics (direct, CPU, FP64) and with R's ``norm::em.norm`` (EM,
the long-standing R implementation of the same estimator in Schafer 1997), and
record time, iterations and agreement.

``norm`` and ``pystatistics.mvnmle`` compute the same quantity, so the two
answer the "EM or direct?" question directly. EM is run as users run it, at
``norm``'s default criterion (1e-4, maximum relative parameter change), and at
a tight one (1e-8) that measures how far the default stops from the optimum
and what it costs EM to get there. ``maxits`` is raised from the default 1000
to 10000 so a slow fit is recorded as slow rather than truncated; a fit that
still reaches ``maxits`` is recorded as not converged.

Agreement is judged by one function for both engines: the observed-data
log-likelihood (with its 2*pi constant) evaluated here, in NumPy, at each
engine's estimates. Covariance agreement is the relative Frobenius distance to
the pystatistics estimate. Columns are standardized exactly as in
``compare_r_reproduce.py``.

Usage:
    DATASETS_ROOT=/path python compare_norm.py [tag] [--grid simw:5+10,nhanes_cardio:11]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
sys.path[:0] = [str(_HERE), str(_HERE.parent / "_shared")]
from problem_source import resolve_problem  # noqa: E402
from curate import standardize_columns  # noqa: E402
from run_pystatistics import run_pystatistics  # noqa: E402
from artifact_root import artifact_root  # noqa: E402
from artifact_guard import guard_artifact_path  # noqa: E402

import pystatistics as _ps  # noqa: E402
from pystatistics.mvnmle import mlest  # noqa: E402

_OUTDIR = artifact_root(_REPO) / "mvnmle" / f"v{_ps.__version__}" / "runs"
_R_SCRIPT = _HERE / "r_norm_em.R"

GRID = ([("simw", p) for p in (5, 10, 15, 20, 25, 50)]
        + [("simg", p) for p in (15, 20, 25)]
        + [("nhanes_cardio", 11)])
CRITERIA = (1e-4, 1e-8)
MAXITS = 10000


def observed_loglik(X: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    """Observed-data MVN log-likelihood, including the 2*pi constant."""
    miss = np.isnan(X)
    _, inv = np.unique(miss, axis=0, return_inverse=True)
    total = 0.0
    for k in np.unique(inv):
        rows = X[inv == k]
        obs = ~miss[inv == k][0]
        if not obs.any():
            continue
        d = rows[:, obs] - mu[obs]
        s = sigma[np.ix_(obs, obs)]
        c = np.linalg.cholesky(s)
        z = np.linalg.solve(c, d.T)
        m = rows.shape[0]
        total += -0.5 * (m * obs.sum() * np.log(2 * np.pi)
                         + m * 2 * np.log(np.diag(c)).sum()
                         + np.sum(z * z))
    return float(total)


def run_norm(X: np.ndarray, *, criterion: float, reps: int, warmup: int,
             timeout_s: float) -> dict[str, Any]:
    """Fit + time ``norm::em.norm``; returns the raw R output or an error dict."""
    if shutil.which("Rscript") is None:
        return {"error": "skipped: Rscript not found on PATH"}
    tmp = Path(tempfile.mkdtemp(prefix="rnorm_"))
    csv_in, json_out = tmp / "data.csv", tmp / "out.json"
    try:
        np.savetxt(csv_in, X, delimiter=",", fmt="%.10g")
        csv_in.write_text(csv_in.read_text().replace("nan", "NA"))
        proc = subprocess.run(
            ["Rscript", str(_R_SCRIPT), str(csv_in), str(json_out), str(warmup),
             str(reps), repr(criterion), str(MAXITS)],
            capture_output=True, text=True, timeout=timeout_s)
        if proc.returncode != 0:
            return {"error": f"R error (rc={proc.returncode}): {proc.stderr.strip()[:300]}"}
        return json.loads(json_out.read_text())
    except subprocess.TimeoutExpired:
        return {"error": f"did not finish within {timeout_s:.0f} s (censored)"}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("tag", nargs="?", default="compare_norm")
    ap.add_argument("--grid", default=None,
                    help="comma-separated dataset:p1+p2 specs (default: the R grid)")
    ap.add_argument("--timeout", type=float, default=3600.0,
                    help="per-fit limit for norm, seconds (default 3600)")
    args = ap.parse_args()

    grid = GRID if not args.grid else [
        (name, int(p)) for spec in args.grid.split(",")
        for name, ps in [spec.split(":")] for p in ps.split("+")]

    records = []
    for survey, p in grid:
        prob = resolve_problem(survey, p, max_abs_corr=0.99)
        X = np.asarray(standardize_columns(prob.X), dtype=np.float64)
        n_pat = int(np.unique(np.isnan(X), axis=0).shape[0])
        common = {"dataset": survey, "p": p, "n": int(X.shape[0]),
                  "n_patterns": n_pat, "missing_frac": float(prob.overall_missing_frac)}

        py = run_pystatistics(X, backend="cpu", survey=survey, n_patterns=n_pat,
                              missing_frac=prob.overall_missing_frac, reps=3, warmup=1)
        ref = mlest(X, backend="cpu")
        ll_py = observed_loglik(X, ref.muhat, ref.sigmahat)
        records.append({**py, "loglik_numpy": ll_py})
        print(f"{survey} p={p}: pystatistics {py.get('wall_median_s'):.3g}s "
              f"n_iter={py.get('n_iter')} ll={ll_py:.6f}", flush=True)

        for crit in CRITERIA:
            out = run_norm(X, criterion=crit, reps=1, warmup=0, timeout_s=args.timeout)
            rec = {"engine": "r:norm", **common, "criterion": crit, "maxits": MAXITS}
            if "error" in out:
                rec["error"] = out["error"]
            else:
                mu = np.asarray(out["muhat"], float)
                sig = np.asarray(out["sigmahat"], float).reshape(p, p)
                ll = observed_loglik(X, mu, sig)
                rec.update({
                    "wall_median_s": out["wall_median_s"],
                    "wall_times_s": out["wall_times_s"],
                    "n_iter": out["iterations"],
                    "converged": bool(out["converged"]),
                    "loglik_numpy": ll,
                    "loglik_norm": out["loglik"],
                    "loglik_deficit": ll_py - ll,
                    "sigma_rel_fro": float(np.linalg.norm(sig - ref.sigmahat)
                                           / np.linalg.norm(ref.sigmahat)),
                    "mu_max_abs_diff": float(np.max(np.abs(mu - ref.muhat))),
                    "speedup_pystat_over_norm": out["wall_median_s"] / py["wall_median_s"],
                    "norm_version": out["norm_version"],
                    "r_version": out["r_version"],
                })
            records.append(rec)
            print(f"   norm crit={crit:g}: {rec.get('wall_median_s', rec.get('error'))} "
                  f"iter={rec.get('n_iter')} deficit={rec.get('loglik_deficit')} "
                  f"rel_fro={rec.get('sigma_rel_fro')}", flush=True)

    payload = {"study": "compare_norm", "kind": "cpu-vs-r-norm-em",
               "pystatistics_version": _ps.__version__,
               "criteria": list(CRITERIA), "maxits": MAXITS,
               "note": ("pystatistics direct (CPU, FP64; 3 timed reps after 1 warm-up) "
                        "vs R norm::em.norm (1 timed fit per criterion). Log-likelihoods "
                        "evaluated in NumPy at each engine's estimates."),
               "records": records}
    _OUTDIR.mkdir(parents=True, exist_ok=True)
    out = _OUTDIR / f"{args.tag}.json"
    guard_artifact_path(out)
    out.write_text(json.dumps(payload, indent=2, default=str))
    print(f"\nwrote {out}  ({len(records)} records)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
