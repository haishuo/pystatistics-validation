"""Coverage of mvnmle's nominal 95% intervals under MAR (Monte Carlo).

One job: simulate MVN data on very different column scales with MAR
missingness driven by a fully observed column, fit
``pystatistics.mvnmle.mlest`` on the CPU, and record how often each interval
accessor covers the true value:

  means         ``conf_int``              (Wald)
  SDs           ``sd_conf_int``           (Wald on the log scale)
  variances     ``covariance_conf_int``   diagonal (Wald)
  covariances   ``covariance_conf_int``   off-diagonal (Wald)
  correlations  ``correlation_conf_int``  off-diagonal (Fisher z)

Design (fixed; deterministic given SEED, Rule 6):
  * cells: p in {3, 5} x n in {100, 500};
  * column scales: p=3 -> (1, 0.1, 1000); p=5 -> (1, 0.1, 10, 1000, 1);
    means 0.5 * scale * (1..p) so location and scale both differ;
  * correlation R_ij = 0.6 ** |i - j|;
  * column 0 fully observed; column j >= 1 missing with probability
    logistic(c_j + 1.5 z_0), z_0 the standardized column 0, with c_j solved by
    Gauss-Hermite quadrature so the marginal rates cycle 0.2 / 0.3 / 0.4 (MAR);
  * REPS replications per cell, each from its own SeedSequence child.

A replication whose fit does not converge (or whose information is not
positive definite) is counted and excluded, never silently retried.

Usage:  python se_coverage.py [tag] [reps]   (defaults: se_coverage_v800, 5000)
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
sys.path[:0] = [str(_HERE.parent / "_shared")]
from artifact_root import artifact_root  # noqa: E402
from artifact_guard import guard_artifact_path  # noqa: E402

import pystatistics  # noqa: E402
from pystatistics.mvnmle import mlest  # noqa: E402
from pystatsval.device import env_manifest, require_pypi  # noqa: E402

SEED = 20261208
SLOPE = 1.5
RATES = (0.2, 0.3, 0.4)
CELLS = [(3, 100), (3, 500), (5, 100), (5, 500)]
SCALES = {3: (1.0, 0.1, 1000.0), 5: (1.0, 0.1, 10.0, 1000.0, 1.0)}
TYPES = ("mean", "sd", "var", "cov", "corr")


def intercept_for_rate(rate: float) -> float:
    """c with E[logistic(c + SLOPE Z)] = rate, Z ~ N(0,1) (Gauss-Hermite)."""
    x, w = np.polynomial.hermite_e.hermegauss(80)
    w = w / w.sum()
    return brentq(lambda c: float(np.sum(w * expit(c + SLOPE * x))) - rate, -20, 20)


def truth(p: int) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(SCALES[p])
    idx = np.arange(p)
    R = 0.6 ** np.abs(idx[:, None] - idx[None, :])
    return 0.5 * s * (idx + 1), R * np.outer(s, s)


def simulate(rng: np.random.Generator, n: int, mu: np.ndarray, sigma: np.ndarray,
             intercepts: np.ndarray) -> np.ndarray:
    p = len(mu)
    X = rng.multivariate_normal(mu, sigma, size=n, method="cholesky")
    z0 = (X[:, 0] - mu[0]) / np.sqrt(sigma[0, 0])
    for j in range(1, p):
        X[rng.random(n) < expit(intercepts[j - 1] + SLOPE * z0), j] = np.nan
    return X


def covered(ci: np.ndarray, value: np.ndarray) -> np.ndarray:
    return (ci[..., 0] <= value) & (value <= ci[..., 1])


def run_cell(p: int, n: int, reps: int, seed_seq: np.random.SeedSequence) -> dict:
    mu, sigma = truth(p)
    sd = np.sqrt(np.diag(sigma))
    corr = sigma / np.outer(sd, sd)
    iu = np.triu_indices(p, 1)
    intercepts = np.array([intercept_for_rate(RATES[(j - 1) % len(RATES)]) for j in range(1, p)])
    hits = {t: [] for t in TYPES}
    failures, miss_rates, t0 = [], [], time.perf_counter()
    for r, child in enumerate(seed_seq.spawn(reps)):
        X = simulate(np.random.default_rng(child), n, mu, sigma, intercepts)
        miss_rates.append(np.isnan(X).mean(axis=0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # non-convergence is recorded below
            fit = mlest(X, backend="cpu")
        if not fit.converged:
            failures.append({"rep": r, "reason": "not_converged", "n_iter": int(fit.n_iter)})
            continue
        try:
            cov_hit = covered(fit.covariance_conf_int, sigma)
            rep_hits = {"mean": covered(fit.conf_int, mu),
                        "sd": covered(fit.sd_conf_int, sd),
                        "var": np.diag(cov_hit), "cov": cov_hit[iu],
                        "corr": covered(fit.correlation_conf_int, corr)[iu]}
        except Exception as exc:  # noqa: BLE001 - recorded, not swallowed
            failures.append({"rep": r, "reason": f"{type(exc).__name__}: {exc}"})
            continue
        for t in TYPES:                         # every type on the same reps
            hits[t].append(rep_hits[t])
    used = len(hits["mean"])
    out = {"p": p, "n": n, "reps": reps, "reps_used": used, "failures": failures,
           "scales": list(SCALES[p]), "target_missing_rates": [RATES[(j - 1) % 3] for j in range(1, p)],
           "realized_missing_rates": np.mean(miss_rates, axis=0).tolist(),
           "wall_s": time.perf_counter() - t0, "coverage": {}}
    for t in TYPES:
        c = np.mean(np.asarray(hits[t], float), axis=0)   # per-parameter coverage
        out["coverage"][t] = {
            "per_parameter": c.tolist(),
            "min": float(c.min()), "max": float(c.max()), "mean": float(c.mean()),
            "mcse_per_parameter": float(np.sqrt(0.95 * 0.05 / used)),
        }
    return out


def main() -> int:
    tag = sys.argv[1] if len(sys.argv) > 1 else "se_coverage_v800"
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
    if reps < 1000:
        raise SystemExit("reps must be >= 1000 for the canonical coverage study")
    env = env_manifest(device="cpu")
    require_pypi(env)
    children = np.random.SeedSequence(SEED).spawn(len(CELLS))
    records = []
    for (p, n), ss in zip(CELLS, children):
        rec = run_cell(p, n, reps, ss)
        records.append(rec)
        print(f"p={p} n={n}: used {rec['reps_used']}/{reps} ({rec['wall_s']:.0f}s)  "
              + "  ".join(f"{t} {v['min']:.3f}-{v['max']:.3f}" for t, v in rec["coverage"].items()),
              flush=True)
    payload = {"study": "se_coverage", "kind": "nominal-95-interval-coverage-mar",
               "pystatistics_version": pystatistics.__version__, "seed": SEED,
               "slope": SLOPE, "conf_level": 0.95, "env": env, "records": records}
    out_dir = artifact_root(_REPO) / "mvnmle" / f"v{pystatistics.__version__}" / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{tag}.json"
    guard_artifact_path(out)
    out.write_text(json.dumps(payload, indent=2))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
