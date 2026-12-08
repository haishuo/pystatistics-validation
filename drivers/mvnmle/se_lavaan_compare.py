"""mvnmle standard errors vs R lavaan (saturated model, FIML, analytic h1 information).

One job: for each SE dataset (``se_datasets.DATASETS``) fit
``pystatistics.mvnmle.mlest`` on the CPU and lavaan on the identical matrix,
then report the maximum relative difference of estimates and standard errors
per parameter type: means, variances, covariances (off-diagonal) and
correlations (lavaan's from ``standardizedSolution()``).

Relative differences are ``|py - lavaan| / |lavaan|``. Because a covariance or
correlation estimate can sit near zero, estimates are also reported in units of
lavaan's standard error (``|py - lavaan| / se_lavaan``), which is the scale that
matters for inference; SE differences are always relative.

Usage:  python se_lavaan_compare.py [tag]       (default tag: se_lavaan_v800)
Writes ``artifacts/mvnmle/v<installed>/runs/<tag>.json`` (or
``VALIDATION_ARTIFACT_ROOT``), guarded against overwriting committed evidence.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
sys.path[:0] = [str(_HERE), str(_HERE.parent / "_shared")]
from se_datasets import DATASETS, load  # noqa: E402
from lavaan_bridge import r_versions, run_lavaan  # noqa: E402
from artifact_root import artifact_root  # noqa: E402
from artifact_guard import guard_artifact_path  # noqa: E402

import pystatistics  # noqa: E402
from pystatistics.mvnmle import mlest  # noqa: E402
from pystatistics.mvnmle._information import observed_information  # noqa: E402
from pystatsval.device import env_manifest, require_pypi  # noqa: E402


def _kind(label: str) -> str:
    return label.split("[", 1)[0]          # mean / var / cov


def _maxrel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b) / np.abs(b)))


def _unpack(theta: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    """Split [mu ; vech(Sigma)] (np.tril_indices order) into (mu, Sigma)."""
    sig = np.zeros((p, p))
    sig[np.tril_indices(p)] = theta[p:]
    return theta[:p].copy(), sig + np.tril(sig, -1).T


def _loglik_evaluator(X: np.ndarray):
    """The library's exact fp64 observed-data log-likelihood, as f(mu, sigma)."""
    from pystatistics.mvnmle._objectives.base import MLEObjectiveBase
    from pystatistics.mvnmle.backends._em_batched import (
        build_pattern_index, compute_loglik_batched_np)
    obj = MLEObjectiveBase(np.asarray(X, dtype=np.float64), skip_validation=True)
    index = build_pattern_index(obj.patterns, X.shape[1])
    return lambda mu, sigma: float(compute_loglik_batched_np(
        np.asarray(mu, float), np.asarray(sigma, float), obj.patterns, index))


def compare_one(name: str, lav: dict) -> dict:
    """Fit pystatistics on ``name`` and compare against the lavaan result."""
    names, X = load(name)
    fit = mlest(X, backend="cpu", names=names)
    if not fit.converged:
        raise RuntimeError(f"{name}: pystatistics fit did not converge")
    labels = list(fit.parameter_names)
    if labels != list(lav["parameter_names"]):
        raise RuntimeError(f"{name}: parameter order differs:\n{labels}\n{lav['parameter_names']}")
    p = len(names)
    il = np.tril_indices(p)
    est_py = np.concatenate([fit.muhat, fit.sigmahat[il]])
    se_py = np.sqrt(np.diag(fit.vcov))
    est_lv = np.asarray(lav["estimates"], float)
    se_lv = np.asarray(lav["standard_errors"], float)
    kinds = np.array([_kind(s) for s in labels])

    by_type = {}
    for k in ("mean", "var", "cov"):
        m = kinds == k
        if not m.any():
            continue
        by_type[k] = {
            "n": int(m.sum()),
            "est_max_rel": _maxrel(est_py[m], est_lv[m]),
            "est_max_in_se": float(np.max(np.abs(est_py[m] - est_lv[m]) / se_lv[m])),
            "se_max_rel": _maxrel(se_py[m], se_lv[m]),
        }
    iu = np.triu_indices(p, 1)
    r_py, r_lv = fit.correlation_matrix[iu], np.asarray(lav["correlation"], float)[iu]
    rse_py = fit.correlation_standard_errors[iu]
    rse_lv = np.asarray(lav["correlation_standard_errors"], float)[iu]
    by_type["corr"] = {
        "n": int(iu[0].size),
        "est_max_rel": _maxrel(r_py, r_lv),
        "est_max_in_se": float(np.max(np.abs(r_py - r_lv) / rse_lv)),
        "se_max_rel": _maxrel(rse_py, rse_lv),
    }
    # SD standard errors: lavaan reports none directly; derive them from its
    # variance SEs with the same delta method (se(sd) = se(var) / (2 sd)).
    var_idx = [labels.index(f"var[{a}]") for a in names]
    sd_lv = np.sqrt(est_lv[var_idx])
    sdse_lv = se_lv[var_idx] / (2 * sd_lv)
    by_type["sd(derived)"] = {
        "n": p,
        "est_max_rel": _maxrel(fit.standard_deviations, sd_lv),
        "se_max_rel": _maxrel(fit.sd_standard_errors, sdse_lv),
    }
    # Common-point check: evaluate pystatistics' analytic observed information
    # AT lavaan's estimates. If the SE formulas agree, this removes every
    # difference except the two optimizers' stopping points.
    mu_lv, sig_lv = _unpack(est_lv, p)
    se_at_lv = np.sqrt(np.diag(np.linalg.inv(observed_information(X, mu_lv, sig_lv))))
    loglik = _loglik_evaluator(X)
    col_sd = np.nanstd(X, axis=0)
    return {
        "se_max_rel_at_lavaan_point": _maxrel(se_at_lv, se_lv),
        # Both on pystatistics' log-likelihood scale (lavaan's own logLik uses
        # a different constant): > 0 means pystatistics' point is higher.
        "loglik_py_minus_lavaan_point": float(loglik(fit.muhat, fit.sigmahat)
                                              - loglik(mu_lv, sig_lv)),
        "dataset": name, "n": int(X.shape[0]), "p": p,
        "missing_frac": float(np.isnan(X).mean()),
        "column_sd_min": float(col_sd.min()), "column_sd_max": float(col_sd.max()),
        "py_loglik": float(fit.loglik),
        "lavaan_loglik_own_convention": float(lav["loglik"]),
        "py_n_iter": int(fit.n_iter), "lavaan_iterations": int(lav["iterations"]),
        "info_condition_number": float(np.linalg.cond(np.linalg.inv(fit.vcov))),
        "by_type": by_type,
        "parameter_names": labels,
        "estimates_py": est_py.tolist(), "estimates_lavaan": est_lv.tolist(),
        "se_py": se_py.tolist(), "se_lavaan": se_lv.tolist(),
        "corr_py": r_py.tolist(), "corr_lavaan": r_lv.tolist(),
        "corr_se_py": rse_py.tolist(), "corr_se_lavaan": rse_lv.tolist(),
    }


def main() -> int:
    tag = sys.argv[1] if len(sys.argv) > 1 else "se_lavaan_v800"
    env = env_manifest(device="cpu", extra=r_versions())
    require_pypi(env)
    lav = run_lavaan({k: load(k) for k in DATASETS}, observed_information="h1")
    records = [compare_one(k, lav[k]) for k in DATASETS]
    for r in records:
        print(f"{r['dataset']:>14} n={r['n']:5d} p={r['p']:2d} cond={r['info_condition_number']:.1e} "
              f"se@lav={r['se_max_rel_at_lavaan_point']:.1e} dll={r['loglik_py_minus_lavaan_point']:+.2e}  "
              + "  ".join(f"{k}: est {v['est_max_rel']:.1e} se {v['se_max_rel']:.1e}"
                          for k, v in r["by_type"].items()), flush=True)
    overall = {}
    for r in records:
        for k, v in r["by_type"].items():
            o = overall.setdefault(k, {"est_max_rel": 0.0, "se_max_rel": 0.0})
            o["est_max_rel"] = max(o["est_max_rel"], v["est_max_rel"])
            o["se_max_rel"] = max(o["se_max_rel"], v["se_max_rel"])
    overall["se_at_lavaan_point_max_rel"] = max(r["se_max_rel_at_lavaan_point"] for r in records)
    payload = {"study": "se_lavaan_compare",
               "kind": "standard-errors-vs-lavaan-h1",
               "pystatistics_version": pystatistics.__version__,
               "lavaan_options": lav["meta"]["options"],
               "env": env, "overall_max": overall, "records": records}
    out_dir = artifact_root(_REPO) / "mvnmle" / f"v{pystatistics.__version__}" / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{tag}.json"
    guard_artifact_path(out)
    out.write_text(json.dumps(payload, indent=2))
    print("overall:", json.dumps(overall))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
