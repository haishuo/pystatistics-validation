"""Exact-Hessian check of the mvnmle observed information (torch autodiff, fp64).

One job: at a common parameter point, compare three things against the exact
Hessian of the observed-data log-likelihood obtained by torch reverse-mode
autodiff in float64:

  * pystatistics' analytic observed information
    (``pystatistics.mvnmle._information.observed_information``);
  * lavaan's standard errors with ``observed.information="h1"`` (analytic);
  * lavaan's standard errors with ``observed.information="hessian"`` (numerical
    differentiation of the gradient).

The common point is lavaan's estimate (both lavaan options share it, since the
option changes only the SEs), so all three are judged at the same (mu, Sigma).
pystatistics' information is also checked against autodiff at its own estimate.

The autodiff objective is written here, independently of the library: for each
row, -0.5 * (log det Sigma_oo + r' Sigma_oo^{-1} r) with r = x_o - mu_o, summed;
theta = [mu ; vech(Sigma)] in np.tril_indices order, with Sigma rebuilt
symmetrically from vech so derivatives are with respect to the free entries.

Usage:  python se_autodiff_check.py [tag]       (default tag: se_autodiff_v800)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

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


def autodiff_information(X: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """-Hessian of the observed-data log-likelihood at ``theta`` (exact, fp64)."""
    n, p = X.shape
    il = np.tril_indices(p)
    groups: dict[tuple[bool, ...], list[int]] = {}
    for i, row in enumerate(np.isnan(X)):
        groups.setdefault(tuple(~row), []).append(i)
    blocks = [(torch.tensor(np.flatnonzero(obs)),
               torch.tensor(X[np.ix_(rows, np.flatnonzero(obs))], dtype=torch.float64))
              for obs, rows in groups.items() if any(obs)]
    ri, ci = torch.tensor(il[0]), torch.tensor(il[1])

    def loglik(t: torch.Tensor) -> torch.Tensor:
        mu = t[:p]
        low = torch.zeros(p, p, dtype=torch.float64).index_put((ri, ci), t[p:])
        sig = low + low.T - torch.diag(torch.diag(low))
        total = torch.zeros((), dtype=torch.float64)
        for obs, xo in blocks:
            s = sig[obs][:, obs]
            r = xo - mu[obs]
            chol = torch.linalg.cholesky(s)
            z = torch.cholesky_solve(r.T, chol)
            total = total - 0.5 * (xo.shape[0] * 2 * torch.log(torch.diag(chol)).sum()
                                   + (r.T * z).sum())
        return total

    h = torch.autograd.functional.hessian(loglik, torch.tensor(theta, dtype=torch.float64))
    return -h.numpy()


def _theta(mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    return np.concatenate([mu, sigma[np.tril_indices(len(mu))]])


def _unpack(theta: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    sig = np.zeros((p, p))
    sig[np.tril_indices(p)] = theta[p:]
    return theta[:p].copy(), sig + np.tril(sig, -1).T


def _se(info: np.ndarray) -> np.ndarray:
    return np.sqrt(np.diag(np.linalg.inv(info)))


def _maxrel(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.abs(b)))


def check_one(name: str, lav_h1: dict, lav_hess: dict) -> dict:
    names, X = load(name)
    p = len(names)
    fit = mlest(X, backend="cpu", names=names)
    if not fit.converged:
        raise RuntimeError(f"{name}: pystatistics fit did not converge")

    # (a) at pystatistics' own estimate
    th_py = _theta(fit.muhat, fit.sigmahat)
    j_ad = autodiff_information(X, th_py)
    j_py = observed_information(X, fit.muhat, fit.sigmahat)
    se_ad = _se(j_ad)

    # (b) at lavaan's estimate (shared by its h1 and hessian runs)
    th_lv = np.asarray(lav_h1["estimates"], float)
    if not np.allclose(th_lv, lav_hess["estimates"], rtol=0, atol=0):
        raise RuntimeError(f"{name}: lavaan h1 and hessian runs have different estimates")
    mu_lv, sig_lv = _unpack(th_lv, p)
    j_ad_lv = autodiff_information(X, th_lv)
    se_ad_lv = _se(j_ad_lv)
    se_py_lv = _se(observed_information(X, mu_lv, sig_lv))
    se_h1 = np.asarray(lav_h1["standard_errors"], float)
    se_hess = np.asarray(lav_hess["standard_errors"], float)
    worst = int(np.argmax(np.abs(se_hess - se_ad_lv) / se_ad_lv))
    return {
        "dataset": name, "n": int(X.shape[0]), "p": p,
        "info_condition_number": float(np.linalg.cond(j_ad)),
        "at_pystatistics_point": {
            "information_max_rel_entry": float(np.max(np.abs(j_py - j_ad)) / np.max(np.abs(j_ad))),
            "se_max_rel": _maxrel(np.sqrt(np.diag(fit.vcov)), se_ad),
        },
        "at_lavaan_point": {
            "pystatistics_se_max_rel_vs_autodiff": _maxrel(se_py_lv, se_ad_lv),
            "lavaan_h1_se_max_rel_vs_autodiff": _maxrel(se_h1, se_ad_lv),
            "lavaan_hessian_se_max_rel_vs_autodiff": _maxrel(se_hess, se_ad_lv),
            "lavaan_hessian_worst_parameter": fit.parameter_names[worst],
            "lavaan_hessian_worst_se": float(se_hess[worst]),
            "autodiff_worst_se": float(se_ad_lv[worst]),
        },
        "parameter_names": list(fit.parameter_names),
        "se_autodiff_at_lavaan": se_ad_lv.tolist(),
        "se_pystatistics_at_lavaan": se_py_lv.tolist(),
        "se_lavaan_h1": se_h1.tolist(), "se_lavaan_hessian": se_hess.tolist(),
    }


def main() -> int:
    tag = sys.argv[1] if len(sys.argv) > 1 else "se_autodiff_v800"
    env = env_manifest(device="cpu", extra={**r_versions(), "torch_autodiff": torch.__version__})
    require_pypi(env)
    data = {k: load(k) for k in DATASETS}
    lav_h1 = run_lavaan(data, observed_information="h1")
    lav_hess = run_lavaan(data, observed_information="hessian")
    records = [check_one(k, lav_h1[k], lav_hess[k]) for k in DATASETS]
    for r in records:
        a, b = r["at_pystatistics_point"], r["at_lavaan_point"]
        print(f"{r['dataset']:>14} cond={r['info_condition_number']:.1e}  "
              f"py-vs-AD info {a['information_max_rel_entry']:.1e} se {a['se_max_rel']:.1e} | at lavaan point: "
              f"py {b['pystatistics_se_max_rel_vs_autodiff']:.1e}  h1 {b['lavaan_h1_se_max_rel_vs_autodiff']:.1e}  "
              f"hessian {b['lavaan_hessian_se_max_rel_vs_autodiff']:.1e} ({b['lavaan_hessian_worst_parameter']})",
              flush=True)
    payload = {"study": "se_autodiff_check", "kind": "observed-information-vs-exact-hessian",
               "pystatistics_version": pystatistics.__version__, "env": env, "records": records}
    out_dir = artifact_root(_REPO) / "mvnmle" / f"v{pystatistics.__version__}" / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{tag}.json"
    guard_artifact_path(out)
    out.write_text(json.dumps(payload, indent=2))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
