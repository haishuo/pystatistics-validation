#!/usr/bin/env python3
"""Categorical MICE on predictors of very different scales, against R and the truth.

Up to pystatistics 8.1.0 every MICE conditional model was stabilized by one
scalar penalty sized by the mean column magnitude, so imputations depended on
the units of the predictors and small-scale slopes were shrunk toward zero.
8.2.0 made the penalties scale-equivariant. This study checks the categorical
methods (logreg, polyreg, polr) on data where that matters, against R ``mice``
and against the known data-generating process.

DGP (per replication, seed ``20260617 + i``): three correlated standard normal
latents (pairwise correlation 0.3) observed as predictors on scales
``--scales`` (default 1000, 0.1, 1). From the latents:

  * ``b`` binary, logit = -0.3 + z1 - z2 + 0.5 z3;
  * ``nom`` 3-class multinomial, class logits (0, 0.8 z1 + 0.8 z2,
    -0.8 z2 + 0.8 z3);
  * ``ord`` 4-level proportional odds, latent z1 + z2 - 0.5 z3 + logistic,
    cut at -1, 0, 1.

``b``, ``nom`` and ``ord`` are each 30% MCAR; the predictors are complete. Each
method imputes with its defaults for those kinds (logreg / polyreg / polr), m
and maxit from the CLI.

Scored per method:
  * COVERAGE and BIAS of the pooled (Rubin's rules) logistic regression of
    ``b`` on the three predictors, against the true coefficients;
  * ACCURACY: the share of imputed ``nom`` and ``ord`` cells equal to the
    held-out true value, averaged over the m imputations.

R ``mice`` drops a predictor whose variance is below its collinearity
threshold (a logged event) — at scale 1e-3 it drops it from every model — so
the R arm records its logged-event count; a non-zero count means R is not a
valid reference at those scales.

Usage:
  python drivers/mice/generate_scale_heterogeneity.py --out <run.json> --backends cpu,gpu
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

import study_common as sc

_HERE = Path(__file__).resolve().parent
_R_WORKER = _HERE / "_r" / "scale_heterogeneity.R"

KINDS = ("numeric", "numeric", "numeric", "binary", "categorical", "ordered")
COLUMNS = ("x1", "x2", "x3", "b", "nom", "ord")
_RHO = 0.3
_MISS = 0.3
_B_COEF = np.array([-0.3, 1.0, -1.0, 0.5])       # intercept, z1, z2, z3
_ORD_CUTS = (-1.0, 0.0, 1.0)


def true_coefficients(scales: np.ndarray) -> np.ndarray:
    """Coefficients of logit P(b=1) on the observed (scaled) predictors."""
    return np.concatenate([[_B_COEF[0]], _B_COEF[1:] / scales])


def make_replication(seed: int, n: int, scales: np.ndarray):
    """Return ``(full, masked)`` (n, 6) matrices; NaN marks a missing cell."""
    g = np.random.default_rng(seed)
    cov = np.full((3, 3), _RHO) + (1 - _RHO) * np.eye(3)
    z = g.multivariate_normal(np.zeros(3), cov, size=n)
    x = z * scales
    pb = 1 / (1 + np.exp(-(_B_COEF[0] + z @ _B_COEF[1:])))
    b = (g.random(n) < pb).astype(float)
    eta = np.column_stack([np.zeros(n), 0.8 * z[:, 0] + 0.8 * z[:, 1],
                           -0.8 * z[:, 1] + 0.8 * z[:, 2]])
    pn = np.exp(eta)
    pn /= pn.sum(axis=1, keepdims=True)
    nom = (g.random(n)[:, None] > np.cumsum(pn, axis=1)).sum(axis=1).astype(float)
    lat = z[:, 0] + z[:, 1] - 0.5 * z[:, 2] + g.logistic(size=n)
    ordv = np.digitize(lat, _ORD_CUTS).astype(float)
    full = np.column_stack([x, b, nom, ordv])
    masked = full.copy()
    for j in (3, 4, 5):
        masked[g.random(n) < _MISS, j] = np.nan
    return full, masked


def _score_pystatistics(sol, full, masked, m: int) -> dict[str, Any]:
    from pystatistics.mice import pool
    from pystatistics.regression import fit

    est, var, acc = [], [], {"nom": [], "ord": []}
    for c in sol.completed_datasets():
        X = np.column_stack([np.ones(len(c)), c[:, :3]])
        g = fit(X, c[:, 3], family="binomial")
        est.append(np.asarray(g.coefficients))
        var.append(np.asarray(g.standard_errors) ** 2)
        for j, name in ((4, "nom"), (5, "ord")):
            miss = np.isnan(masked[:, j])
            acc[name].append(float(np.mean(c[miss, j] == full[miss, j])))
    p = pool(np.array(est), np.array(var), df_complete=len(full) - 4)
    return {"est": np.atleast_1d(p.estimate).tolist(),
            "lo": np.atleast_1d(p.ci_lower).tolist(),
            "hi": np.atleast_1d(p.ci_upper).tolist(),
            "acc_nom": float(np.mean(acc["nom"])), "acc_ord": float(np.mean(acc["ord"]))}


def run_r(reps, n, scales, m, maxit) -> dict[int, dict[str, Any]]:
    """Run the R arm over every replication in one Rscript call."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for i in range(reps):
            seed = sc.BASE_SEED + i
            full, masked = make_replication(seed, n, scales)
            for tag, mat in (("full", full), ("miss", masked)):
                np.savetxt(tmp / f"{tag}_{i:04d}.csv", mat, delimiter=",",
                           header=",".join(COLUMNS), comments="", fmt="%.17g")
        out = tmp / "r.json"
        proc = subprocess.run(["Rscript", str(_R_WORKER), str(tmp), str(m), str(maxit),
                               str(sc.BASE_SEED), str(out)],
                              capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"R worker failed:\n{proc.stderr[-2000:]}")
        rows = json.loads(out.read_text())
    return {int(r["rep"]): r for r in rows}


def summarize(per_rep: list[dict[str, Any]], truth: np.ndarray) -> dict[str, Any]:
    est = np.array([r["est"] for r in per_rep])
    lo = np.array([r["lo"] for r in per_rep])
    hi = np.array([r["hi"] for r in per_rep])
    return {"coverage": ((lo <= truth) & (truth <= hi)).mean(axis=0).tolist(),
            "relative_bias": ((est.mean(axis=0) - truth) / np.abs(truth)).tolist(),
            "acc_nom": float(np.mean([r["acc_nom"] for r in per_rep])),
            "acc_ord": float(np.mean([r["acc_ord"] for r in per_rep]))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sc.add_common_args(ap)
    ap.add_argument("--reps", type=int, default=150)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--m", type=int, default=10)
    ap.add_argument("--maxit", type=int, default=10)
    ap.add_argument("--scales", default="1000,0.1,1")
    ap.add_argument("--backends", default="cpu,gpu")
    ap.add_argument("--no-r", action="store_true", help="skip the R arm")
    args = ap.parse_args(argv)

    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    scales = np.array([float(s) for s in args.scales.split(",")])
    if scales.shape != (3,):
        ap.error("--scales needs three values")
    truth = true_coefficients(scales)

    per_method: dict[str, list[dict[str, Any]]] = {f"pystat_{b}": [] for b in backends}
    failures: dict[str, list[str]] = {k: [] for k in per_method}
    for i in range(args.reps):
        seed = sc.BASE_SEED + i
        full, masked = make_replication(seed, args.n, scales)
        for bk in backends:
            try:
                _, sol = sc.fit_mice(masked, backend=bk, m=args.m, maxit=args.maxit,
                                     seed=seed, repeats=1, warmup=0,
                                     capture_memory=False, column_kinds=KINDS)
                per_method[f"pystat_{bk}"].append(
                    {"rep": i, **_score_pystatistics(sol, full, masked, args.m)})
            except Exception as exc:  # noqa: BLE001 - a raising fit is a recorded outcome
                failures[f"pystat_{bk}"].append(f"rep {i}: {type(exc).__name__}: {exc}"[:300])
        if (i + 1) % 25 == 0:
            print(f"  rep {i + 1}/{args.reps}", flush=True)

    extra_config: dict[str, Any] = {}
    if not args.no_r:
        r_rows = run_r(args.reps, args.n, scales, args.m, args.maxit)
        per_method["r"] = [{"rep": i, **{k: r[k] for k in
                                         ("est", "lo", "hi", "acc_nom", "acc_ord")}}
                           for i, r in sorted(r_rows.items())]
        failures["r"] = []
        first = next(iter(r_rows.values()))
        extra_config.update(r_mice_version=first["mice_version"],
                            r_version=first["r_version"],
                            r_logged_events=int(sum(r["events"] for r in r_rows.values())))

    records = []
    for name, rows in per_method.items():
        rec: dict[str, Any] = {"method": name, "n_runs": len(rows),
                               "n_failed": len(failures[name]),
                               "failures": failures[name][:5]}
        if rows:
            rec.update(summarize(rows, truth))
        rec["per_rep"] = rows
        records.append(rec)
        cov = rec.get("coverage")
        print(f"{name:>12}: coverage={np.round(cov, 3).tolist() if cov else None} "
              f"acc_nom={rec.get('acc_nom')} acc_ord={rec.get('acc_ord')} "
              f"failed={rec['n_failed']}", flush=True)
    if "r_logged_events" in extra_config:
        print(f"R logged events: {extra_config['r_logged_events']}", flush=True)

    config = {"reps": args.reps, "n": args.n, "m": args.m, "maxit": args.maxit,
              "scales": scales.tolist(), "rho": _RHO, "miss_rate": _MISS,
              "true_coefficients": truth.tolist(), "backends": backends,
              "seed": sc.BASE_SEED, "replication_seed": "seed + i",
              "coefficient_order": ["(Intercept)", "x1", "x2", "x3"], **extra_config}
    out = sc.write_study(args.out, study="scale_heterogeneity", config=config,
                         records=records, backends=backends, host=args.host,
                         allow_editable=args.allow_editable)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
