#!/usr/bin/env python3
"""Ground-truth ordinal adjudication on a (quasi-)separated sparse category.

Neither R ``mice`` nor pystatistics is a gold standard on a sparse, near-separated
ordinal category (each regularizes an ill-posed proportional-odds MLE in its own
way), so both are scored against a KNOWN data-generating process rather than
against each other.

DGP: proportional-odds ordinal Y (K = 5) whose top category is deliberately
sparse and strongly ordered by a continuous predictor x1 (quasi-separation in
finite samples). MAR missingness is imposed on BOTH Y and x1 (so x1 is itself
imputed when Y's ``polr`` is fit); x2 is the fully observed MAR driver.

Scored per method (R, and each pystatistics backend):
  * RECOVERY — total-variation distance between the pooled imputed category
    proportions over the masked Y cells and the TRUE proportions of those cells.
  * COVERAGE — Rubin's-rules 95% CI coverage of the population sparse-category
    probability (known from the DGP) across replications.

Design (the gpu-mice paper's, unchanged): 200 replications, n = 2000, m = 10,
maxit = 10, replication seed 20260617 + i, no warm-up, one fit per cell.

Usage:
  python drivers/mice/generate_ordinal_truth.py --out <run.json> --backends cpu,gpu
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
from scipy.special import expit

import study_common as sc

K = 5
SPARSE = K - 1                                   # the rare top category
# Cumulative-logit thresholds with a high top cut so the rare category stays
# sparse despite the wide linear predictor; x1 is strong, so that category is
# near-perfectly ordered by it — the quasi-separation the study targets.
_ALPHA = np.array([-0.20, 1.30, 2.80, 5.20])
_B1, _B2 = 2.5, 0.8                              # x1 strong (separation), x2 mild
KINDS = ("numeric", "numeric", "ordered")


def _category_probs(eta: np.ndarray) -> np.ndarray:
    """(n,) linear predictor -> (n, K) category probabilities."""
    cum = expit(_ALPHA[None, :] - eta[:, None])  # P(Y<=j), j=0..K-2
    lo = np.concatenate([np.zeros((len(eta), 1)), cum], axis=1)
    hi = np.concatenate([cum, np.ones((len(eta), 1))], axis=1)
    return hi - lo


def _sample_dgp(n: int, rng: np.random.Generator):
    """Return (x1, x2, y) from the proportional-odds DGP."""
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    probs = _category_probs(_B1 * x1 + _B2 * x2)
    u = rng.uniform(size=n)
    y = (u[:, None] > np.cumsum(probs, axis=1)).sum(axis=1)  # 0..K-1
    return x1, x2, y.astype(float)


def population_sparse_prob(n: int = 2_000_000, seed: int = 12345) -> float:
    """True P(Y = SPARSE) under the DGP, by a large reference draw."""
    _, _, y = _sample_dgp(n, np.random.default_rng(seed))
    return float((y == SPARSE).mean())


def _impose_mar(x1, x2, y, rng):
    """MAR missingness on Y and x1 driven by observed x2. Returns the masked
    matrix [x1, x2, Y] (NaN = missing) and the boolean Y mask."""
    miss_y = rng.uniform(size=len(y)) < expit(-0.4 + 0.7 * x2)
    miss_x1 = rng.uniform(size=len(y)) < expit(-0.7 + 0.5 * x2)
    X = np.column_stack([x1, x2, y]).astype(float)
    X[miss_x1, 0] = np.nan
    X[miss_y, 2] = np.nan
    return X, miss_y


def _props(values: np.ndarray) -> np.ndarray:
    v = np.rint(np.asarray(values)).astype(int)
    return np.bincount(v, minlength=K)[:K] / max(v.size, 1)


def _rubin_ci(q_per_imp: np.ndarray, n: int):
    """Rubin's-rules 95% CI for a proportion estimand from per-imputation Q_i."""
    m = len(q_per_imp)
    qbar = float(q_per_imp.mean())
    ubar = float((q_per_imp * (1 - q_per_imp) / n).mean())
    b = float(q_per_imp.var(ddof=1)) if m > 1 else 0.0
    half = 1.96 * np.sqrt(max(ubar + (1 + 1 / m) * b, 0.0))
    return qbar, qbar - half, qbar + half


def _score(imp_by_chain: np.ndarray, true_masked: np.ndarray,
           y_obs: np.ndarray, n: int, pi_true: float) -> dict[str, Any]:
    """imp_by_chain (m, n_mis) ordinal codes -> recovery + coverage record."""
    pooled = _props(imp_by_chain.ravel())
    true_p = _props(true_masked)
    obs_sparse = int((np.rint(y_obs) == SPARSE).sum())
    q_per_imp = np.array([(obs_sparse + int((np.rint(ch) == SPARSE).sum())) / n
                          for ch in imp_by_chain])
    qbar, lo, hi = _rubin_ci(q_per_imp, n)
    return {"tv_to_truth": float(0.5 * np.abs(pooled - true_p).sum()),
            "pooled_props": pooled.tolist(),
            "bias_by_cat": (pooled - true_p).tolist(),
            "sparse_qbar": qbar, "sparse_covered": bool(lo <= pi_true <= hi),
            "sparse_ci": [lo, hi]}


def one_replication(seed: int, n: int, m: int, maxit: int, backends, pi_true):
    """Score every method on one draw; ``None`` if a level is unobserved."""
    rng = np.random.default_rng(seed)
    x1, x2, y = _sample_dgp(n, rng)
    X, miss_y = _impose_mar(x1, x2, y, rng)
    if np.unique(np.rint(y[~np.isnan(X[:, 2])]).astype(int)).size < K:
        return None                              # need all levels observed
    true_masked, y_obs = y[miss_y], y[~miss_y]
    out: dict[str, Any] = {}
    for bk in backends:
        try:
            _, sol = sc.fit_mice(X, backend=bk, m=m, maxit=maxit, seed=seed,
                                 repeats=1, warmup=0, capture_memory=False,
                                 column_kinds=KINDS)
            out[f"pystat_{bk}"] = _score(np.asarray(sol.imputations(2)), true_masked,
                                         y_obs, n, pi_true)
        except Exception as exc:  # noqa: BLE001 - a raising fit is a recorded outcome
            out[f"pystat_{bk}_failed"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    r = sc.try_r_mice(X, m=m, maxit=maxit, method="pmm", seed=seed, column_kinds=KINDS)
    if "failed" in r:
        out["r_failed"] = r["failed"][:300]
    else:
        out["r_version"] = (r["version"], r["r_version"])
        rv = r["per_col"].get("x2")
        n_mis = int(miss_y.sum())
        if rv is not None and rv.size == m * n_mis:
            # R writes imp[[col]] column-major: (n_mis x m) flattened by column,
            # i.e. one imputation after another -> rows of (m, n_mis).
            out["r"] = _score(rv.reshape(m, n_mis), true_masked, y_obs, n, pi_true)
        else:
            out["r_failed"] = "shape mismatch"
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sc.add_common_args(ap)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--m", type=int, default=10)
    ap.add_argument("--maxit", type=int, default=10)
    ap.add_argument("--backends", default="cpu,gpu")
    args = ap.parse_args(argv)

    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    pi_true = population_sparse_prob()
    print(f"true P(Y=sparse) = {pi_true:.4f} (K={K}, n={args.n}, reps={args.reps}, "
          f"m={args.m})", flush=True)

    methods = [f"pystat_{b}" for b in backends] + ["r"]
    acc = {mth: {"tv": [], "cov": [], "bias": [], "qbar": []} for mth in methods}
    failed = {mth: [] for mth in methods}
    used = 0
    r_version = None
    for i in range(args.reps):
        rec = one_replication(sc.BASE_SEED + i, args.n, args.m, args.maxit,
                              backends, pi_true)
        if rec is None:
            continue
        used += 1
        r_version = rec.get("r_version", r_version)
        for mth in methods:
            if mth in rec:
                acc[mth]["tv"].append(rec[mth]["tv_to_truth"])
                acc[mth]["cov"].append(rec[mth]["sparse_covered"])
                acc[mth]["bias"].append(rec[mth]["bias_by_cat"])
                acc[mth]["qbar"].append(rec[mth]["sparse_qbar"])
            elif f"{mth}_failed" in rec:
                failed[mth].append(f"rep {i}: {rec[f'{mth}_failed']}")
        if (i + 1) % 25 == 0:
            print(f"  rep {i + 1}/{args.reps} (used {used}; failures "
                  f"{ {k: len(v) for k, v in failed.items()} })", flush=True)

    records: list[dict[str, Any]] = []
    for mth in methods:
        a = acc[mth]
        rec = {"method": mth, "n_runs": len(a["tv"]), "n_failed": len(failed[mth]),
               "failures": failed[mth][:5]}
        if a["tv"]:
            rec.update({
                "tv_to_truth": float(np.mean(a["tv"])),
                "sparse_coverage": float(np.mean(a["cov"])),
                "sparse_bias": float(np.mean(a["qbar"]) - pi_true),
                "bias_by_cat": np.mean(np.array(a["bias"]), axis=0).tolist()})
        records.append(rec)
        print(f"{mth:>12}: TV={rec.get('tv_to_truth')} cover={rec.get('sparse_coverage')} "
              f"bias={rec.get('sparse_bias')} n={rec['n_runs']} failed={rec['n_failed']}",
              flush=True)

    config = {"reps": args.reps, "reps_used": used, "n": args.n, "m": args.m,
              "maxit": args.maxit, "backends": backends, "pi_true": pi_true,
              "K": K, "seed": sc.BASE_SEED, "replication_seed": "seed + i",
              "r_mice_version": r_version[0] if r_version else None,
              "r_version": r_version[1] if r_version else None}
    sc.write_study(args.out, study="ordinal_truth", config=config, records=records,
                   backends=backends, host=args.host,
                   allow_editable=args.allow_editable)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
