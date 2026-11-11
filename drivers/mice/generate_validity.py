#!/usr/bin/env python3
"""Rubin's-rules validity by analysis arm (Monte-Carlo coverage / bias).

For a known linear DGP, repeatedly (1) draw complete data, (2) impose
missingness (MCAR and MAR), (3) analyse by each arm, and measure per coefficient
bias / empirical SE / mean model SE / 95% CI coverage / CI width / RMSE / FMI
against the KNOWN truth. Arms: MICE on a pystatistics backend (``cpu``, ``gpu``),
the complete-data oracle, listwise deletion, and single mean imputation.

Design (the gpu-mice paper's, unchanged): n = 1000, p = 6, m = 20, maxit = 10,
30% missing, rho = 0.5, noise sd 1; mechanisms mcar + mar; methods pmm + norm;
500 replications; per-replication seed 20260617 + 1000 (r + 1).

Usage:
  python drivers/mice/generate_validity.py --out <run.json> \
      --arms cpu,complete,listwise,mean
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from typing import Any

import numpy as np

import study_common as sc
from analysis import ArmEstimate, listwise, mean_impute, pool_mice_ols, single_fit_arm
from dgp import default_beta, impose_mar, impose_mcar, make_complete

N, P, M, MAXIT, RATE, RHO, NOISE_SD, ALPHA = 1_000, 6, 20, 10, 0.3, 0.5, 1.0, 0.05
MECHANISMS = ("mcar", "mar")
METHODS = ("pmm", "norm")
ARMS = ("cpu", "gpu", "complete", "listwise", "mean")


def replication_seed(r: int) -> int:
    """Deterministic per-replication seed."""
    return sc.BASE_SEED + 1000 * (r + 1)


def impose(complete, mechanism: str, seed: int) -> np.ndarray:
    """Apply the requested missingness mechanism to a complete matrix."""
    if mechanism == "mcar":
        return impose_mcar(complete.matrix, rate=RATE, seed=seed)
    if mechanism == "mar":
        # Driver = last predictor (always observed); targets = response + first
        # two predictors. Missingness depends only on the observed driver.
        return impose_mar(complete.matrix, rate=RATE, seed=seed,
                          driver_col=complete.p, target_cols=(0, 1, 2))
    raise ValueError(f"unknown mechanism {mechanism!r}")


def arm_estimate(arm: str, incomplete: np.ndarray, complete: np.ndarray,
                 method: str, seed: int) -> ArmEstimate:
    """One arm's per-coefficient inference for a single replication."""
    n, k = incomplete.shape           # k = p + 1 coefficients
    if arm in ("cpu", "gpu"):
        _, sol = sc.fit_mice(incomplete, backend=arm, m=M, maxit=MAXIT,
                             method=method, seed=seed, repeats=1,
                             capture_memory=False)
        return pool_mice_ols(sol.completed_datasets(), dfcom=n - k, alpha=ALPHA)
    if arm == "complete":
        return single_fit_arm(complete, alpha=ALPHA)
    if arm == "listwise":
        return single_fit_arm(listwise(incomplete), alpha=ALPHA)
    if arm == "mean":
        return single_fit_arm(mean_impute(incomplete), alpha=ALPHA)
    raise ValueError(f"unknown arm {arm!r}")


def aggregate(truth: np.ndarray, ests: list[ArmEstimate]) -> dict[str, Any]:
    """Reduce per-replication estimates to coverage/bias metrics per coefficient."""
    est = np.array([e.estimate for e in ests])
    lo = np.array([e.ci_low for e in ests])
    hi = np.array([e.ci_high for e in ests])
    se = np.array([e.se for e in ests])
    fmi = np.array([e.fmi for e in ests])
    covered = (lo <= truth) & (truth <= hi)
    mean_fmi = [float(c[np.isfinite(c)].mean()) if np.isfinite(c).any() else None
                for c in fmi.T]
    return {
        "coefficients": truth.tolist(),
        "n_replications": int(est.shape[0]),
        "bias": (est.mean(axis=0) - truth).tolist(),
        "empirical_se": est.std(axis=0, ddof=1).tolist(),
        "mean_model_se": se.mean(axis=0).tolist(),
        "coverage": covered.mean(axis=0).tolist(),
        "ci_width": (hi - lo).mean(axis=0).tolist(),
        "rmse": np.sqrt(((est - truth) ** 2).mean(axis=0)).tolist(),
        "mean_fmi": mean_fmi,
        # Headline: coverage averaged over the slopes (intercept excluded).
        "coverage_slopes_mean": float(covered.mean(axis=0)[1:].mean()),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sc.add_common_args(ap)
    ap.add_argument("--replications", type=int, default=500)
    ap.add_argument("--arms", default=",".join(ARMS))
    args = ap.parse_args(argv)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    truth = default_beta(P)
    config = {"n": N, "p": P, "m": M, "maxit": MAXIT, "rate": RATE, "rho": RHO,
              "noise_sd": NOISE_SD, "alpha": ALPHA, "mechanisms": list(MECHANISMS),
              "methods": list(METHODS), "arms": arms,
              "n_replications": args.replications, "seed": sc.BASE_SEED,
              "replication_seed": "seed + 1000*(r+1); missingness seed+7; mice seed+1"}

    records: list[dict[str, Any]] = []
    for mechanism in MECHANISMS:
        for method in METHODS:
            collected: dict[str, list[ArmEstimate]] = defaultdict(list)
            failures: dict[str, list[str]] = defaultdict(list)
            for r in range(args.replications):
                seed = replication_seed(r)
                complete = make_complete(N, P, seed=seed, rho=RHO, noise_sd=NOISE_SD)
                incomplete = impose(complete, mechanism, seed + 7)
                for arm in arms:
                    try:
                        collected[arm].append(
                            arm_estimate(arm, incomplete, complete.matrix, method, seed + 1))
                    except Exception as exc:  # noqa: BLE001 - counted, never hidden
                        failures[arm].append(f"rep {r}: {type(exc).__name__}: {exc}"[:300])
                if (r + 1) % max(1, args.replications // 5) == 0:
                    print(f"[{mechanism}/{method}] {r + 1}/{args.replications}", flush=True)
            for arm in arms:
                rec: dict[str, Any] = {"mechanism": mechanism, "method": method,
                                       "arm": arm, "n_failed": len(failures[arm]),
                                       "failures": failures[arm][:5]}
                if collected[arm]:
                    rec.update(aggregate(truth, collected[arm]))
                records.append(rec)
                print(f"  {mechanism}/{method}/{arm}: coverage(slopes)="
                      f"{rec.get('coverage_slopes_mean')} failed={rec['n_failed']}",
                      flush=True)
            sc.write_study(args.out, study="validity", config=config, records=records,
                           backends=[a for a in arms if a in ("cpu", "gpu")] or ["cpu"],
                           host=args.host, allow_editable=args.allow_editable)
    print(f"wrote {args.out} ({len(records)} records)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
