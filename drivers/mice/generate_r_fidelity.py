#!/usr/bin/env python3
"""R ``mice`` head-to-head on numeric data: speed, plus distributional fidelity.

For each problem size the SAME incomplete matrix is imputed by pystatistics (each
requested backend) and by R ``mice``; the record carries every wall-clock, the
speedups over R, and — for the CPU (FP64 reference) path — the per-column
distributional agreement with R (mean, sd, quantiles, Wasserstein-1). R's RNG
stream is not reproduced; the claim is distributional agreement.

Design (the gpu-mice paper's, unchanged): sizes (n, p) = (1000, 6), (5000, 10),
(20000, 20); m = 50; maxit = 20; 20% MCAR; methods pmm and norm; seed 20260617;
pystatistics timed as the median of ``--repeats`` runs after one accelerator
warm-up; R timed once (``system.time`` around ``mice()``).

Usage:
  python drivers/mice/generate_r_fidelity.py --out <run.json> --backends cpu,gpu
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
from scipy import stats

import study_common as sc
from dgp import impose_mcar, make_complete

SIZES = [(1_000, 6), (5_000, 10), (20_000, 20)]
M, MAXIT, RATE = 50, 20, 0.2
METHODS = ("pmm", "norm")


def _dist_summary(values: np.ndarray) -> dict[str, float]:
    q = np.percentile(values, [10, 25, 50, 75, 90])
    return {"mean": float(values.mean()), "sd": float(values.std(ddof=1)),
            "q10": float(q[0]), "q25": float(q[1]), "q50": float(q[2]),
            "q75": float(q[3]), "q90": float(q[4])}


def compare_columns(ours: dict[int, np.ndarray],
                    r_per_col: dict[str, np.ndarray]) -> dict[str, Any]:
    """Per-column distributional agreement between pystatistics and R."""
    out: dict[str, Any] = {}
    for col, our_vals in ours.items():
        r_vals = r_per_col.get(f"x{col}")
        if r_vals is None or our_vals.size == 0 or r_vals.size == 0:
            continue
        out[f"x{col}"] = {
            "pystatistics": _dist_summary(our_vals),
            "r_mice": _dist_summary(r_vals),
            "mean_abs_diff": abs(float(our_vals.mean()) - float(r_vals.mean())),
            "wasserstein": float(stats.wasserstein_distance(our_vals, r_vals)),
        }
    return out


def run_size(n: int, p: int, method: str, backends: list[str],
             repeats: int) -> dict[str, Any]:
    complete = make_complete(n, p, seed=sc.BASE_SEED)
    incomplete = impose_mcar(complete.matrix, rate=RATE, seed=sc.BASE_SEED + 1)

    py: dict[str, Any] = {}
    cpu_vals: dict[int, np.ndarray] = {}
    for backend in backends:
        try:
            summary, sol = sc.fit_mice(incomplete, backend=backend, m=M, maxit=MAXIT,
                                       method=method, seed=sc.BASE_SEED,
                                       repeats=repeats)
        except Exception as exc:  # noqa: BLE001 - a failing fit is a recorded outcome
            py[backend] = {"median_s": None, "failed": f"{type(exc).__name__}: {exc}"}
            continue
        py[backend] = {**sc.timing_fields(summary), "backend_name": sol.backend_name}
        if backend == "cpu":
            cpu_vals = sc.imputations_by_column(sol)

    r = sc.try_r_mice(incomplete, m=M, maxit=MAXIT, method=method, seed=sc.BASE_SEED,
                      dataset=f"n{n}_p{p}")
    r_s = r.get("elapsed_s")

    def speedup(bk: str):
        t = py.get(bk, {}).get("median_s")
        return (r_s / t) if (r_s and t) else None

    return {"n": n, "p": p, "m": M, "maxit": MAXIT, "method": method, "rate": RATE,
            "seed": sc.BASE_SEED, "repeats": repeats,
            "pystatistics": py, "r_mice": sc.r_public(r),
            "speedup_over_r": {bk: speedup(bk) for bk in backends},
            "fidelity_cpu_vs_r": (compare_columns(cpu_vals, r["per_col"])
                                  if "per_col" in r else {})}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sc.add_common_args(ap)
    ap.add_argument("--backends", default="cpu,gpu")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--quick", action="store_true", help="smallest size, pmm only")
    args = ap.parse_args(argv)

    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    sizes = SIZES[:1] if args.quick else SIZES
    methods = METHODS[:1] if args.quick else METHODS
    config = {"sizes": sizes, "m": M, "maxit": MAXIT, "rate": RATE,
              "methods": list(methods), "seed": sc.BASE_SEED, "repeats": args.repeats,
              "backends": backends, "dgp": "make_complete + impose_mcar (seed, seed+1)"}

    records: list[dict[str, Any]] = []
    for n, p in sizes:
        for method in methods:
            print(f"n={n} p={p} {method} ...", flush=True)
            rec = run_size(n, p, method, backends, args.repeats)
            records.append(rec)
            print(f"  R={rec['r_mice'].get('elapsed_s')} "
                  + " ".join(f"{bk}={rec['pystatistics'][bk].get('median_s')}"
                             f"({rec['speedup_over_r'][bk]})" for bk in backends),
                  flush=True)
            sc.write_study(args.out, study="r_fidelity", config=config,
                           records=records, backends=backends, host=args.host,
                           allow_editable=args.allow_editable)
    print(f"wrote {args.out} ({len(records)} records)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
