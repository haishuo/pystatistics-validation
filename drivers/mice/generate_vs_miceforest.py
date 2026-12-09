#!/usr/bin/env python3
"""Scale comparison: classical GPU MICE (pystatistics) vs the ML imputer miceforest.

The claim is narrow: classical MICE on the GPU (1) completes at the scales where
one reaches for an ML imputer, and (2) is in the same wall-clock range as
miceforest (chained equations with LightGBM gradient-boosted trees), while
remaining the method validated against R. Both imputers receive the identical
incomplete matrix. Per size we time:

  * pystatistics on the accelerator (one warm-up, one timed run) and on the CPU
    up to ``--cpu-max`` rows;
  * miceforest on CPU (multithreaded LightGBM) and on LightGBM's ``gpu`` device.

A failure (out of memory, a LightGBM error, a refused fit) is recorded as data,
so a choke point is a data point. Run on an idle machine.

Design (the gpu-mice paper's): m = 5, 5 iterations, 20% MCAR on ``make_mixed``
for the synthetic sizes 50k / 100k / 250k / 500k / 1M; seed 20260617. The
real-data rows use a curated public extract (``--curated``; BRFSS at 100k /
250k / all rows) with its own missingness. ``--survey NAME`` reads a
registration-gated store file instead; no current report uses it.

Usage:
  python drivers/mice/generate_vs_miceforest.py --out <run.json> \
      --curated <dir>/brfss_2024.csv.gz
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

import study_common as sc
from dgp import impose_mcar, make_mixed
from run_miceforest import run_miceforest


def _pystat(X, kinds, backend: str, m: int, maxit: int) -> dict[str, Any]:
    try:
        summary, sol = sc.fit_mice(X, backend=backend, m=m, maxit=maxit,
                                   seed=sc.BASE_SEED, repeats=1,
                                   column_kinds=tuple(kinds))
    except Exception as exc:  # noqa: BLE001 - a choke point is a data point
        return {"elapsed_s": None, "failed": f"{type(exc).__name__}: {str(exc)[:300]}"}
    return {"elapsed_s": summary["median_s"],
            "peak_mem_bytes": summary.get("peak_mem_bytes"),
            "backend_name": sol.backend_name}


def _mf(X, kinds, m: int, maxit: int, device: str) -> dict[str, Any]:
    # The gpu (OpenCL) device runs in its own process: it can abort natively.
    r = run_miceforest(X, kinds, m=m, iterations=maxit, device=device,
                       seed=sc.BASE_SEED, isolate=(device == "gpu"))
    return {"elapsed_s": None if r.failed else r.elapsed_s, "device": r.device,
            "failed": r.failed}


def bench_one(label: str, X, kinds, *, m: int, maxit: int, cpu_max: int) -> dict[str, Any]:
    n = int(X.shape[0])
    print(f"  [{label}] n={n} p={X.shape[1]} ...", flush=True)
    rec: dict[str, Any] = {"label": label, "n": n, "p": int(X.shape[1]),
                           "m": m, "maxit": maxit, "seed": sc.BASE_SEED}
    rec["pystat_gpu"] = _pystat(X, kinds, "gpu", m, maxit)
    rec["pystat_cpu"] = (_pystat(X, kinds, "cpu", m, maxit) if n <= cpu_max
                         else {"elapsed_s": None, "skipped": "impractical at scale"})
    rec["miceforest_cpu"] = _mf(X, kinds, m, maxit, "cpu")
    rec["miceforest_gpu"] = _mf(X, kinds, m, maxit, "gpu")
    pg = rec["pystat_gpu"]["elapsed_s"]
    mf_best = min([t for t in (rec["miceforest_cpu"]["elapsed_s"],
                               rec["miceforest_gpu"]["elapsed_s"]) if t is not None],
                  default=None)
    rec["miceforest_best_s"] = mf_best
    rec["pystat_gpu_over_mf_best"] = (pg / mf_best) if (pg and mf_best) else None
    rec["mf_best_over_pystat_gpu"] = (mf_best / pg) if (pg and mf_best) else None
    print(f"    pystat gpu={pg} cpu={rec['pystat_cpu']['elapsed_s']} | "
          f"mf cpu={rec['miceforest_cpu']['elapsed_s']} "
          f"gpu={rec['miceforest_gpu']['elapsed_s']}", flush=True)
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sc.add_common_args(ap)
    ap.add_argument("--sizes", default="50000,100000,250000,500000,1000000")
    ap.add_argument("--survey", default=None, help="also run a survey dataset (e.g. cses)")
    ap.add_argument("--curated", type=Path, default=None,
                    help="curated public-data extract (<name>.csv.gz)")
    ap.add_argument("--survey-sizes", default="100000,250000,0",
                    help="row counts for the real-data rows; 0 = every row")
    ap.add_argument("--m", type=int, default=5)
    ap.add_argument("--maxit", type=int, default=5)
    ap.add_argument("--cpu-max", type=int, default=100_000)
    ap.add_argument("--rate", type=float, default=0.2)
    args = ap.parse_args(argv)

    import lightgbm
    import miceforest

    sizes = [int(x) for x in args.sizes.split(",") if x]
    survey_sizes = [int(x) for x in args.survey_sizes.split(",") if x]
    if args.survey and args.curated:
        ap.error("--survey and --curated are mutually exclusive")
    config = {"sizes": sizes, "survey": args.survey,
              "curated": args.curated.name if args.curated else None,
              "survey_sizes": survey_sizes,
              "m": args.m, "maxit": args.maxit, "cpu_max": args.cpu_max,
              "rate": args.rate, "seed": sc.BASE_SEED,
              "dgp": "make_mixed(seed) + impose_mcar(seed+1)",
              "miceforest_gpu_isolated": True}
    extra_env = {"miceforest": miceforest.__version__, "lightgbm": lightgbm.__version__}
    records: list[dict[str, Any]] = []

    def checkpoint():
        sc.write_study(args.out, study="vs_miceforest", config=config, records=records,
                       backends=["cpu", "gpu"], host=args.host,
                       allow_editable=args.allow_editable, extra_env=extra_env)

    for n in sizes:
        d = make_mixed(n, seed=sc.BASE_SEED)
        X = impose_mcar(d.matrix, rate=args.rate, seed=sc.BASE_SEED + 1)
        records.append({"dataset": "synthetic",
                        **bench_one("synthetic", X, d.column_kinds, m=args.m,
                                    maxit=args.maxit, cpu_max=args.cpu_max)})
        checkpoint()

    if args.survey or args.curated:
        if args.curated:
            from public_survey import load_curated
            prob = load_curated(args.curated)
            config["extract_csv_sha256"] = prob.csv_sha256
            dataset = prob.dataset_name
        else:
            from survey_mixed import build_survey_problem_mixed, survey_path
            prob = build_survey_problem_mixed(survey_path(args.survey))
            dataset = args.survey
        for n in survey_sizes:
            X = sc.subsample_rows(prob.X, n or prob.X.shape[0], sc.BASE_SEED)
            X = X[~np.isnan(X).all(axis=1)]
            records.append({"dataset": dataset,
                            **bench_one(f"survey:{dataset}", X, prob.column_kinds,
                                        m=args.m, maxit=args.maxit,
                                        cpu_max=args.cpu_max)})
            checkpoint()

    print(f"wrote {args.out} ({len(records)} records)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
