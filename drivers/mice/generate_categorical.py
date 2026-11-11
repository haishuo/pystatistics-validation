#!/usr/bin/env python3
"""Mixed-type (categorical) MICE: scaling and R fidelity, synthetic or survey.

Every sweep fits ``logreg`` / ``polyreg`` / ``polr`` for the categorical columns
in addition to the numeric ``pmm`` draws (``method='auto'``). Per problem the
record carries each backend's wall-clock and peak memory, R ``mice``'s
wall-clock, the speedups over R, and — for EVERY backend, not only the CPU — the
per-column agreement with R: mean difference / Wasserstein-1 for numeric columns
and category-proportion total-variation distance for categorical ones.

Three data sources:
  * synthetic — ``dgp.make_mixed`` + 20% MCAR (seed, seed+1);
  * ``--curated PATH`` — a curated public-data extract (``<name>.csv.gz`` +
    sidecar, built by ``build_public_surveys.py`` from pinned CDC downloads:
    pooled NHANES adults, BRFSS); its own item-nonresponse missingness is used
    as-is, with a seeded row subsample per size;
  * ``--survey NAME`` — a compiled survey file from the central dataset store
    (``surveys/NAME.h5``), curated by ``survey_mixed``. Those files are
    registration-gated microdata; no current report uses them.

Design (the gpu-mice paper's, unchanged): m = 20, maxit = 10, seed 20260617,
median of ``--repeats`` (3) runs after one accelerator warm-up; sizes 2000 /
10000 / 50000 (synthetic) and 10000 / 50000 (real data).

A pystatistics backend that raises, or an R worker that fails, is recorded in
the record (``failed``) and the sweep continues: R is known to break on some of
these designs, and a backend that refuses a degenerate fit must be visible.

Usage:
  python drivers/mice/generate_categorical.py --out <run.json> --backends cpu,gpu
  python drivers/mice/generate_categorical.py --out <run.json> \
      --curated <dir>/brfss_2024.csv.gz --sizes 10000,50000
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

import study_common as sc
from dgp import impose_mcar, make_mixed

M, MAXIT, RATE = 20, 10, 0.2


def _proportions(values: np.ndarray, cats: list[int]) -> np.ndarray:
    v = np.rint(values).astype(int)
    return np.array([(v == c).mean() for c in cats]) if v.size else np.zeros(len(cats))


def fidelity(ours: dict[int, np.ndarray], r_per_col, kinds) -> dict[str, Any]:
    """Per incomplete column: Wasserstein for numeric, TV distance for categorical."""
    out: dict[str, Any] = {}
    for col, our_vals in ours.items():
        r_vals = r_per_col.get(f"x{col}")
        if r_vals is None or our_vals.size == 0 or r_vals.size == 0:
            continue
        if kinds[col] == "numeric":
            out[f"x{col}"] = {
                "kind": "numeric",
                "mean_abs_diff": abs(float(our_vals.mean()) - float(r_vals.mean())),
                "wasserstein": float(stats.wasserstein_distance(our_vals, r_vals)),
            }
        else:
            cats = sorted(set(np.rint(np.concatenate([our_vals, r_vals])).astype(int)))
            po, pr = _proportions(our_vals, cats), _proportions(r_vals, cats)
            out[f"x{col}"] = {
                "kind": kinds[col], "n_categories": len(cats),
                "tv_distance": float(0.5 * np.abs(po - pr).sum()),
                "pystat_props": po.tolist(), "r_props": pr.tolist(),
            }
    return out


def category_spread(ours: dict[int, np.ndarray], kinds) -> dict[str, Any]:
    """Imputed category proportions per categorical column (collapse check that
    does not depend on R being available)."""
    out: dict[str, Any] = {}
    for col, vals in ours.items():
        if kinds[col] == "numeric" or vals.size == 0:
            continue
        v = np.rint(vals).astype(int)
        cats, counts = np.unique(v, return_counts=True)
        out[f"x{col}"] = {"kind": kinds[col], "levels": cats.tolist(),
                          "props": (counts / v.size).tolist()}
    return out


def run_problem(miss: np.ndarray, kinds, *, backends, repeats: int,
                label: str) -> dict[str, Any]:
    """Time every backend + R on one incomplete matrix and score fidelity."""
    py: dict[str, Any] = {}
    ours: dict[str, dict[int, np.ndarray]] = {}
    for backend in backends:
        try:
            summary, sol = sc.fit_mice(miss, backend=backend, m=M, maxit=MAXIT,
                                       seed=sc.BASE_SEED, repeats=repeats,
                                       column_kinds=kinds)
        except Exception as exc:  # noqa: BLE001 - a refusing backend is recorded
            py[backend] = {"median_s": None, "failed": f"{type(exc).__name__}: {exc}"[:600]}
            continue
        py[backend] = {**sc.timing_fields(summary), "backend_name": sol.backend_name,
                       "warnings": list(sol.warnings)[:5] if sol.warnings else []}
        ours[backend] = sc.imputations_by_column(sol)

    r = sc.try_r_mice(miss, m=M, maxit=MAXIT, method="pmm", seed=sc.BASE_SEED,
                      column_kinds=kinds, dataset=label)
    r_s = r.get("elapsed_s")

    def ratio(num, den):
        return (num / den) if (num and den) else None

    cpu_s = py.get("cpu", {}).get("median_s")
    return {
        "label": label, "n": int(miss.shape[0]), "p": int(miss.shape[1]),
        "kinds": list(kinds), "m": M, "maxit": MAXIT, "seed": sc.BASE_SEED,
        "repeats": repeats, "missing_frac": float(np.isnan(miss).mean()),
        "pystatistics": py, "r_mice": sc.r_public(r),
        "speedup_over_r": {bk: ratio(r_s, py[bk].get("median_s")) for bk in backends},
        "speedup_over_cpu": {bk: ratio(cpu_s, py[bk].get("median_s"))
                             for bk in backends if bk != "cpu"},
        "fidelity_by_backend": ({bk: fidelity(imp, r["per_col"], kinds)
                                 for bk, imp in ours.items()} if "per_col" in r else {}),
        "category_spread_by_backend": {bk: category_spread(imp, kinds)
                                       for bk, imp in ours.items()},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sc.add_common_args(ap)
    ap.add_argument("--backends", default="cpu,gpu")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--sizes", default=None,
                    help="comma-separated row counts (default 2000,10000,50000; "
                         "10000,50000 with --survey)")
    ap.add_argument("--survey", default=None,
                    help="survey dataset name in the store's surveys/ namespace")
    ap.add_argument("--curated", type=Path, default=None,
                    help="curated public-data extract (<name>.csv.gz)")
    args = ap.parse_args(argv)
    if args.survey and args.curated:
        ap.error("--survey and --curated are mutually exclusive")

    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    real = bool(args.survey or args.curated)
    default_sizes = "10000,50000" if real else "2000,10000,50000"
    sizes = [int(x) for x in (args.sizes or default_sizes).split(",")]
    study = "categorical_survey" if real else "categorical_synthetic"
    config: dict[str, Any] = {"sizes": sizes, "m": M, "maxit": MAXIT,
                              "seed": sc.BASE_SEED, "repeats": args.repeats,
                              "backends": backends}

    if real:
        if args.curated:
            from public_survey import load_curated
            prob = load_curated(args.curated)
            config["extract_csv_sha256"] = prob.csv_sha256
        else:
            from survey_mixed import build_survey_problem_mixed, survey_path
            prob = build_survey_problem_mixed(survey_path(args.survey))
        dataset = prob.dataset_name if args.curated else args.survey
        config.update({"dataset": dataset, "curated_shape": list(prob.X.shape),
                       "column_names": prob.column_names,
                       "column_kinds": list(prob.column_kinds),
                       "missingness": "survey item nonresponse (not imposed)",
                       "subsample": "seeded row subsample (seed), sorted indices"})
        print(f"{dataset}: shape={prob.X.shape} "
              f"kinds={sorted(set(prob.column_kinds))}", flush=True)
    else:
        config.update({"dataset": "synthetic", "rate": RATE,
                       "dgp": "make_mixed(seed) + impose_mcar(seed+1)"})

    records: list[dict[str, Any]] = []
    for n in sizes:
        if real:
            sub = sc.subsample_rows(prob.X, n, sc.BASE_SEED)
            miss = sub[~np.isnan(sub).all(axis=1)]      # guard stray all-missing rows
            kinds, label = prob.column_kinds, f"survey:{dataset}"
        else:
            mixed = make_mixed(n, seed=sc.BASE_SEED)
            miss = impose_mcar(mixed.matrix, rate=RATE, seed=sc.BASE_SEED + 1)
            kinds, label = mixed.column_kinds, "synthetic_mixed"
        print(f"{label} n={miss.shape[0]} p={miss.shape[1]} ...", flush=True)
        rec = run_problem(miss, kinds, backends=backends, repeats=args.repeats,
                          label=label)
        records.append(rec)
        print(f"  R={rec['r_mice'].get('elapsed_s') or rec['r_mice'].get('failed', '')[:80]} "
              + " ".join(f"{bk}={rec['pystatistics'][bk].get('median_s')}"
                         for bk in backends), flush=True)
        sc.write_study(args.out, study=study, config=config, records=records,
                       backends=backends, host=args.host,
                       allow_editable=args.allow_editable)
    print(f"wrote {args.out} ({len(records)} records)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
