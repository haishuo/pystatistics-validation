#!/usr/bin/env python3
"""Due-diligence comparison: the deep-learning multiple imputer MIDASpy on the
same cells as ``generate_vs_miceforest.py``.

MIDASpy (denoising-autoencoder multiple imputation, TensorFlow) is the only
other GPU-capable *multiple* imputation package on PyPI besides miceforest, so
this row completes the comparison set. It is not chained equations: MIDAS
trains one network and draws all ``m`` samples from it, so its training cost
amortizes across imputations. Each leg is timed end to end.

Only the MIDAS legs are measured here. The pystatistics (and miceforest)
numbers for the same cells are in the ``vs_miceforest`` run files: this script
builds each incomplete matrix exactly as ``generate_vs_miceforest.py`` does
(same generator, seeds, sizes, subsampling and all-missing-row guard), so rows
join by (dataset, n).

MIDASpy needs its own 2022-era environment (see ``run_midas_leg.py``). This
orchestrator therefore runs under the pystatistics environment, saves each
matrix to a scratch ``.npy``, and spawns ``run_midas_leg.py`` under
``--midas-python``, one subprocess per leg with a fresh working directory
(MIDAS checkpoints to ``tmp/`` relative to the cwd).

Legs per cell: {gpu, cpu} x {train_batch 16 (the package default), 8192 (large
batch, the configuration most favourable to the GPU)}. Default-batch legs are
skipped above ``--default-batch-max`` rows, where the step count (n/16 per
epoch) is impractical; the skip is recorded. A failed leg is recorded, not
raised. Run on an idle machine.

Usage:
  python drivers/mice/generate_vs_midas.py --out <run.json> \
      --midas-python <midas-env>/bin/python --curated <dir>/brfss_2024.csv.gz
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

import study_common as sc
from dgp import impose_mcar, make_mixed
from run_midas_leg import RESULT_TAG

_LEG_TIMEOUT_S = 5400
_WORKER = Path(__file__).resolve().parent / "run_midas_leg.py"
DEVICES = ("gpu", "cpu")
BATCHES = (16, 8192)


def nvidia_lib_path(midas_python: str) -> str:
    """The ``nvidia/*/lib`` directories of the MIDAS environment, colon-joined.

    TensorFlow 2.15 does not discover the pip-installed CUDA libraries on its
    own; they must be on ``LD_LIBRARY_PATH``. Empty string if there are none.
    """
    out = subprocess.run(
        [midas_python, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        capture_output=True, text=True, check=True)
    site = out.stdout.strip()
    return ":".join(sorted(glob.glob(os.path.join(site, "nvidia", "*", "lib"))))


def spawn_leg(midas_python: str, data_path: str, kinds, *, device: str, batch: int,
              epochs: int, m: int, lib_path: str) -> dict[str, Any]:
    """Run one leg in its own process; return its result or a recorded failure."""
    env = dict(os.environ)
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    if lib_path:
        env["LD_LIBRARY_PATH"] = lib_path + (
            ":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    cmd = [midas_python, str(_WORKER), "--data", data_path,
           "--kinds", json.dumps(list(kinds)), "--batch", str(batch),
           "--epochs", str(epochs), "--m", str(m), "--seed", str(sc.BASE_SEED)]
    with tempfile.TemporaryDirectory(prefix="midas_leg_") as workdir:
        try:
            out = subprocess.run(cmd, env=env, cwd=workdir, capture_output=True,
                                 text=True, timeout=_LEG_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            return {"elapsed_s": None, "failed": f"timeout>{_LEG_TIMEOUT_S}s"}
    for line in out.stdout.splitlines():
        if line.startswith(RESULT_TAG):
            return json.loads(line[len(RESULT_TAG):])
    tail = (out.stderr or out.stdout).strip().splitlines()[-1:]
    return {"elapsed_s": None,
            "failed": f"rc={out.returncode}: {tail[0][:300] if tail else 'no output'}"}


def summarize(rec: dict[str, Any]) -> dict[str, Any]:
    """Best completed leg of a cell: its key, wall-clock and worst marginal TV."""
    done = {k: v for k, v in rec.items()
            if k.startswith("midas_") and isinstance(v, dict) and v.get("elapsed_s")}
    if not done:
        return {"midas_best_leg": None, "midas_best_s": None,
                "midas_best_max_marginal_tv": None}
    best = min(done, key=lambda k: done[k]["elapsed_s"])
    return {"midas_best_leg": best, "midas_best_s": done[best]["elapsed_s"],
            "midas_best_max_marginal_tv": done[best].get("max_marginal_tv")}


def bench_cell(label: str, X: np.ndarray, kinds, args, lib_path: str,
               versions: dict[str, Any]) -> dict[str, Any]:
    n = int(X.shape[0])
    print(f"  [{label}] n={n} p={X.shape[1]} ...", flush=True)
    rec: dict[str, Any] = {"label": label, "n": n, "p": int(X.shape[1]),
                           "m": args.m, "epochs": args.epochs,
                           "layer_structure": [256, 256], "seed": sc.BASE_SEED}
    with tempfile.TemporaryDirectory(prefix="midas_cell_") as tmp:
        data_path = os.path.join(tmp, "X.npy")
        np.save(data_path, np.asarray(X, dtype=np.float64))
        for device in DEVICES:
            for batch in BATCHES:
                key = f"midas_{device}_b{batch}"
                if batch == 16 and n > args.default_batch_max:
                    rec[key] = {"elapsed_s": None, "device": device, "train_batch": batch,
                                "skipped": "default batch impractical at scale"}
                    continue
                leg = spawn_leg(args.midas_python, data_path, kinds, device=device,
                                batch=batch, epochs=args.epochs, m=args.m,
                                lib_path=lib_path)
                versions.update(leg.pop("versions", {}))
                leg["device"], leg["train_batch"] = device, batch
                rec[key] = leg
    rec.update(summarize(rec))
    print(f"    best={rec['midas_best_s']} ({rec['midas_best_leg']}) | " + " | ".join(
        f"{k}={v.get('elapsed_s') or v.get('failed') or v.get('skipped')}"
        for k, v in rec.items() if k.startswith("midas_") and isinstance(v, dict)),
        flush=True)
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sc.add_common_args(ap)
    ap.add_argument("--midas-python", required=True,
                    help="interpreter of the environment that has MIDASpy")
    ap.add_argument("--sizes", default="50000,100000,250000,500000,1000000")
    ap.add_argument("--curated", type=Path, default=None,
                    help="curated public-data extract (<name>.csv.gz)")
    ap.add_argument("--survey-sizes", default="100000,250000,0",
                    help="row counts for the real-data rows; 0 = every row")
    ap.add_argument("--m", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--rate", type=float, default=0.2)
    ap.add_argument("--default-batch-max", type=int, default=100_000)
    args = ap.parse_args(argv)

    sizes = [int(x) for x in args.sizes.split(",") if x]
    survey_sizes = [int(x) for x in args.survey_sizes.split(",") if x]
    config = {"sizes": sizes, "curated": args.curated.name if args.curated else None,
              "survey_sizes": survey_sizes, "m": args.m, "epochs": args.epochs,
              "layer_structure": [256, 256], "input_drop": 0.75,
              "train_batches": list(BATCHES), "default_batch_max": args.default_batch_max,
              "rate": args.rate, "seed": sc.BASE_SEED,
              "dgp": "make_mixed(seed) + impose_mcar(seed+1)",
              "cells": "identical to generate_vs_miceforest.py",
              "pystatistics_role": "not timed here; comparators are the vs_miceforest runs"}
    lib_path = nvidia_lib_path(args.midas_python)
    versions: dict[str, Any] = {}
    records: list[dict[str, Any]] = []

    def checkpoint():
        sc.write_study(args.out, study="vs_midas", config=config, records=records,
                       backends=["cpu", "gpu"], host=args.host,
                       allow_editable=args.allow_editable,
                       extra_env={"midas_env": dict(versions)})

    for n in sizes:
        d = make_mixed(n, seed=sc.BASE_SEED)
        X = impose_mcar(d.matrix, rate=args.rate, seed=sc.BASE_SEED + 1)
        records.append({"dataset": "synthetic",
                        **bench_cell("synthetic", X, d.column_kinds, args, lib_path,
                                     versions)})
        checkpoint()

    if args.curated:
        from public_survey import load_curated
        prob = load_curated(args.curated)
        config["extract_csv_sha256"] = prob.csv_sha256
        for n in survey_sizes:
            X = sc.subsample_rows(prob.X, n or prob.X.shape[0], sc.BASE_SEED)
            X = X[~np.isnan(X).all(axis=1)]
            records.append({"dataset": prob.dataset_name,
                            **bench_cell(f"survey:{prob.dataset_name}", X,
                                         prob.column_kinds, args, lib_path, versions)})
            checkpoint()

    print(f"wrote {args.out} ({len(records)} records)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
