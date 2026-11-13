#!/usr/bin/env python3
"""One MIDASpy leg: impute a saved incomplete matrix, timed end to end.

MIDASpy 1.2.3 needs a 2022-era stack (Python 3.11, TensorFlow 2.15 +
tensorflow-addons 0.23, numpy 1.23, pandas 2.2) that cannot share an
environment with current pystatistics. So this worker is deliberately
standalone: it imports nothing from the harness and runs under the MIDASpy
environment's interpreter, one leg per process (TensorFlow fixes device
visibility at process init; ``CUDA_VISIBLE_DEVICES=-1`` selects the CPU leg).
``generate_vs_midas.py`` builds the matrix, saves it, and spawns this file.

The package is benchmarked in its supported configuration, at its documented
defaults ([256, 256] layers, input_drop 0.75), rather than patched. MIDAS has
no ordinal likelihood, so ordered columns are softmax groups like unordered
ones. Timing covers one-hot conversion, model build, training and drawing the
``m`` samples.

Besides the wall-clock the leg records a data-only sanity check: per
categorical/binary column, the total-variation distance between the marginal
of the imputed cells and the observed marginal, and the non-finite fraction of
the output. A speed number for degenerate output would not be a result.

Prints one line ``MIDAS_RESULT:<json>`` on success.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import numpy as np

RESULT_TAG = "MIDAS_RESULT:"


def to_frame(X: np.ndarray, kinds):
    """Matrix -> (DataFrame, categorical names, binary names).

    Numeric and binary columns stay numeric; ordered and unordered categorical
    columns become string labels (``L<code>``) for one-hot conversion, with
    missing cells left as NaN.
    """
    import pandas as pd

    cols: dict[str, Any] = {}
    cat_names: list[str] = []
    bin_names: list[str] = []
    for j, kind in enumerate(kinds):
        name = f"{kind[:3]}{j}"
        col = X[:, j].astype(float)
        if kind in ("ordered", "categorical"):
            lab = np.full(col.shape, np.nan, dtype=object)
            ok = np.isfinite(col)
            lab[ok] = np.char.add("L", col[ok].astype(int).astype(str))
            cols[name] = lab
            cat_names.append(name)
        else:
            cols[name] = col
            if kind == "binary":
                bin_names.append(name)
    return pd.DataFrame(cols), cat_names, bin_names


def marginal_gaps(frame, imputed, cat_names, bin_names, cat_lists) -> dict[str, float]:
    """Per-column TV distance: imputed-cell marginal vs observed marginal.

    ``imputed`` is one completed dataset in MIDASpy's output layout: binary
    columns as probabilities/values under their own name, each categorical
    column as one column per one-hot level (names listed in ``cat_lists``).
    Columns with no missing or no observed cells are skipped.
    """
    import pandas as pd

    gaps: dict[str, float] = {}
    for name in bin_names:
        obs = frame[name].dropna()
        miss = frame[name].isna()
        if not miss.any() or obs.empty:
            continue
        imp = imputed[name][miss]
        gaps[name] = abs(float((imp > 0.5).mean()) - float((obs > 0.5).mean()))
    for name, onehot in zip(cat_names, cat_lists):
        raw = frame[name]
        miss = raw.isna()
        obs = raw.dropna()
        if not miss.any() or obs.empty:
            continue
        block = imputed[list(onehot)].to_numpy()[miss.to_numpy()]
        levels = [c.split("_")[-1] for c in onehot]
        imp = pd.Series(np.asarray(levels)[block.argmax(axis=1)])
        p_obs = obs.value_counts(normalize=True)
        p_imp = imp.value_counts(normalize=True)
        union = p_obs.index.union(p_imp.index)
        gaps[name] = float(0.5 * sum(
            abs(p_obs.get(k, 0.0) - p_imp.get(k, 0.0)) for k in union))
    return gaps


def run_leg(X: np.ndarray, kinds, *, batch: int, epochs: int, m: int,
            seed: int) -> dict[str, Any]:
    """Impute ``X`` with MIDASpy in this process; return timing + sanity checks."""
    import importlib.metadata as ilmd

    import pandas as pd
    import tensorflow as tf
    import MIDASpy as md

    frame, cat_names, bin_names = to_frame(X, kinds)

    t0 = time.perf_counter()
    if cat_names:
        conv, cat_lists = md.cat_conv(frame[cat_names])
        flat = pd.concat([frame.drop(columns=cat_names), conv], axis=1)
    else:
        cat_lists, flat = [], frame
    imp = md.Midas(layer_structure=[256, 256], vae_layer=False, seed=seed,
                   input_drop=0.75, train_batch=batch)
    imp.build_model(flat, binary_columns=bin_names, softmax_columns=cat_lists)
    imp.train_model(training_epochs=epochs)
    outs = imp.generate_samples(m=m).output_list
    elapsed = time.perf_counter() - t0

    vals = outs[0].to_numpy(dtype=float, na_value=np.nan)
    gaps = marginal_gaps(frame, outs[0], cat_names, bin_names, cat_lists)
    return {
        "elapsed_s": elapsed,
        "n": int(flat.shape[0]),
        "p_onehot": int(flat.shape[1]),
        "nonfinite_frac": float(np.mean(~np.isfinite(vals))),
        "marginal_tv_gaps": gaps,
        "max_marginal_tv": max(gaps.values()) if gaps else None,
        "gpu_visible": bool(tf.config.list_physical_devices("GPU")),
        "versions": {"MIDASpy": ilmd.version("MIDASpy"),
                     "tensorflow": tf.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, help=".npy incomplete matrix (NaN = missing)")
    ap.add_argument("--kinds", required=True, help="JSON list of column kinds")
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--m", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args(argv)

    res = run_leg(np.load(args.data), json.loads(args.kinds), batch=args.batch,
                  epochs=args.epochs, m=args.m, seed=args.seed)
    print(RESULT_TAG + json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
