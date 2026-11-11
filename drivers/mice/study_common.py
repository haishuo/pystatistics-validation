"""Shared plumbing for the mice study generators (``generate_*.py``).

Three jobs every study needs done the same way, so the studies differ only in
their design and reductions:

  * :func:`fit_mice` — fit + time ``pystatistics.mice.mice`` under the shared
    device-aware protocol and hand back BOTH the timing summary and the fitted
    solution (``run_pystatistics.run_mice_record`` keeps only the record; the
    fidelity/validity studies need the imputations).
  * :func:`try_r_mice` — run the R ``mice`` reference; an R failure is returned
    as data (``{"failed": ...}``), because R breaking on a problem is itself a
    result several studies report.
  * :func:`write_study` — stamp the run with the env manifest (pystatistics
    version read from the IMPORTED module, PyPI-only unless explicitly allowed)
    and write a ``validation-run/v1`` file.

``BASE_SEED`` is the seed the gpu-mice paper's studies have always used; the
designs here are the paper's, unchanged.
"""

from __future__ import annotations

import os
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE), str(_HERE.parent / "_shared")]

from artifact_guard import write_run            # noqa: E402
from run_r_mice import run_r_mice_record         # noqa: E402

from pystatsval import device, serialize         # noqa: E402
from pystatsval.measure import measure           # noqa: E402

BASE_SEED = 20260617


def is_gpu(backend: str) -> bool:
    """True for any accelerator backend label ('gpu', 'gpu_fp64')."""
    return backend.startswith("gpu")


def resolve_device(backends) -> str:
    """The env device label for a run: the accelerator present if any backend
    uses one, else 'cpu'."""
    if not any(is_gpu(b) for b in backends):
        return "cpu"
    import torch
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps and mps.is_available():
        return "mps"
    raise RuntimeError(
        f"backends {list(backends)} request an accelerator but neither CUDA nor "
        "MPS is available on this host")


def fit_mice(data: np.ndarray, *, backend: str, m: int, maxit: int, seed: int,
             method: str = "pmm", repeats: int = 1, warmup: int | None = None,
             capture_memory: bool = True,
             column_kinds=None) -> tuple[dict[str, Any], Any]:
    """Fit + time ``mice()``; return ``(timing summary, MICESolution)``.

    ``warmup=None`` means the protocol default: one untimed call on an
    accelerator backend (kernel compilation), none on the CPU. For mixed-type
    data pass ``column_kinds``; the ``MICEDesign`` (``method='auto'``) is built
    outside the timed region. Exceptions propagate — the caller decides whether
    a failure is fatal or a recorded outcome.
    """
    from pystatistics.mice import mice
    from pystatistics.mice.design import MICEDesign

    design = (MICEDesign.from_array(data, method="auto",
                                    column_kinds=list(column_kinds))
              if column_kinds is not None else None)

    def _call():
        if design is not None:
            return mice(design, n_imputations=m, max_iter=maxit, seed=seed,
                        backend=backend)
        return mice(data, n_imputations=m, max_iter=maxit, seed=seed,
                    backend=backend, method=method)

    if warmup is None:
        warmup = 1 if is_gpu(backend) else 0
    summary, sol = measure(_call, device="gpu" if is_gpu(backend) else "cpu",
                           repeats=repeats, warmup=warmup,
                           capture_memory=capture_memory)
    return summary, sol


def timing_fields(summary: dict[str, Any]) -> dict[str, Any]:
    """The timing/memory fields a study record keeps from a measure() summary."""
    return {"median_s": summary["median_s"], "min_s": summary["min_s"],
            "max_s": summary["max_s"], "times_s": summary["times_s"],
            "peak_mem_bytes": summary.get("peak_mem_bytes")}


def try_r_mice(data: np.ndarray, *, m: int, maxit: int, method: str, seed: int,
               column_kinds=None, dataset: str = "r") -> dict[str, Any]:
    """Run R ``mice`` on ``data``. Returns ``{"version", "r_version",
    "elapsed_s", "per_col"}`` on success or ``{"failed": message}`` if the R
    worker exits non-zero (R instability is a recorded outcome, not a crash)."""
    try:
        rec, per_col = run_r_mice_record(
            data, dataset=dataset, m=m, maxit=maxit, method=method, seed=seed,
            column_kinds=column_kinds)
    except RuntimeError as exc:
        return {"failed": str(exc)[-600:]}
    return {"version": rec.get("r_version"), "r_version": rec.get("r_lang_version"),
            "blas_threads": rec.get("r_blas_threads"),
            "elapsed_s": rec["wall_median_s"], "per_col": per_col}


def r_public(r: dict[str, Any]) -> dict[str, Any]:
    """The serializable part of a :func:`try_r_mice` result (drops raw values)."""
    return {k: v for k, v in r.items() if k != "per_col"}


def imputations_by_column(sol) -> dict[int, np.ndarray]:
    """Flattened imputed values per incomplete column."""
    return {c: np.asarray(sol.imputations(c), float).ravel()
            for c in sol.incomplete_columns}


def subsample_rows(X: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Seeded row subsample (sorted indices); the full matrix if ``n >= rows``."""
    if n >= X.shape[0]:
        return X
    idx = np.sort(np.random.default_rng(seed).choice(X.shape[0], n, replace=False))
    return X[idx]


def write_study(out: str | Path, *, study: str, config: dict[str, Any],
                records: list[dict[str, Any]], backends,
                host: str | None = None, allow_editable: bool = False,
                extra_env: dict[str, Any] | None = None) -> Path:
    """Write ``records`` as a ``validation-run/v1`` file with a full env manifest.

    Refuses a non-PyPI pystatistics unless ``allow_editable`` (smoke tests only).
    """
    extra: dict[str, Any] = {"node": platform.node(),
                             "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset")}
    try:
        import torch
        extra["torch_threads"] = torch.get_num_threads()
    except ImportError:
        pass
    if extra_env:
        extra.update(extra_env)
    env = device.env_manifest(device=resolve_device(backends), host=host, extra=extra)
    if not allow_editable:
        device.require_pypi(env)
    run = serialize.build_run(env=env, config={"study": study, **config},
                              records=records)
    return write_run(out, run)


def add_common_args(ap) -> None:
    """CLI arguments every study generator shares."""
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--host", default=None, help="logical host id for the env block")
    ap.add_argument("--allow-editable", action="store_true",
                    help="permit a non-PyPI install (smoke tests only)")
