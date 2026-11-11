"""Curate a mixed-type MICE problem (numeric + categorical) from a survey file.

One job: turn a compiled survey HDF5 file from the central dataset store into a
deterministic mixed-type matrix MICE can impute — up to ``per_type`` columns of
each kind (continuous, ordinal, binary, nominal), categorical codes remapped to
``0..K-1``, numeric columns standardized. The missingness is the survey's own
item nonresponse; nothing is imposed.

Ported unchanged from the gpu-mice paper's legacy harness (``survey_io.py``) so
the canonical generator curates the SAME problem the paper has always reported.
The column selection uses a stable sort, so one file yields one problem on any
host. Coverage statistics and masking reuse ``_shared/survey_io`` / ``curate``.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE.parent / "_shared")]

from curate import drop_empty_rows, to_nan_matrix    # noqa: E402
from store_io import SURVEY_NAMESPACE, store_h5_path  # noqa: E402
from survey_io import survey_column_stats             # noqa: E402

_VALUES = "/data/values"
_MISSING = "/data/missing_state"

# Survey data_type -> MICE column kind.
_TYPE_TO_KIND = {
    "continuous": "numeric", "ordinal": "ordered",
    "binary": "binary", "nominal": "categorical",
}


@dataclass(frozen=True)
class MixedSurveyProblem:
    """A curated mixed-type MICE problem drawn from one survey file."""

    dataset_name: str
    X: NDArray[np.float64]            # categorical columns hold int codes (0..K-1)
    column_kinds: tuple[str, ...]     # numeric/binary/categorical/ordered per column
    column_names: list[str]
    overall_missing_frac: float


def survey_path(name: str) -> Path:
    """Path of ``surveys/<name>.h5`` in the central store (fails loud if absent)."""
    return store_h5_path(name, SURVEY_NAMESPACE)


def build_survey_problem_mixed(
    path: str | Path,
    *,
    per_type: int = 4,
    min_asked_frac: float = 0.30,
    min_observed_among_asked: float = 0.50,
    observed_frac_band: tuple[float, float] = (0.50, 0.95),
    max_levels: int = 7,
    standardize_numeric: bool = True,
) -> MixedSurveyProblem:
    """Curate a mixed-type problem: up to ``per_type`` columns of each kind.

    Categorical columns are kept only if they have 2..``max_levels`` observed
    integer levels, and their codes are remapped to ``0..K-1``. Numeric columns
    are optionally standardized; categorical codes are not.

    Raises
    ------
    ValueError
        If fewer than two eligible columns survive the coverage screen.
    """
    import h5py

    path = Path(path)
    stats, data_types, names = survey_column_stats(path)
    coverage_ok = (
        (stats.observed_among_asked >= min_observed_among_asked)
        & (stats.asked_frac >= min_asked_frac)
        & (stats.observed_frac >= observed_frac_band[0])
        & (stats.observed_frac <= observed_frac_band[1])
    )
    types = np.asarray(data_types).astype(str)

    chosen: list[int] = []
    kinds: list[str] = []
    for stype, kind in _TYPE_TO_KIND.items():
        cand = np.flatnonzero(coverage_ok & (types == stype))
        # Stable sort: tied coverage scores break by ascending column index, so
        # the curated problem is host/numpy-version independent.
        cand = cand[np.argsort(-stats.observed_among_asked[cand], kind="stable")]
        chosen += list(cand[:per_type])
        kinds += [kind] * int(min(per_type, cand.size))
    if len(chosen) < 2:
        raise ValueError(f"{path.name}: too few eligible mixed columns ({len(chosen)})")

    order = np.argsort(chosen)
    sel = np.asarray(chosen)[order]
    kinds = [kinds[i] for i in order]
    with h5py.File(path, "r") as f:
        values = f[_VALUES][:, list(sel)]
        mask = f[_MISSING][:, list(sel)]
        meta = f["/metadata"].attrs if "/metadata" in f else {}
        dataset_name = str(meta.get("dataset_name", path.stem))
    X = to_nan_matrix(values, mask)

    keep_cols, keep_kinds, keep_names = [], [], []
    for j, kind in enumerate(kinds):
        col = X[:, j]
        if kind == "numeric":
            keep_cols.append(col); keep_kinds.append(kind)
            keep_names.append(names[sel[j]])
            continue
        obs = col[~np.isnan(col)]
        levels = np.unique(np.rint(obs).astype(int))
        if not (2 <= levels.size <= max_levels):
            continue                      # skip messy categorical columns
        if kind == "binary" and levels.size != 2:
            continue
        new = col.copy()
        for i, v in enumerate(levels):
            new[np.rint(col) == int(v)] = i
        keep_cols.append(new); keep_kinds.append(kind)
        keep_names.append(names[sel[j]])

    Xm = np.column_stack(keep_cols)
    Xm = drop_empty_rows(Xm, min_observed=2)
    if standardize_numeric:
        for j, kind in enumerate(keep_kinds):
            if kind == "numeric":
                c = Xm[:, j]
                obs = c[~np.isnan(c)]
                Xm[:, j] = (c - obs.mean()) / (obs.std(ddof=1) + 1e-12)
    return MixedSurveyProblem(
        dataset_name=dataset_name, X=Xm.astype(np.float64),
        column_kinds=tuple(keep_kinds), column_names=keep_names,
        overall_missing_frac=float(np.isnan(Xm).mean()),
    )
