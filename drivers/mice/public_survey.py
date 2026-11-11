"""Load a curated public-data extract as a mixed-type MICE problem.

One job: read ``<name>.csv.gz`` + ``<name>.meta.json`` (written by
``build_public_surveys.py``) and return the matrix MICE imputes: NaN for a
missing cell, categorical columns as integer codes ``0..K-1``, numeric columns
standardized over their observed values (the same convention the survey
curation in ``survey_mixed`` uses). The column set is the extract's — nothing
is selected or dropped here, so the problem is fixed by the file.

The CSV text is checked against the SHA-256 recorded in the sidecar; an edited
or truncated extract is refused rather than benchmarked.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

KINDS = ("numeric", "binary", "categorical", "ordered")


@dataclass(frozen=True)
class CuratedProblem:
    """A fixed mixed-type MICE problem read from a curated extract."""

    dataset_name: str
    X: NDArray[np.float64]            # NaN = missing; categoricals coded 0..K-1
    column_kinds: tuple[str, ...]
    column_names: list[str]
    overall_missing_frac: float
    csv_sha256: str


def load_curated(csv_gz: str | Path, *, standardize_numeric: bool = True) -> CuratedProblem:
    """Read a curated extract and its sidecar.

    Raises
    ------
    FileNotFoundError
        If the extract or its ``.meta.json`` sidecar is absent.
    ValueError
        If the CSV text does not match the sidecar's SHA-256, its header or shape
        disagrees with the sidecar, or a categorical column holds a value that
        is not one of its level codes.
    """
    csv_gz = Path(csv_gz)
    meta_path = csv_gz.with_name(csv_gz.name.replace(".csv.gz", ".meta.json"))
    for p in (csv_gz, meta_path):
        if not p.is_file():
            raise FileNotFoundError(f"curated extract file not found: {p}")
    meta = json.loads(meta_path.read_text())
    with gzip.open(csv_gz, "rb") as f:
        text = f.read()
    digest = hashlib.sha256(text).hexdigest()
    if digest != meta["csv_sha256"]:
        raise ValueError(f"{csv_gz.name}: sha256 {digest} != sidecar {meta['csv_sha256']}")

    names = [c["name"] for c in meta["columns"]]
    kinds = tuple(c["kind"] for c in meta["columns"])
    if any(k not in KINDS for k in kinds):
        raise ValueError(f"{meta_path.name}: unknown column kind in {kinds}")
    header = text.split(b"\n", 1)[0].decode().split(",")
    if header != names:
        raise ValueError(f"{csv_gz.name}: header {header} != sidecar columns {names}")
    X = np.genfromtxt(io.BytesIO(text), delimiter=",", skip_header=1, dtype=np.float64)
    if X.shape != (meta["n_rows"], meta["n_cols"]):
        raise ValueError(f"{csv_gz.name}: shape {X.shape} != sidecar "
                         f"({meta['n_rows']}, {meta['n_cols']})")

    for j, col in enumerate(meta["columns"]):
        obs = X[~np.isnan(X[:, j]), j]
        if kinds[j] == "numeric":
            if standardize_numeric:
                X[:, j] = (X[:, j] - obs.mean()) / (obs.std(ddof=1) + 1e-12)
        else:
            k = len(col["levels"])
            if not np.isin(obs, np.arange(k)).all():
                raise ValueError(f"{csv_gz.name}: column {col['name']} has codes "
                                 f"outside 0..{k - 1}")
    return CuratedProblem(dataset_name=meta["name"], X=X, column_kinds=kinds,
                          column_names=names,
                          overall_missing_frac=float(np.isnan(X).mean()),
                          csv_sha256=digest)
