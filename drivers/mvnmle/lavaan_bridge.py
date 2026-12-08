"""Call ``se_lavaan.R`` on in-memory datasets and return its JSON.

One job: serialize ``{name: (names, X)}`` (NaN -> null), run the lavaan script
under ``Rscript``, and return the parsed result. Fails loud on a non-zero exit
or a missing output (Rule 1); never substitutes a partial result.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

_SCRIPT = Path(__file__).resolve().parent / "se_lavaan.R"


def _rows(X: np.ndarray) -> list[list[float | None]]:
    return [[None if np.isnan(v) else float(v) for v in row] for row in X]


def run_lavaan(datasets: dict[str, tuple[list[str], np.ndarray]], *,
               observed_information: str = "h1",
               timeout_s: float = 3600.0) -> dict:
    """Fit every dataset with lavaan; return ``{name: result, 'meta': ...}``."""
    if observed_information not in ("h1", "hessian"):
        raise ValueError(f"observed_information must be 'h1' or 'hessian', got {observed_information!r}")
    payload = {"observed_information": observed_information,
               "datasets": {k: {"names": list(n), "data": _rows(X)}
                            for k, (n, X) in datasets.items()}}
    with tempfile.TemporaryDirectory() as td:
        inp, out = Path(td) / "in.json", Path(td) / "out.json"
        inp.write_text(json.dumps(payload))
        proc = subprocess.run(["Rscript", str(_SCRIPT), str(inp), str(out)],
                              capture_output=True, text=True, timeout=timeout_s)
        if proc.returncode != 0 or not out.is_file():
            raise RuntimeError(f"se_lavaan.R failed (rc={proc.returncode}):\n"
                               f"{proc.stdout}\n{proc.stderr}")
        return json.loads(out.read_text())


def r_versions() -> dict[str, str]:
    """Return the R and lavaan versions that ``run_lavaan`` uses."""
    proc = subprocess.run(
        ["Rscript", "-e", 'cat(R.version.string, "\\n", as.character(packageVersion("lavaan")))'],
        capture_output=True, text=True, check=True)
    r, lav = [s.strip() for s in proc.stdout.split("\n")]
    return {"r": r, "lavaan": lav}
