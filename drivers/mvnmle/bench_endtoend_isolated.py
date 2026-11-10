"""Run ``bench_endtoend.py`` one (dataset, p) cell per process and merge.

One job: process isolation for the end-to-end sweep. ``bench_endtoend.py`` fits
every cell of its grid inside one interpreter, so a later cell inherits the
allocator and device state the earlier cells left behind. This wrapper launches
a fresh interpreter per cell (same arguments, a one-cell grid) and concatenates
the per-cell record files into ``<tag>.json`` in the same directory, in grid
order. It computes nothing itself: every record is written by
``bench_endtoend.py``.

A cell whose subprocess exits non-zero, or leaves no record file, aborts the
sweep — a partial merged file would look like a complete one.

Usage:  python bench_endtoend_isolated.py TAG SURVEYS PS [reps] [max_iter] [backend] [warmup]
        e.g.  python bench_endtoend_isolated.py mps_endtoend simw,simg 50,100 2 500
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE.parent / "_shared")]
from store_io import store_root  # noqa: E402

# Must match bench_endtoend.py's output directory.
_OUTDIR = store_root().parent / "results"


def main() -> int:
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    tag, surveys, ps, rest = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    records = []
    for survey in surveys.split(","):
        for p in ps.split(","):
            cell_tag = f"{tag}__{survey}_p{p}"
            cell_out = _OUTDIR / f"{cell_tag}.json"
            cell_out.unlink(missing_ok=True)
            cmd = [sys.executable, str(_HERE / "bench_endtoend.py"),
                   cell_tag, survey, p, *rest]
            rc = subprocess.run(cmd).returncode
            if rc != 0:
                raise SystemExit(f"cell {survey} p={p} exited with status {rc}")
            if not cell_out.is_file():
                raise SystemExit(f"cell {survey} p={p} wrote no record file")
            cell = json.loads(cell_out.read_text())["records"]
            if len(cell) != 1:
                raise SystemExit(
                    f"cell {survey} p={p}: expected 1 record, got {len(cell)}")
            records += cell
            cell_out.unlink()
    out = _OUTDIR / f"{tag}.json"
    out.write_text(json.dumps({"records": records}, indent=2, default=str))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
