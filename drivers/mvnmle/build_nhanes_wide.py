"""Build ``nhanes_wide``: a wide continuous NHANES laboratory panel (2011-2018).

One job: download the pinned CDC public-use files, curate one numeric table of
adults (age >= 20) from the four continuous NHANES cycles 2011-2012 to
2017-2018, and write it as a survey-store ``.h5`` (plus a CSV and a JSON
provenance record). It is the wide real-data problem for the mvnmle evidence:
the narrow ``nhanes_cardio`` extract (p = 11) is too small for the GPU path to
matter.

Where the missingness comes from (all of it is by design or by attendance,
none of it is item non-response in the usual sense):

* **Subsamples.** Fasting glucose and insulin are measured on the morning
  fasting subsample; urine metals, urinary arsenic species and urine iodine on
  the one-third subsample A; the PFAS panel on a one-third subsample (A in
  2011-2012, B from 2013).
* **Cycles.** Insulin is not published for 2011-2012 in a separate file (it is
  read from ``GLU_G``); ferritin and high-sensitivity CRP are measured only
  from 2015-2016.
* **Attendance.** Interviewed respondents who did not attend the mobile
  examination have only their interview variables.

Curation rules, fixed before looking at any fit:

1. **No derived columns.** A quantity computed from other kept columns plants
   an exact or near-exact linear dependence (the reason ``nhanes_cardio`` drops
   LDL). Dropped here: globulin (total protein - albumin), osmolality (a linear
   combination of sodium, glucose and urea nitrogen), haematocrit, MCH and MCHC
   (functions of RBC, haemoglobin and MCV, linear after the log transform),
   absolute white-cell counts (percent x WBC), basophil percent (the five
   differential percents sum to 100), LDL (Friedewald/Martin/NIH equations),
   the 25OHD2/25OHD3 components (they sum to the kept total), SI-unit duplicates
   (exact rescalings) and the second assay of total cholesterol and of glucose
   in the biochemistry panel's sister files where one is kept.
2. **Log scale for concentrations.** Right-skewed concentrations (enzymes,
   metals, PFAS, cotinine, CRP, ...) are natural-log transformed, as is usual for
   these analytes. A logged column must be strictly positive where observed;
   the build refuses otherwise.
3. **Detection screen.** NHANES fills a result below the limit of detection
   with LOD/sqrt(2), a constant per analyte and cycle. An analyte whose observed
   values sit at that floor in more than ``MAX_FLOOR_FRAC`` of cases carries
   little information and a large point mass; it is dropped. The screen is
   reported in the provenance JSON.
4. **Implausible zeros.** A diastolic reading of 0 mm Hg is the device's
   "no reading" code and is treated as missing.

Usage::

    python build_nhanes_wide.py CACHE_DIR OUT_DIR [--ingestion-date YYYY-MM-DD]

``CACHE_DIR`` holds (or receives) the downloads; each is verified against the
pin below and the SAS transport header. ``OUT_DIR`` receives
``nhanes_wide.csv``, ``nhanes_wide.json`` and, when ``DATASETS_ROOT`` contains
``dataset_writer.py``, ``nhanes_wide.h5``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

NAME = "nhanes_wide"
ADULT_MIN_AGE = 20
MAX_FLOOR_FRAC = 0.40
URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{file}"
CYCLES = {"G": 2011, "H": 2013, "I": 2015, "J": 2017}

# file -> sha256 of the download, fetched 2026-12-19. A mismatch means the CDC
# replaced the file and the extract must be re-validated, never silently rebuilt.
SHA256: dict[str, str] = {}  # filled from PINS_FILE below
PINS_FILE = Path(__file__).with_name("nhanes_wide_pins.json")

# Which file holds each source family in each cycle.
FAMILY_FILES = {
    "DEMO": "DEMO", "BMX": "BMX", "BPX": "BPX", "BIOPRO": "BIOPRO", "CBC": "CBC",
    "TCHOL": "TCHOL", "HDL": "HDL", "GHB": "GHB", "GLU": "GLU", "PBCD": "PBCD",
    "UAS": "UAS", "VID": "VID", "UIO": "UIO",
    "INS": {"G": "GLU", "H": "INS", "I": "INS", "J": "INS"},
    "UM": {"G": "UHM", "H": "UM", "I": "UM", "J": "UM"},
    "COT": {"G": "COTNAL", "H": "COT", "I": "COT", "J": "COT"},
    "PFAS": {"G": "PFC", "H": "PFAS", "I": "PFAS", "J": "PFAS"},
    "FERTIN": {"I": "FERTIN", "J": "FERTIN"},
    "HSCRP": {"I": "HSCRP", "J": "HSCRP"},
}

# (column name, family, NHANES variable, log?, unit, description)
COLUMNS: list[tuple[str, str, str, bool, str, str]] = [
    ("age", "DEMO", "RIDAGEYR", False, "years", "Age at screening"),
    ("income_poverty_ratio", "DEMO", "INDFMPIR", False, "ratio", "Family income to poverty ratio"),
    ("weight", "BMX", "BMXWT", False, "kg", "Weight"),
    ("height", "BMX", "BMXHT", False, "cm", "Standing height"),
    ("bmi", "BMX", "BMXBMI", False, "kg/m2", "Body mass index"),
    ("waist", "BMX", "BMXWAIST", False, "cm", "Waist circumference"),
    ("arm_length", "BMX", "BMXARML", False, "cm", "Upper arm length"),
    ("arm_circ", "BMX", "BMXARMC", False, "cm", "Arm circumference"),
    ("leg_length", "BMX", "BMXLEG", False, "cm", "Upper leg length"),
    ("sbp", "BPX", "BPXSY1", False, "mm Hg", "Systolic blood pressure, 1st reading"),
    ("dbp", "BPX", "BPXDI1", False, "mm Hg", "Diastolic blood pressure, 1st reading"),
    ("pulse", "BPX", "BPXPLS", False, "beats/min", "60-second pulse"),
    ("log_alt", "BIOPRO", "LBXSATSI", True, "log U/L", "Alanine aminotransferase"),
    ("albumin", "BIOPRO", "LBXSAL", False, "g/dL", "Albumin"),
    ("log_alp", "BIOPRO", "LBXSAPSI", True, "log IU/L", "Alkaline phosphatase"),
    ("log_ast", "BIOPRO", "LBXSASSI", True, "log U/L", "Aspartate aminotransferase"),
    ("bicarbonate", "BIOPRO", "LBXSC3SI", False, "mmol/L", "Bicarbonate"),
    ("log_bun", "BIOPRO", "LBXSBU", True, "log mg/dL", "Blood urea nitrogen"),
    ("chloride", "BIOPRO", "LBXSCLSI", False, "mmol/L", "Chloride"),
    ("log_cpk", "BIOPRO", "LBXSCK", True, "log IU/L", "Creatine phosphokinase"),
    ("log_creatinine", "BIOPRO", "LBXSCR", True, "log mg/dL", "Serum creatinine"),
    ("log_glucose_serum", "BIOPRO", "LBXSGL", True, "log mg/dL", "Serum glucose (non-fasting)"),
    ("log_ggt", "BIOPRO", "LBXSGTSI", True, "log IU/L", "Gamma glutamyl transferase"),
    ("iron", "BIOPRO", "LBXSIR", False, "ug/dL", "Serum iron"),
    ("log_ldh", "BIOPRO", "LBXSLDSI", True, "log IU/L", "Lactate dehydrogenase"),
    ("phosphorus", "BIOPRO", "LBXSPH", False, "mg/dL", "Phosphorus"),
    ("potassium", "BIOPRO", "LBXSKSI", False, "mmol/L", "Potassium"),
    ("sodium", "BIOPRO", "LBXSNASI", False, "mmol/L", "Sodium"),
    ("log_bilirubin", "BIOPRO", "LBXSTB", True, "log mg/dL", "Total bilirubin"),
    ("calcium", "BIOPRO", "LBXSCA", False, "mg/dL", "Total calcium"),
    ("total_protein", "BIOPRO", "LBXSTP", False, "g/dL", "Total protein"),
    ("log_trig", "BIOPRO", "LBXSTR", True, "log mg/dL", "Triglycerides (non-fasting serum)"),
    ("uric_acid", "BIOPRO", "LBXSUA", False, "mg/dL", "Uric acid"),
    ("log_wbc", "CBC", "LBXWBCSI", True, "log 1000 cells/uL", "White blood cell count"),
    ("lymph_pct", "CBC", "LBXLYPCT", False, "%", "Lymphocyte percent"),
    ("mono_pct", "CBC", "LBXMOPCT", False, "%", "Monocyte percent"),
    ("neut_pct", "CBC", "LBXNEPCT", False, "%", "Segmented neutrophil percent"),
    ("eos_pct", "CBC", "LBXEOPCT", False, "%", "Eosinophil percent"),
    ("rbc", "CBC", "LBXRBCSI", False, "million cells/uL", "Red blood cell count"),
    ("hemoglobin", "CBC", "LBXHGB", False, "g/dL", "Hemoglobin"),
    ("mcv", "CBC", "LBXMCVSI", False, "fL", "Mean cell volume"),
    ("log_rdw", "CBC", "LBXRDW", True, "log %", "Red cell distribution width"),
    ("platelets", "CBC", "LBXPLTSI", False, "1000 cells/uL", "Platelet count"),
    ("mpv", "CBC", "LBXMPSI", False, "fL", "Mean platelet volume"),
    ("tot_chol", "TCHOL", "LBXTC", False, "mg/dL", "Total cholesterol"),
    ("log_hdl", "HDL", "LBDHDD", True, "log mg/dL", "Direct HDL cholesterol"),
    ("log_hba1c", "GHB", "LBXGH", True, "log %", "Glycohemoglobin"),
    ("log_glucose_fasting", "GLU", "LBXGLU", True, "log mg/dL", "Fasting plasma glucose"),
    ("log_insulin", "INS", "LBXIN", True, "log uU/mL", "Fasting insulin"),
    ("log_blood_lead", "PBCD", "LBXBPB", True, "log ug/dL", "Blood lead"),
    ("log_blood_cadmium", "PBCD", "LBXBCD", True, "log ug/L", "Blood cadmium"),
    ("log_blood_mercury", "PBCD", "LBXTHG", True, "log ug/L", "Blood mercury, total"),
    ("log_blood_selenium", "PBCD", "LBXBSE", True, "log ug/L", "Blood selenium"),
    ("log_blood_manganese", "PBCD", "LBXBMN", True, "log ug/L", "Blood manganese"),
    ("log_cotinine", "COT", "LBXCOT", True, "log ng/mL", "Serum cotinine"),
    ("vitamin_d", "VID", "LBXVIDMS", False, "nmol/L", "25-hydroxyvitamin D (D2 + D3)"),
    ("log_ferritin", "FERTIN", "LBXFER", True, "log ng/mL", "Ferritin"),
    ("log_crp", "HSCRP", "LBXHSCRP", True, "log mg/L", "High-sensitivity C-reactive protein"),
    ("log_u_barium", "UM", "URXUBA", True, "log ug/L", "Urine barium"),
    ("log_u_cadmium", "UM", "URXUCD", True, "log ug/L", "Urine cadmium"),
    ("log_u_cobalt", "UM", "URXUCO", True, "log ug/L", "Urine cobalt"),
    ("log_u_cesium", "UM", "URXUCS", True, "log ug/L", "Urine cesium"),
    ("log_u_molybdenum", "UM", "URXUMO", True, "log ug/L", "Urine molybdenum"),
    ("log_u_manganese", "UM", "URXUMN", True, "log ug/L", "Urine manganese"),
    ("log_u_lead", "UM", "URXUPB", True, "log ug/L", "Urine lead"),
    ("log_u_antimony", "UM", "URXUSB", True, "log ug/L", "Urine antimony"),
    ("log_u_tin", "UM", "URXUSN", True, "log ug/L", "Urine tin"),
    ("log_u_thallium", "UM", "URXUTL", True, "log ug/L", "Urine thallium"),
    ("log_u_tungsten", "UM", "URXUTU", True, "log ug/L", "Urine tungsten"),
    ("log_u_arsenobetaine", "UAS", "URXUAB", True, "log ug/L", "Urinary arsenobetaine"),
    ("log_u_dma", "UAS", "URXUDMA", True, "log ug/L", "Urinary dimethylarsinic acid"),
    ("log_u_mma", "UAS", "URXUMMA", True, "log ug/L", "Urinary monomethylarsonic acid"),
    ("log_u_arsenous", "UAS", "URXUAS3", True, "log ug/L", "Urinary arsenous acid"),
    ("log_u_arsenic_acid", "UAS", "URXUAS5", True, "log ug/L", "Urinary arsenic acid"),
    ("log_u_arsenocholine", "UAS", "URXUAC", True, "log ug/L", "Urinary arsenocholine"),
    ("log_u_iodine", "UIO", "URXUIO", True, "log ug/L", "Urine iodine"),
    ("log_pfde", "PFAS", "LBXPFDE", True, "log ng/mL", "Perfluorodecanoic acid"),
    ("log_pfhxs", "PFAS", "LBXPFHS", True, "log ng/mL", "Perfluorohexane sulfonic acid"),
    ("log_mepfosaa", "PFAS", "LBXMPAH", True, "log ng/mL", "2-(N-methyl-PFOSA) acetic acid"),
    ("log_pfna", "PFAS", "LBXPFNA", True, "log ng/mL", "Perfluorononanoic acid"),
    ("log_pfuna", "PFAS", "LBXPFUA", True, "log ng/mL", "Perfluoroundecanoic acid"),
]

# Analytes NHANES fills below the limit of detection (checked by the floor screen).
LOD_FAMILIES = {"PBCD", "COT", "HSCRP", "UM", "UAS", "UIO", "PFAS", "INS"}

DROPPED_BY_DESIGN = [
    "LBXSGB globulin (= total protein - albumin)",
    "LBXSOSSI osmolality (linear in sodium, glucose, urea nitrogen)",
    "LBXSCH biochemistry-panel cholesterol (second assay of LBXTC)",
    "LBXHCT/LBXMCHSI/LBXMC haematocrit, MCH, MCHC (functions of RBC, Hgb, MCV)",
    "LBDLYMNO/LBDMONO/LBDNENO/LBDEONO/LBDBANO absolute counts (percent x WBC)",
    "LBXBAPCT basophil percent (the five differential percents sum to 100)",
    "LBDLDL* LDL cholesterol (computed from TC, HDL, TG)",
    "LBXVD2MS/LBXVD3MS/LBXVE3MS vitamin D components (sum to LBXVIDMS)",
    "LBXTR/LBXIN fasting triglycerides (the full-sample serum LBXSTR is kept)",
    "all *SI unit duplicates (exact rescalings)",
]


def file_for(family: str, suffix: str) -> str | None:
    spec = FAMILY_FILES[family]
    stem = spec if isinstance(spec, str) else spec.get(suffix)
    return None if stem is None else f"{stem}_{suffix}.xpt"


def needed_files() -> list[tuple[int, str]]:
    out = []
    for suffix, year in CYCLES.items():
        stems = sorted({file_for(fam, suffix) for fam in FAMILY_FILES} - {None})
        out += [(year, f) for f in stems]
    return out


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def fetch(year: int, fname: str, cache: Path, pins: dict[str, str]) -> bytes:
    """Return the verified bytes of one CDC file, downloading it if absent."""
    path = cache / fname
    if path.is_file():
        raw = path.read_bytes()
    else:
        url = URL.format(year=year, file=fname)
        print(f"  downloading {url}", file=sys.stderr)
        with urllib.request.urlopen(url, timeout=120) as resp:
            raw = resp.read()
        path.write_bytes(raw)
    if not raw.startswith(b"HEADER RECORD"):
        raise RuntimeError(f"{fname}: not a SAS transport file (the CDC serves "
                           f"404 pages with HTTP 200; has the URL scheme moved?)")
    digest = sha256_bytes(raw)
    want = pins.get(fname)
    if want is None:
        raise RuntimeError(f"{fname}: no pinned sha256 (run with --pin to record one)")
    if digest != want:
        raise RuntimeError(f"{fname}: sha256 {digest} != pinned {want}")
    return raw


def read_xpt(raw: bytes) -> pd.DataFrame:
    df = pd.read_sas(io.BytesIO(raw), format="xport")
    df["SEQN"] = df["SEQN"].astype(np.int64)
    return df.set_index("SEQN")


def cycle_frame(suffix: str, files: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One cycle's adults, one column per COLUMNS entry (NaN where unmeasured)."""
    demo = files[file_for("DEMO", suffix)]
    adults = demo.index[demo["RIDAGEYR"] >= ADULT_MIN_AGE]
    out = pd.DataFrame(index=adults)
    for name, family, var, _log, _unit, _desc in COLUMNS:
        fname = file_for(family, suffix)
        if fname is None or var not in files[fname].columns:
            out[name] = np.nan
            continue
        out[name] = files[fname][var].reindex(adults)
    out.loc[out["dbp"] == 0, "dbp"] = np.nan  # 0 mm Hg is the "no reading" code
    out.insert(0, "cycle", CYCLES[suffix])
    return out


def floor_fractions(table: pd.DataFrame) -> dict[str, float]:
    """Share of observed values at the per-cycle minimum (the LOD fill)."""
    fam = {c[0]: c[1] for c in COLUMNS}
    out = {}
    for name in table.columns.drop("cycle"):
        if fam[name] not in LOD_FAMILIES:
            continue
        at_floor = n_obs = 0
        for _, g in table.groupby("cycle")[name]:
            v = g.dropna().to_numpy()
            if v.size == 0:
                continue
            at_floor += int(np.sum(np.isclose(v, v.min(), rtol=1e-6, atol=0)))
            n_obs += v.size
        out[name] = at_floor / n_obs if n_obs else float("nan")
    return out


def build(cache: Path) -> tuple[pd.DataFrame, dict]:
    pins = json.loads(PINS_FILE.read_text())
    raws = {f: fetch(y, f, cache, pins) for y, f in needed_files()}
    frames = {f: read_xpt(raw) for f, raw in raws.items()}
    table = pd.concat([cycle_frame(s, frames) for s in CYCLES])

    floors = floor_fractions(table)
    dropped_floor = sorted(n for n, fr in floors.items() if fr > MAX_FLOOR_FRAC)
    table = table.drop(columns=dropped_floor)

    logged = {c[0] for c in COLUMNS if c[3]}
    for name in table.columns.drop("cycle"):
        if name in logged:
            v = table[name]
            if (v.dropna() <= 0).any():
                raise RuntimeError(f"{name}: non-positive values cannot be logged")
            table[name] = np.log(v)

    # Rows that carry nothing but the interview age are kept: they are real
    # respondents (non-attendance is a missingness pattern, not a defect).
    values = table.drop(columns="cycle")
    meta = {
        "name": NAME,
        "n": int(values.shape[0]),
        "p": int(values.shape[1]),
        "cycles": [f"{y}-{y + 1}" for y in CYCLES.values()],
        "adult_min_age": ADULT_MIN_AGE,
        "n_patterns": int(values.isna().drop_duplicates().shape[0]),
        "missing_frac": float(values.isna().to_numpy().mean()),
        "complete_cases": int(values.notna().all(axis=1).sum()),
        "max_floor_frac": MAX_FLOOR_FRAC,
        "floor_fractions": {k: round(v, 4) for k, v in sorted(floors.items())},
        "dropped_detection_screen": dropped_floor,
        "dropped_by_design": DROPPED_BY_DESIGN,
        "columns": [{"name": c[0], "source": f"{c[1]}:{c[2]}", "log": c[3],
                     "unit": c[4], "description": c[5]}
                    for c in COLUMNS if c[0] in values.columns],
        "sources": [{"file": f, "url": URL.format(year=y, file=f),
                     "sha256": sha256_bytes(raws[f])} for y, f in needed_files()],
        "licence": "US-government public domain (NCHS); no registration; redistributable",
    }
    return table, meta


def write_h5(table: pd.DataFrame, meta: dict, out: Path, ingestion_date: str) -> Path | None:
    root = os.environ.get("DATASETS_ROOT")
    writer = Path(root) / "dataset_writer.py" if root else None
    if writer is None or not writer.is_file():
        print("  DATASETS_ROOT/dataset_writer.py not found: .h5 not written", file=sys.stderr)
        return None
    spec = importlib.util.spec_from_file_location("dataset_writer", writer)
    dw = importlib.util.module_from_spec(spec)
    sys.modules["dataset_writer"] = dw  # its dataclasses resolve their module by name
    spec.loader.exec_module(dw)
    by = {c["name"]: c for c in meta["columns"]}
    names = list(table.columns.drop("cycle"))
    cols = [dw.Column(raw_name=by[n]["source"], display_name=n,
                      description=by[n]["description"], unit=by[n]["unit"])
            for n in names]
    return dw.write_dataset(
        out / f"{NAME}.h5", table[names].to_numpy(dtype=np.float64), cols,
        dataset_name="NHANES-wide",
        source=("NHANES 2011-2018 (four cycles; demographics, body measures, blood "
                "pressure, biochemistry, blood count, lipids, glycohemoglobin, fasting "
                "glucose and insulin, blood and urine metals, urinary arsenic, cotinine, "
                "vitamin D, ferritin, CRP, iodine, PFAS); adults >= 20; US-government "
                "public domain, no registration, redistributable"),
        ingestion_date=ingestion_date,
        original_filename=", ".join(s["file"] for s in meta["sources"]),
        original_format="xpt",
        row_ids=table.index.to_numpy(dtype=np.int64),
        cycle=table["cycle"].to_numpy(dtype=np.int64),
        dropped_columns=meta["dropped_by_design"] + [
            f"{n} (detection screen: {meta['floor_fractions'][n]:.0%} at the LOD fill)"
            for n in meta["dropped_detection_screen"]],
        codebook_source="https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/<year>/DataFiles/<file>.htm",
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cache", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--ingestion-date", default="2026-12-19")
    ap.add_argument("--pin", action="store_true",
                    help="record the sha256 of the cached files in the pins file and exit")
    a = ap.parse_args(argv)
    a.cache.mkdir(parents=True, exist_ok=True)
    if a.pin:
        pins = {f: sha256_bytes((a.cache / f).read_bytes()) for _, f in needed_files()}
        PINS_FILE.write_text(json.dumps(pins, indent=1, sort_keys=True) + "\n")
        print(f"pinned {len(pins)} files in {PINS_FILE.name}")
        return 0
    table, meta = build(a.cache)
    a.out.mkdir(parents=True, exist_ok=True)
    table.drop(columns="cycle").to_csv(a.out / f"{NAME}.csv", index=False, float_format="%.6g")
    csv_bytes = (a.out / f"{NAME}.csv").read_bytes()
    meta["csv_sha256"] = sha256_bytes(csv_bytes)
    (a.out / f"{NAME}.json").write_text(json.dumps(meta, indent=1) + "\n")
    h5 = write_h5(table, meta, a.out, a.ingestion_date)
    print(f"{NAME}: n={meta['n']} p={meta['p']} patterns={meta['n_patterns']} "
          f"missing={meta['missing_frac']:.1%} complete={meta['complete_cases']}")
    print(f"  detection screen dropped: {meta['dropped_detection_screen']}")
    print(f"  wrote {a.out / (NAME + '.csv')}" + (f", {h5}" if h5 else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
