#!/usr/bin/env python3
"""Build the two public-domain real-data MICE problems from CDC downloads.

One job: download the pinned CDC public-use source files (no registration),
verify each by SHA-256, and write two small curated mixed-type extracts:

  * ``nhanes_adults_1999_2018`` — NHANES, ten continuous two-year cycles
    (1999-2000 ... 2017-2018) pooled, adults aged 20+ (the clinical benchmark).
  * ``brfss_2024`` — the BRFSS 2024 annual file, all respondents (the large
    survey benchmark).

Both are U.S.-government works in the public domain. Each extract is a gzipped
CSV (categorical columns as integer codes ``0..K-1``, numeric columns in their
natural units, an empty field for a missing cell) plus a ``.meta.json`` sidecar
(column kinds, level labels, per-column missing fractions, the source files and
their SHA-256, and the SHA-256 of the CSV text). The build is deterministic:
fixed column list, rows in source order, gzip written with a zero timestamp.

Missingness is the surveys' own. Every code that is not a substantive answer is
coded missing, with no distinction kept in the extract:

  * NHANES: "refused" / "don't know" (7/9 or 77/99) and a blank (not
    ascertained — including participants who were interviewed but have no
    examination or laboratory record). Restricting to adults 20+ removes every
    age-based skip pattern among the selected items (education and marital
    status are asked of adults 20+; the smoking item of adults 18/20+), so no
    selected cell is missing because the question did not apply.
  * BRFSS: "refused" / "don't know / not sure" (7/9 or 77/99) and a blank,
    which BRFSS documents as "not asked or missing". All selected items are
    core-questionnaire items asked of every respondent, so a blank on them
    arises from a terminated (partial) interview, not from a skip pattern.

Usage:
  python drivers/mice/build_public_surveys.py --out <dir> --cache <download dir>
  python drivers/mice/build_public_surveys.py --out <dir> --cache <dir> --only nhanes
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- #
# Sources (pinned). The CDC serves HTML error pages with HTTP 200 on some dead
# paths, hence the transport-header check as well as the SHA-256 pin.
# --------------------------------------------------------------------------- #
NHANES_BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}.xpt"
NHANES_CYCLES = [(1999, ""), (2001, "_B"), (2003, "_C"), (2005, "_D"), (2007, "_E"),
                 (2009, "_F"), (2011, "_G"), (2013, "_H"), (2015, "_I"), (2017, "_J")]
ADULT_MIN_AGE = 20

BRFSS_URL = "https://www.cdc.gov/brfss/annual_data/2024/files/LLCP2024XPT.zip"
BRFSS_ZIP = "LLCP2024XPT.zip"

# file name -> sha256 of the download. Filled from the files fetched on
# 2026-11-11; a mismatch means the CDC replaced a file and the extract must be
# re-validated, never silently rebuilt.
SHA256: dict[str, str] = {
    "DEMO.xpt": "a17bd1ebfd6007b8dc93f16259cb090678eb6c467a39363b7e932bba15febf89",
    "BMX.xpt": "6b9bc4d998c0004fc42b213cc7f5bf347df937707f46d6d25fab926723a60500",
    "BPX.xpt": "ab99dc870f4d5fbec80642ad4b72bde73cb50d0ae630f01c9e74de5a309759f4",
    "SMQ.xpt": "fb1505ea08e310a5cb703ccae0e220aede3da812674e9e53f832fe76e31c2ce3",
    "HUQ.xpt": "0a7d7ac826933542a95f8055bc32362264c8621718566b09f5eb208e09d1a474",
    "LAB10.xpt": "af0f1ef9c342f085e9b699115f92745f70e9cee1a0142fbc968d806d7656a553",
    "LAB13.xpt": "45fb87d575f6a16d52dbfc59d70fe7ad95bded2e96262b4c768a7ccdf736b096",
    "DEMO_B.xpt": "6458dc2307cee244ab6ba26f70ec78c7b842ffc68e668bc43f0ab6b9737937d9",
    "BMX_B.xpt": "55715d4387960f88e48a2adf44da0b270a83290b1edf7c8e4ecc0eb2c29c59cf",
    "BPX_B.xpt": "d4214e708ccd12816a00e681f310e1e0eca14ac933c3b1cab21b1e000b871ad8",
    "SMQ_B.xpt": "179d7ad46de9478824d475de0e6425f474b34dd4798066a552acd31b89f07fde",
    "HUQ_B.xpt": "7aa9a5704fe50abcec2f4fa5c379b512478a0adce12a36b15da9f81b1ec7a78f",
    "L10_B.xpt": "39ce5bbda8caed4246c89687b7e0f2853c8311274e301821593d631308108fd3",
    "L13_B.xpt": "28b32f39fdfc2a2b6d48fbaf62415ff70ef55ee3c28ec930679b0040e2f6481b",
    "DEMO_C.xpt": "2a2fdb88263337bfa06f0516bfb419631595f0a0ee88fb96069bed13d1857c6f",
    "BMX_C.xpt": "b3d3e431b5964ea8b5807035044322fcf32f3878d814d4a844204e51c793f090",
    "BPX_C.xpt": "4df5a7dbd9e3b882b34ad516e80d09abbd0688a46d011711e7f9cdecf53ece36",
    "SMQ_C.xpt": "fbfe1e4b286ab43fdc3fd84c3830bb241b8b5ca84b3ab5902b8808e4136efc2c",
    "HUQ_C.xpt": "2d65b7ee533b2b09c5bdfaab29db3f188dd77cf77a7fcc800c74d4d538702dd3",
    "L10_C.xpt": "423d73cdd3d37e07b6bbd506bd3d2f39ce5700eebd495fc59e57337a07e122b3",
    "L13_C.xpt": "d62321a2f8b5b949a4898e89d4010c67c0425ecd5fb2632c0d56999ae8bbdb69",
    "DEMO_D.xpt": "bf9cc79cce501b2fbe5aa8d5b403b618548d02d4aefeb528335cdd9f4c40a3af",
    "BMX_D.xpt": "a52909be94cf825ba8a65477a9528603576fd5fbf3abadd72549a3f15c88566e",
    "BPX_D.xpt": "aed2f33909986e1ff0e3d58ad35795741ee90b1d146420ccbc4c5fff9436c0e9",
    "SMQ_D.xpt": "ef82433aca1a36ba2310a624ccdbaf195e2a258a88af0f284ef2a58d36be3011",
    "HUQ_D.xpt": "2713343d7f182a01f72d25da7d3efec34936fa0bc3e3c62f15a107a3b8b37b40",
    "GHB_D.xpt": "5662b07e9c0ac2afa600604b4e0f224567ce9e1e07b8787aaf5ad98717701f29",
    "TCHOL_D.xpt": "e3807e23aee2a6617b2a051d3d370a2be52be7325f6271432d514aca7f13dd4f",
    "DEMO_E.xpt": "02b8e97703d04bc99769c751881bece51ac9ba68cf18a2992a45d3bdfb856147",
    "BMX_E.xpt": "b67b50dbd12c9510b49b6348b595b9fd073c422c0c6eac182f90ac57b491a97d",
    "BPX_E.xpt": "5a0303e68e0a4d7ebdbd2bc82f87852c31e44f1733782e107219bed9303baed5",
    "SMQ_E.xpt": "881865ee05f4b2be0c03c761f00ad8e355f2cc5e7d3be41666edef6f3dca5862",
    "HUQ_E.xpt": "6280e8f2062b2e8aa717848e4cc5a635dec01b871ef0efff5287fdb126abcc49",
    "GHB_E.xpt": "4c0311851825e9e0352c58af193c58d8f7a3af613aa5f522893e3c8f83e53a53",
    "TCHOL_E.xpt": "1e137eb4fcccd0c0e104b4b1849f00b09e8a9077e2143e844a09bb673507fff1",
    "DEMO_F.xpt": "78c4d4a6e5eafa9da3bbb24a90d140fef5d8c0cda932a7ff8ee609288d4fae07",
    "BMX_F.xpt": "1fa42e07764037674c3f56e1e76f990e10c32245897597de3d731c57b91d869a",
    "BPX_F.xpt": "d09af545c732e5fb72c437e870823ec5d9efaed1ef3522210dcc1d8f47b9be57",
    "SMQ_F.xpt": "ee85c82ea55046eb7bf491088b5bb9efecbea8aaf66ae8c89123bad23a5f1901",
    "HUQ_F.xpt": "cd710fb631d5918b3557428811b7f2cb1332c305163ea5563143ac45ff7bd4b2",
    "GHB_F.xpt": "98505d8aa707bd06b8b1d488d1ecdf13388bffea6ec1b89929726e7d2b32703b",
    "TCHOL_F.xpt": "87a237c6bcf8fe623db0ace18c5629bc6e8fddd98d4202a5a2d449958d13c4db",
    "DEMO_G.xpt": "eaf0525d1952626885af3e935415a1f66ad62c18698080e7354789c125af252d",
    "BMX_G.xpt": "4814bfc3047ed400b9d43d285f8c3ea7c940ac6489404a9b699579715d158ec3",
    "BPX_G.xpt": "1dd66110f41465d601cd54f1e3c6010baafb9375f09fbcaa3aef2536876146fd",
    "SMQ_G.xpt": "69f2375f036a815082b1e97110e79c505b91e0985c61696f8eaacf94828115dc",
    "HUQ_G.xpt": "b9ef438747fdc746185a2eb0bec9e63e36212efdc774f2c8bec7f680a60ee924",
    "GHB_G.xpt": "8ff7cc95461fdfd47d2c9640b944a2bcd45926a3c0e64c98a09a4cef6c0f88d7",
    "TCHOL_G.xpt": "08682d7bcee71c1a5c5d977ebfe5f55eda43354a4ff76b07c3fbb487075e0731",
    "DEMO_H.xpt": "f8f0cbb3085a323d4cde22349b164878fea1e64dbc404e65b5815c7816b547d7",
    "BMX_H.xpt": "fd5e9fc6e6aab0a4aee6e699f51497bbc9b62101f7f43aee924c473e38fd9442",
    "BPX_H.xpt": "b6641efc30ac9b9de328dfbf4110d0d120439aadca2c2bc89f2e77310d1a0c8e",
    "SMQ_H.xpt": "86d74bb8842ce6d60350944417cbd3e9ee39dd5a9fa1bda33426f276b673861f",
    "HUQ_H.xpt": "a35e8ca0c5b7ca6a86a8d787cbd0c3132a10ef5f66b8b432c57885f7bbaa04dd",
    "GHB_H.xpt": "0695894ad55ac96f315a8415401977b0856c402d16762115b534bcd5dfeae89e",
    "TCHOL_H.xpt": "0867a9d340dc84eec8dc1f08672e7ffd0a364b57a92533973c460acb4f52d643",
    "DEMO_I.xpt": "c9297c6c37ae8f78f29be9568fa2a03cf3b112616a39afee04030fc775a66a0d",
    "BMX_I.xpt": "d31da84e14212b4e58e8340598a5b8e2144fac83333563e966eb1b332e4141d6",
    "BPX_I.xpt": "45d5c9fa101ccc6da82241bd45c99611595e699665eed2cfed232e9070b52cc1",
    "SMQ_I.xpt": "529ce1c407e99dce937ca75d14c8c630e0c9c30a4a9a851760cd2884bbb28fe0",
    "HUQ_I.xpt": "583c2a8ff7268900871e04e8c381c17f1fd64b3f549c9f27a198720f653500b0",
    "GHB_I.xpt": "e4bc626cd12f6057c7806aef4f85874c9bf1407a7480d6621a4af142260addd2",
    "TCHOL_I.xpt": "e7f51cf7c002db01d023278922d89d72318c679967e72ff259ba532b2d72e54d",
    "DEMO_J.xpt": "c0b46e0345ea19404928656277c8b0d10b0cca348a9b2fe4fc3c67e8b7ee73ec",
    "BMX_J.xpt": "8d675e42d8826ac98714b2c3dd4c5138a5e353fb4424f7eff5e6db4a01ce838a",
    "BPX_J.xpt": "f98f1d9a4c18173e715c749b4294f6f1525140d5ad5751316bb17cc038fb3423",
    "SMQ_J.xpt": "73c3708e540cbf520a566508aa629c3e4ba53cad77dae9388ca36384646455f4",
    "HUQ_J.xpt": "0d8814ca6a72c003eb89885a3a24dcff3b475dfed454089cf4890f9ab9da06d2",
    "GHB_J.xpt": "35f07094573a0061a03ed609a5a363b34eb1b1c7065d1623b43d72e132a8a654",
    "TCHOL_J.xpt": "0291a6a4f6d82dac8392c8c992b519946824dfeda01647935520cf506ed9f4ab",
    "LLCP2024XPT.zip": "d33de91a584e866f657d29b1d5b51b5672467286ed22d021e36ee3c7b4d712a4",
}


def nhanes_files(year: int, suffix: str) -> dict[str, str]:
    """Role -> file stem for one NHANES cycle (lab file names changed in 2005)."""
    ghb = {1999: "LAB10", 2001: "L10_B", 2003: "L10_C"}.get(year, f"GHB{suffix}")
    tchol = {1999: "LAB13", 2001: "L13_B", 2003: "L13_C"}.get(year, f"TCHOL{suffix}")
    return {"demo": f"DEMO{suffix}", "bmx": f"BMX{suffix}", "bpx": f"BPX{suffix}",
            "smq": f"SMQ{suffix}", "huq": f"HUQ{suffix}", "ghb": ghb, "tchol": tchol}


# Column specs: (name, kind, source role/variable, substantive codes or None,
# level labels). For categorical kinds, a value outside ``codes`` is missing and
# the codes are remapped to 0..K-1 in the listed order.
NHANES_COLUMNS = [
    ("age", "numeric", ("demo", "RIDAGEYR"), None, None),
    ("sex", "binary", ("demo", "RIAGENDR"), [1, 2], ["male", "female"]),
    ("race_eth", "categorical", ("demo", "RIDRETH1"), [1, 2, 3, 4, 5],
     ["Mexican American", "other Hispanic", "non-Hispanic white",
      "non-Hispanic black", "other/multiracial"]),
    ("education", "ordered", ("demo", "DMDEDUC2"), [1, 2, 3, 4, 5],
     ["<9th grade", "9-11th grade", "high school/GED", "some college/AA",
      "college graduate+"]),
    ("marital", "categorical", ("demo", "DMDMARTL"), [1, 2, 3, 4, 5, 6],
     ["married", "widowed", "divorced", "separated", "never married",
      "living with partner"]),
    ("income_poverty_ratio", "numeric", ("demo", "INDFMPIR"), None, None),
    ("bmi", "numeric", ("bmx", "BMXBMI"), None, None),
    ("waist_cm", "numeric", ("bmx", "BMXWAIST"), None, None),
    ("systolic_bp", "numeric", ("bpx", "BPXSY1"), None, None),
    ("total_cholesterol", "numeric", ("tchol", "LBXTC"), None, None),
    ("hba1c", "numeric", ("ghb", "LBXGH"), None, None),
    ("general_health", "ordered", ("huq", "HUQ010"), [1, 2, 3, 4, 5],
     ["excellent", "very good", "good", "fair", "poor"]),
    ("ever_smoked", "binary", ("smq", "SMQ020"), [2, 1], ["no", "yes"]),
]

# BRFSS: (name, kind, variable, codes, labels, numeric recode). The numeric
# recode is (missing codes, {value: replacement}, scale divisor).
BRFSS_COLUMNS = [
    ("age", "numeric", "_AGE80", None, None, ((), {}, 1.0)),
    ("sex", "binary", "SEXVAR", [1, 2], ["male", "female"], None),
    ("race", "categorical", "_IMPRACE", [1, 2, 3, 4, 5, 6],
     ["white NH", "black NH", "Asian NH", "AI/AN NH", "Hispanic", "other NH"], None),
    ("marital", "categorical", "MARITAL", [1, 2, 3, 4, 5, 6],
     ["married", "divorced", "widowed", "separated", "never married",
      "unmarried couple"], None),
    ("education", "ordered", "EDUCA", [1, 2, 3, 4, 5, 6],
     ["none/kindergarten", "grades 1-8", "grades 9-11", "high school/GED",
      "some college", "college graduate"], None),
    ("income_group", "ordered", "_INCOMG1", [1, 2, 3, 4, 5, 6, 7],
     ["<15k", "15-25k", "25-35k", "35-50k", "50-100k", "100-200k", "200k+"], None),
    ("general_health", "ordered", "GENHLTH", [1, 2, 3, 4, 5],
     ["excellent", "very good", "good", "fair", "poor"], None),
    ("any_exercise", "binary", "EXERANY2", [2, 1], ["no", "yes"], None),
    ("cost_barrier", "binary", "MEDCOST1", [2, 1], ["no", "yes"], None),
    ("phys_unhealthy_days", "numeric", "PHYSHLTH", None, None, ((77, 99), {88: 0}, 1.0)),
    ("ment_unhealthy_days", "numeric", "MENTHLTH", None, None, ((77, 99), {88: 0}, 1.0)),
    ("children_in_household", "numeric", "CHILDREN", None, None, ((99,), {88: 0}, 1.0)),
    ("bmi", "numeric", "_BMI5", None, None, ((), {}, 100.0)),
    ("height_cm", "numeric", "HTM4", None, None, ((), {}, 1.0)),
]


# --------------------------------------------------------------------------- #
# Download + verify.
# --------------------------------------------------------------------------- #
def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, dest: Path, *, pinned: bool = True) -> Path:
    """Return ``dest``, downloading it if absent; verify its SHA-256 pin.

    Raises
    ------
    RuntimeError
        If the file has no pin (and ``pinned``), or its digest differs from it.
    """
    if not dest.is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"  downloading {url}", flush=True)
        with urllib.request.urlopen(url, timeout=900) as resp:
            dest.write_bytes(resp.read())
    digest = sha256_of(dest)
    if not pinned:
        return dest
    want = SHA256.get(dest.name)
    if want is None:
        raise RuntimeError(f"{dest.name}: no SHA-256 pin (computed {digest})")
    if digest != want:
        raise RuntimeError(f"{dest.name}: sha256 {digest} != pinned {want}")
    return dest


def read_xpt(path_or_buf, columns: list[str]):
    """Read selected columns of a SAS transport file as a float DataFrame."""
    import pandas as pd

    df = pd.read_sas(path_or_buf, format="xport", encoding=None)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"{getattr(path_or_buf, 'name', path_or_buf)}: missing "
                       f"variables {missing}")
    return df[columns].astype(float)


# --------------------------------------------------------------------------- #
# Recoding.
# --------------------------------------------------------------------------- #
def recode_categorical(values: np.ndarray, codes: list[int]) -> np.ndarray:
    """Map substantive ``codes`` to 0..K-1 (in the listed order); all else NaN."""
    out = np.full(values.shape, np.nan)
    rounded = np.where(np.isnan(values), np.nan, np.rint(values))
    for i, code in enumerate(codes):
        out[rounded == code] = i
    return out


def recode_numeric(values: np.ndarray, missing_codes=(), replace=None,
                   scale: float = 1.0) -> np.ndarray:
    """Numeric recode: listed codes -> NaN, ``replace`` values swapped, then
    divided by ``scale``. SAS special-missing values arrive as NaN already.
    Some CDC transport files encode an exact zero as a denormal (~5.4e-79);
    that is restored to 0."""
    out = values.astype(float).copy()
    out[np.abs(out) < 1e-30] = 0.0
    for code in missing_codes:
        out[out == code] = np.nan
    for old, new in (replace or {}).items():
        out[values == old] = new
    return out / scale


# --------------------------------------------------------------------------- #
# Builders.
# --------------------------------------------------------------------------- #
def build_nhanes(cache: Path) -> tuple[np.ndarray, list[dict], list[dict]]:
    """Pooled NHANES adults. Returns (matrix, column metadata, sources)."""
    wanted: dict[str, list[str]] = {}
    for _, _, (role, var), _, _ in NHANES_COLUMNS:
        wanted.setdefault(role, []).append(var)
    blocks, sources = [], []
    for year, suffix in NHANES_CYCLES:
        files = nhanes_files(year, suffix)
        merged = None
        for role, stem in files.items():
            path = fetch(NHANES_BASE.format(year=year, name=stem),
                         cache / "nhanes" / f"{stem}.xpt")
            if not path.read_bytes()[:13].startswith(b"HEADER RECORD"):
                raise RuntimeError(f"{path.name}: not a SAS transport file")
            sources.append({"file": path.name, "cycle": f"{year}-{year + 1}",
                            "url": NHANES_BASE.format(year=year, name=stem),
                            "sha256": SHA256[path.name]})
            df = read_xpt(path, ["SEQN"] + wanted[role])
            if df["SEQN"].duplicated().any():
                raise ValueError(f"{path.name}: duplicate SEQN")
            merged = df if merged is None else merged.merge(df, on="SEQN", how="left")
        adults = merged[merged["RIDAGEYR"] >= ADULT_MIN_AGE].sort_values("SEQN")
        blocks.append(adults)
        print(f"  NHANES {year}-{year + 1}: {len(adults)} adults", flush=True)
    import pandas as pd
    pooled = pd.concat(blocks, ignore_index=True)

    cols, meta = [], []
    for name, kind, (_, var), codes, labels in NHANES_COLUMNS:
        raw = pooled[var].to_numpy(float)
        col = recode_numeric(raw) if kind == "numeric" else recode_categorical(raw, codes)
        cols.append(col)
        meta.append({"name": name, "kind": kind, "source_variable": var,
                     "levels": labels, "missing_frac": float(np.isnan(col).mean())})
    return np.column_stack(cols), meta, sources


def build_brfss(cache: Path) -> tuple[np.ndarray, list[dict], list[dict]]:
    """BRFSS 2024, all respondents. Returns (matrix, column metadata, sources)."""
    zpath = fetch(BRFSS_URL, cache / "brfss" / BRFSS_ZIP)
    with zipfile.ZipFile(zpath) as zf:
        members = [m for m in zf.namelist() if m.strip().upper().endswith(".XPT")]
        if len(members) != 1:
            raise RuntimeError(f"{BRFSS_ZIP}: expected one XPT member, got {zf.namelist()}")
        raw = zf.read(members[0])
    if not raw.startswith(b"HEADER RECORD"):
        raise RuntimeError(f"{BRFSS_ZIP}: member is not a SAS transport file")
    df = read_xpt(io.BytesIO(raw), [c[2] for c in BRFSS_COLUMNS])
    print(f"  BRFSS 2024: {len(df)} respondents", flush=True)

    cols, meta = [], []
    for name, kind, var, codes, labels, num in BRFSS_COLUMNS:
        rawcol = df[var].to_numpy(float)
        if kind == "numeric":
            col = recode_numeric(rawcol, *num[:2], scale=num[2])
        else:
            col = recode_categorical(rawcol, codes)
        cols.append(col)
        meta.append({"name": name, "kind": kind, "source_variable": var,
                     "levels": labels, "missing_frac": float(np.isnan(col).mean())})
    sources = [{"file": BRFSS_ZIP, "member": members[0].strip(), "url": BRFSS_URL,
                "sha256": SHA256[BRFSS_ZIP]}]
    return np.column_stack(cols), meta, sources


def csv_text(matrix: np.ndarray, meta: list[dict]) -> str:
    """Render the extract: integer codes for categoricals, %.10g for numerics,
    an empty field for a missing cell."""
    is_num = [m["kind"] == "numeric" for m in meta]
    lines = [",".join(m["name"] for m in meta)]
    for row in matrix:
        lines.append(",".join(
            "" if np.isnan(v) else (f"{v:.10g}" if num else str(int(v)))
            for v, num in zip(row, is_num)))
    return "\n".join(lines) + "\n"


def write_extract(out: Path, name: str, title: str, matrix: np.ndarray,
                  meta: list[dict], sources: list[dict], notes: str) -> Path:
    """Write ``<name>.csv.gz`` (deterministic bytes) and ``<name>.meta.json``."""
    if not np.isfinite(matrix[~np.isnan(matrix)]).all():
        raise ValueError(f"{name}: non-finite observed values")
    if (np.isnan(matrix).sum(axis=1) == matrix.shape[1]).any():
        raise ValueError(f"{name}: a row has no observed value")
    out.mkdir(parents=True, exist_ok=True)
    text = csv_text(matrix, meta).encode()
    path = out / f"{name}.csv.gz"
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0,
                                                 filename="") as gz:
        gz.write(text)
    sidecar = {
        "name": name, "title": title, "n_rows": int(matrix.shape[0]),
        "n_cols": int(matrix.shape[1]), "columns": meta,
        "overall_missing_frac": float(np.isnan(matrix).mean()),
        "csv_sha256": hashlib.sha256(text).hexdigest(),
        "missingness": notes, "license": "U.S. Government work, public domain",
        "sources": sources,
        "built_by": "pystatistics-validation drivers/mice/build_public_surveys.py",
    }
    (out / f"{name}.meta.json").write_text(json.dumps(sidecar, indent=2) + "\n")
    print(f"  wrote {path} ({matrix.shape[0]} x {matrix.shape[1]}, "
          f"{path.stat().st_size / 1e6:.2f} MB)", flush=True)
    return path


NHANES_NOTES = ("refused / don't know (7, 9, 77, 99) and blank (not ascertained, "
                "incl. no examination or laboratory record) are missing; adults "
                f"{ADULT_MIN_AGE}+ only, so no selected item is skipped by design")
BRFSS_NOTES = ("refused / don't know (7, 9, 77, 99) and blank ('not asked or "
               "missing': terminated interviews; all items are core items asked "
               "of every respondent) are missing; 88 ('none') on the day-count "
               "and children items is 0")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="directory for the extracts")
    ap.add_argument("--cache", type=Path, required=True, help="download cache directory")
    ap.add_argument("--only", choices=("nhanes", "brfss"), default=None)
    args = ap.parse_args(argv)

    if args.only in (None, "nhanes"):
        m, meta, src = build_nhanes(args.cache)
        write_extract(args.out, "nhanes_adults_1999_2018",
                      "NHANES 1999-2018, adults 20+, pooled public-use files",
                      m, meta, src, NHANES_NOTES)
    if args.only in (None, "brfss"):
        m, meta, src = build_brfss(args.cache)
        write_extract(args.out, "brfss_2024", "BRFSS 2024 annual public-use file",
                      m, meta, src, BRFSS_NOTES)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
