# mvnmle v8.2.2 — canonical evidence (redistributable problem set)

Generated 2026-12-19 against `pip install pystatistics==8.2.2` (PyPI;
`install_source: pypi` checked with `pystatsval.device.require_pypi` on both
machines). The v8.0.0 problems, drivers, arguments and record schema are
unchanged: the simulated survey profiles `simw`/`simg` (seeds 20260826/27,
`drivers/_shared/mvn_sim.py`) and the `nhanes_cardio` extract. Two things are
new: a wide real-data problem, `nhanes_wide`, and a comparison against R's
`norm` (Schafer's EM).
Artifacts: `artifacts/mvnmle/v8.2.2/runs/`.

## Machines

The machines and software stacks are the same as v8.0.0, so any difference in
the regenerated cells comes from the library.

- **Apple side: Apple M5 Pro (48 GB), macOS 26.6.2**, Python 3.13.18, torch
  2.14.1, numpy 2.5.2, scipy 1.18.1, pandas 3.1.2, semopy 2.3.11.
  `mps_matmul_canary()` returned `clean` (max deviation 4.3e-4) before and
  after both sweeps. Manifest: `env_traveler_v822.json`.
- **Forge**: AMD Ryzen 5 7600X + NVIDIA RTX 5070 Ti, Python 3.11.14, torch
  2.11.0.dev20251226+cu128 (CUDA 12.8), numpy 2.3.5, scipy 1.16.3, R 4.3.3
  with mvnmle 0.1-11.2 and norm 1.0-11.1. It ran in a throwaway clone of the
  `gpumice` env, with only pystatistics replaced. Manifest:
  `env_forge_v822.json`.
- Both machines hold byte-identical copies of `nhanes_cardio.h5` (sha256
  `70b35262…`) and `nhanes_wide.h5` (`ee0a3490…`).

## Protocol

The protocol is v8.0.0's, step for step; the commands were recovered from the
v8.0.0 session and rerun:

- End-to-end sweeps and FP64 anchors: one process per (dataset, p) cell
  (`bench_endtoend_isolated.py`).
- GPU fits: 2 timed reps after 1 warm-up. FP64 anchors: 1 rep, no warm-up.
- CPU-vs-R, pystatistics side: 3 reps after 1 warm-up.
- The factorial was taken once.
- The 3.5.1 batching baseline ran in a separate PyPI env
  (`pystatistics==3.5.1`, same torch).

The new `nhanes_wide` cells use the same arguments: `2 500` for GPU fits and
`1 500 cpu 0` for the FP64 anchors.

## Carried forward, not regenerated

These carry over exactly as in v8.0.0:

- **R `mvnmle`**: every R record. `compare_r_v822_forge.json` regenerates the
  pystatistics side and carries the R records from
  `v6.1.5/runs/compare_r_v615_forge.json` (`carried_from` on each).
- **R-only files**, copied unchanged: `compare_r_v615_forge_p25long.json` and
  `r_simw_p50_fail_v615_m2.json`.
- **`trace_backend_cuda.csv`**: torch-only, same torch build.
- **The semopy p=25 censored record**, appended to
  `semopy_vs_pystat_simw.json`.
- **`raw_scale_nhanes_v700.json`**: the 7.0.0 side of the raw-scale
  comparison. `raw_scale_nhanes_v822.json` is regenerated.

## What changed from 8.0.0

The `mvnmle` code is unchanged between 8.0.0 and 8.2.2. The only change in
the code paths these drivers use is `core/compute/device.py`, which is
device selection. The FP32 Metal factor recomputation that 8.2.2 added belongs
to MICE, not `mvnmle`.

The regenerated evidence bears this out:

- **Forge: bit-identical.** Every CUDA and FP64 log-likelihood (end-to-end,
  repeat, small-p, NHANES, both anchor sweeps, the CPU-vs-R pystatistics side,
  all 19 `fp32_gate` cells) is the same as v8.0.0 to the last bit, with
  identical iteration counts. Wall-clock is within ±3% (one cell +7%: the
  CPU-vs-R pystatistics side at simw p=15, 0.89 → 0.95 s).
- **Apple FP64 anchors: bit-identical log-likelihoods** and iteration counts on
  every cell. Wall-clock is within −8% to +0%.
- **Apple MPS (FP32): within run-to-run noise** on every simulated cell:
  - relative log-likelihood ≤ 4.6e-7 from v8.0.0 at p ≥ 15, and ≤ 2.8e-6 at
    p = 5/10;
  - iteration counts identical;
  - wall-clock −6% to +5%.

  v8.0.0's own MPS repeat spread was ≤ 4.6e-7.
- **One MPS cell moved: `nhanes_cardio`, 25 → 28 iterations.** The FP32
  optimum sits slightly closer to FP64 than before (relative deficit 3.0e-5 →
  2.4e-5) and the median wall rose 64 → 83 ms. FP32 reductions on Metal are
  not deterministic across processes, so this is noise, as on the wide panel
  below. CUDA's NHANES cell is bit-identical (26 iterations, deficit 5.0e-5).
- **Factorials, the batching baseline and the trace microbenchmark**:
  - MPS factorial within −11% to +6% of v8.0.0 (most within ±5%);
  - CUDA factorial within ±3%;
  - batching baseline (3.5.1) within −4% to +1%.
- **Standard-error evidence** (`se_*`): same conclusions; see the next
  section.
- **semopy**: simw p=10 is 68× slower than pystatistics, with 12% covariance
  error (v8.0.0: 69×, 12%). NHANES has 83% covariance error (v8.0.0: 82%).
- **Raw-scale NHANES default fit**: converges in 26 iterations at
  −142,796.327, the same as 8.0.0.

## Headlines (8.2.2)

These are unchanged from v8.0.0 within noise:

- **CPU vs R `mvnmle`** (Forge, one machine): relative |Δloglik| 2.4e-11
  (p=5) to 1.6e-6 (p=20). Speedups:
  - simw p ≤ 20: 105-325×;
  - simg p=15-25: 731-1,092×;
  - NHANES: 139×;
  - simw p=25: R needs 2,238 s (the 4-hour-budget record), against 14.8 s
    for CPU/FP64.
- **R `mvnmle` at p=50** still exits degenerate (loglik −0.0, 0 iterations).
- **Cross-backend (p=50/100)**: identical iteration counts per cell (7, 6,
  11, 7) and relative agreement ≤ 2.2e-7.
  - MPS wall: 2.7 / 9.7 / 0.93 / 6.2 s; CUDA: 6.5 / 24.1 / 2.4 / 26.3 s.
  - MPS is 2.4-4.3× faster than CUDA in every cell.
- **NHANES panel**: MPS 28 and CUDA 26 iterations, within 2.4e-5 and 5.0e-5
  relative of the unchanged FP64 fit.
- **FP32 conditioning sweep** (`fp32_gate_v822_cuda.json`): bit-identical to
  v8.0.0, so v8.0.0's table stands unchanged.

## New: R `norm` (EM) comparison

`compare_norm_v822_forge.json` (Forge, one machine) compares pystatistics
CPU/FP64 against R `norm::em.norm` (norm 1.0.11.1, R 4.3.3). This is the
standard EM implementation for this problem (Schafer 1997), so it is a
stronger baseline than R `mvnmle`.

- **Protocol:**
  - pystatistics: 3 timed reps after 1 warm-up, median reported.
  - `norm`: `prelim.norm` + `em.norm`, one timed fit per convergence
    criterion: 1e-4 (the package default) and 1e-8. `maxits` = 10,000.
  - Both log-likelihoods are evaluated in NumPy at each engine's estimates.
    Deficit = pystatistics − `norm`; a negative deficit means `norm` is higher.
  - Driver: `drivers/mvnmle/compare_norm.py` + `r_norm_em.R`.

| cell | pystatistics CPU | `norm` 1e-4 | `norm` 1e-8 | deficit at 1e-8 |
|---|---|---|---|---|
| simw p=5 | 0.058 s | 0.040 s (6 it) | 0.046 s (12 it) | −1.7e-5 |
| simw p=10 | 0.114 s | 0.075 s | 0.087 s | −1.1e-4 |
| simw p=15 | 0.88 s | 0.142 s | 0.181 s | −2.9e-4 |
| simw p=20 | 4.51 s | 0.245 s | 0.348 s | −3.4e-3 |
| simw p=25 | 14.6 s | 0.469 s | 0.693 s | −5.3e-3 |
| simg p=15 | 0.081 s | 0.114 s | 0.161 s | −8.0e-4 |
| simg p=20 | 0.133 s | 0.204 s | 0.401 s | −1.9e-3 |
| simg p=25 | 0.376 s | 0.278 s | 0.473 s | −1.6e-3 |
| nhanes_cardio p=11 | 0.019 s | 0.009 s | 0.015 s | −3.5e-5 |
| simw p=50 | 88 s | fails | fails | — |
| simw p=100 | 696 s | fails | fails | — |
| simg p=50 | 20.9 s | fails | fails | — |
| simg p=100 | 529 s | fails | fails | — |
| nhanes_wide p=73 | 95.8 s | fails | fails | — |

**At p ≤ 25 `norm` is as fast as or faster than pystatistics CPU, and
reaches the same optimum.**
- On `simw` it is 1.3-1.5× (p=5) to 21-31× (p=25) faster.
- At p=25 it also beats MPS (0.9 s).
- On `simg` and NHANES the two are within a factor of about 2, either way.
- At criterion 1e-8, `norm`'s log-likelihood is higher by at most 5.3e-3
  absolute, about 2e-9 relative. Covariance agreement (relative Frobenius) is
  ≤ 1.0e-4 at 1e-4 (NHANES; ≤ 7.1e-5 on the simulated cells) and ≤ 5.4e-5 at 1e-8.
- So the paper's "faster than R" claims hold against R `mvnmle` only, not
  against R EM.

**Above 30 variables `norm` does not work.**
- `prelim.norm` codes each row's missingness pattern as the integer
  sum of 2^(j−1) over missing columns. Past 31 columns that code overflows R's
  integer range ("NAs introduced by coercion to integer range"), and patterns
  are merged at random.
- The resulting fits are garbage: at p=50, 10,000 iterations without
  convergence; at p=100 and on `nhanes_wide`, a stop after 2 iterations. The
  log-likelihood deficits run to 1e6-1e7 and the relative covariance error to
  about 1e5.
- The package's own startup message warns that it "does not work reliably
  when the number of variables exceeds 30". Its successor, `norm2`, has been
  archived from CRAN.
- Above p ≈ 30, neither CRAN EM option tested here (`mvnmle`, `norm`)
  produces a valid fit. pystatistics (CPU, MPS, CUDA) does.

The p ≥ 50 and `nhanes_wide` records are kept in the artifact, flagged by
their deficit, as the evidence for that limitation; they are not timing
comparisons.

## New: `nhanes_wide`, a wide real-data problem

The only real problem so far was `nhanes_cardio`, at p=11. `nhanes_wide` is a
real problem in the regime the GPU path is for.

- **Build:** `drivers/mvnmle/build_nhanes_wide.py` from 71 SHA-256-pinned CDC
  files (`nhanes_wide_pins.json`). Provenance, including every column, source
  file and exclusion, is in `nhanes_wide_provenance.json`.
- **Sample:** NHANES 2011-2012, 2013-2014, 2015-2016 and 2017-2018, adults
  aged 20 and over: n = 22,617.
- **Columns:** p = 73 laboratory, examination and exposure variables:
  - body measures and blood pressure;
  - complete blood count;
  - the standard biochemistry profile;
  - lipids, glycemia and insulin;
  - iron studies and CRP;
  - urine albumin and creatinine;
  - blood metals, urinary metals and PFAS;
  - cotinine.

  Concentrations are on the natural-log scale. Diastolic pressure 0 is
  treated as missing.
- **Exclusions (by design):**
  - Derived composites and near-duplicates: LDL (Friedewald), globulin,
    osmolality, hematocrit/MCH/MCHC, absolute cell counts and SI-unit copies,
    which would plant exact or near-exact linear dependencies.
  - Analytes floored at the detection limit in more than 40% of the rows they
    were measured on (8 columns).
- **Missingness:** 1,112 patterns, 26.1% of entries, and **no complete
  case**. The fasting, environmental and subsample panels are measured on
  disjoint random subsamples from 2013 on, and some analytes exist only in
  some cycles. Complete-case analysis is impossible here, not merely wasteful.
- **R `mvnmle` cannot fit it** (p > 50). `compare_r_wide_v822_forge.json`
  records the skip.
- The largest correlation is serum vs fasting plasma glucose, 0.980. They are
  two assays of one quantity; the pair is well-conditioned enough to fit, but
  an application might keep only one.

| engine | machine | iterations | converged | log-likelihood (standardized) | wall |
|---|---|---|---|---|---|
| CPU/FP64 | M5 Pro | 221 | yes | −205,890.670 | 71.1 s |
| CPU/FP64 | Forge (Ryzen 7600X) | 221 | yes | −205,890.670 (bit-identical) | 94.7 s |
| CUDA/FP32 | RTX 5070 Ti | 115 | yes | −205,939.280 (−48.6) | 14.9 s (both reps) |
| MPS/FP32 | M5 Pro | 109 | yes | −205,965.0 (−74.3) | 2.5 / 4.0 s (median 3.3) |

**Single precision is coarse on this panel.** On the simulated problems the
FP32 optimum is 1e-7 to 1e-4 relative from FP64. Here it is 2.4e-4 (CUDA) and
3.6e-4 (MPS), and the largest correlation differs from the FP64 fit by about
0.06. The 73 columns span many orders of physiological variability, and many
pairs are strongly dependent (blood-count percentages, the four obesity
measures, the metals), so the problem is much less well conditioned than the
simulated profiles.

**MPS FP32 fits of this panel are not reproducible run to run.** Six fits
were made on the M5 Pro: this artifact, four runs of the paper's
`use_case.py` (raw-unit columns, library defaults) and one informal trial fit. They took 76, 97, 101, 106, 108 and 109 iterations, with
log-likelihood deficits from 54 to 133 against FP64. The 101-iteration fit
stopped on an L-BFGS-B line-search failure (`ABNORMAL`), returned
`converged=False` and emitted a `ConvergenceWarning`. CUDA's two reps here are
identical to each other. The deterministic FP64 CPU fit is the reference for
this problem, and the GPU fit is a fast approximation to it. The paper should
present it that way and not quote one MPS run's iteration count as a property
of the method.

**Standard errors at p=73 cost more than the fit.** The observed information
has 2,774 parameters. On the M5 Pro it took 169 s on first access (from
`use_case.py`), against 71 s for the FP64 fit itself. This is an observation,
not a timed artifact.


## Numbers that move enough to change a claim

| Claim | v8.0.0 | v8.2.2 | Action for the paper |
|---|---|---|---|
| NHANES MPS iteration count | 25 | 28 | Update if cited (noise; CUDA unchanged at 26) |
| NHANES, "both GPUs within 5e-5 relative" | 5.0e-5 / 3.0e-5 | 5.0e-5 / 2.4e-5 | No change |
| MPS faster than CUDA, p = 50/100 | 2.5-4.1× | 2.4-4.3× | Update the range if cited |
| CPU vs R speedups | 104-321× / 712-1,083× / 135× | 105-325× / 731-1,092× / 139× | Update if cited (noise) |
| "Faster than R" | vs R `mvnmle` only | `norm` EM is 1.3-31× faster than CPU at p ≤ 25 (simw), and within ~2× on simg/NHANES; above p=30 `norm` fails | Restrict the speed claim to `mvnmle`; position the contribution as validity and scale beyond p ≈ 30, plus the GPU path |
| Wide real-data application | none | `nhanes_wide` (p=73, no complete case); FP32 coarse (2.4e-4 to 3.6e-4 relative), MPS non-reproducible | Add as the wide application; present FP64 as the reference, GPU as an approximation |

Everything else reproduces v8.0.0 to the bit (Forge, FP64) or within
run-to-run noise (MPS).
