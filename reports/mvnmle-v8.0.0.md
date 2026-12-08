# mvnmle v8.0.0 — canonical evidence (redistributable problem set)

Generated 2026-12-07/08 against `pip install pystatistics==8.0.0` (PyPI;
`install_source: pypi` checked with `pystatsval.device.require_pypi` on both
machines). Same problems, drivers, arguments and record schema as v7.0.0:
simulated survey profiles `simw`/`simg` (seeds 20260826/27,
`drivers/_shared/mvn_sim.py`) plus the `nhanes_cardio` extract.
Artifacts: `artifacts/mvnmle/v8.0.0/runs/`.

## Machines

Both machines and both software stacks are the same as v7.0.0, so every
difference below comes from the library.

- **Apple side: Apple M5 Pro (48 GB), macOS 26.6.2**, Python 3.13.18 (v7.0.0:
  3.13.13), torch 2.14.1, numpy 2.5.2, scipy 1.18.1, semopy 2.3.11.
  `mps_matmul_canary()` returned `clean` (max deviation 2.2e-4) before and
  after the sweep. Manifest: `env_traveler_v800.json`.
- **Forge**: AMD Ryzen 5 7600X + NVIDIA RTX 5070 Ti, Python 3.11.14, torch
  2.11.0.dev20251226+cu128 (CUDA 12.8), numpy 2.3.5, scipy 1.16.3, in a
  throwaway clone of the `gpumice` env with only pystatistics replaced.
  Manifest: `env_forge_v800.json`.
- `nhanes_cardio.h5` is byte-identical on both machines (sha256 `70b35262…`).

## Protocol

As v7.0.0: one process per (dataset, p) cell for the end-to-end sweeps and the
FP64 anchors (`bench_endtoend_isolated.py`), 2 timed reps after 1 warm-up for
GPU fits, and 1 rep with no warm-up for FP64 anchors. The CPU-vs-R
pystatistics side uses 3 reps after 1 warm-up. The factorial was taken once
(v7.0.0 took three and froze the second). The 3.5.1 batching baseline ran in a
separate PyPI env (`pystatistics==3.5.1`, same torch).

## Carried forward, not regenerated

- **R**: every R record. `compare_r_v800_forge.json` regenerates the
  pystatistics side on Forge and carries the R records from
  `v6.1.5/runs/compare_r_v615_forge.json` (`carried_from` on each). The driver
  refuses a carried record unless n and the pattern count match. R's result
  does not depend on the pystatistics version, and R and the Forge machine are
  unchanged. `compare_r_v615_forge_p25long.json` and
  `r_simw_p50_fail_v615_m2.json` are R-only and copied as they are.
- **`trace_backend_cuda.csv`**: torch-only, and the Forge torch build is
  unchanged. Copied from v7.0.0.
- **semopy p=25**: the censored record (9.5 h CPU, not repeated).

## Added

- **`raw_scale_nhanes_v700.json` / `raw_scale_nhanes_v800.json`**
  (`drivers/mvnmle/raw_scale_default_fit.py`, Apple CPU). Every other driver
  standardizes columns before fitting, so none of them exercises the
  badly-scaled-input path that 8.0.0 changed. This driver fits `nhanes_cardio`
  in raw units (column SDs 1.1 to 104) with library defaults, at 7.0.0 and at
  8.0.0, each from PyPI.
- **Standard-error evidence** (new in 8.0.0): `se_lavaan_v800.json`,
  `se_autodiff_v800.json` and `se_coverage_v800.json`. See "Inference
  (standard errors)" below.

## What changed from 7.0.0, and why

8.0.0 changes four things that can move numbers.

1. **Internal column standardization** (direct and EM): the optimizer now sees
   columns centred and scaled by their observed mean and SD, and the estimates
   are mapped back exactly.
2. **The direct-method `max_iter` default** rises from 100 to 500.
3. **`ConvergenceWarning`** is emitted when a fit returns `converged=False`.
4. **Inference**: `vcov` and standard errors are added. They are computed
   lazily, only when accessed, so no timing here includes them.

What that did to this evidence set:

- **The standard problems barely notice.** The drivers already pass unit-SD
  columns, so internal standardization only re-centres them.
  - FP64 (CPU) fits: identical iteration and function-evaluation counts on
    every cell, both machines. Log-likelihoods agree with v7.0.0 to at least
    11 significant digits (relative ≤ 5e-12). Σ agrees to ≤ 7e-9 relative
    Frobenius.
  - FP32 GPU fits: identical iteration and evaluation counts on every
    simulated cell, both GPUs. Log-likelihoods within FP32 noise of v7.0.0
    (CUDA ≤ 1.3e-7 relative at p ≥ 50; MPS ≤ 2.1e-7, inside its own repeat
    spread).
- **Fixed per-fit overhead at small p.** The standardization pass adds about
  10 ms. This is invisible at p ≥ 20 and visible on the smallest cells:
  - CUDA p=5/10: +17-24% (simw p=5: 54 → 64 ms).
  - CPU-vs-R pystatistics side, p ≤ 10 and simg: +5-24% (simw p=5: 46 →
    57 ms).
  - Forge FP64 anchors, p ≤ 15: +6-21%.
  - At p ≥ 20 the wall-clock moves −6% to +6% (noise) on both machines.
- **The `max_iter` default does not bind here.** Every driver either pins
  `max_iter=500` or fits problems that converge in ≤ 47 iterations. The
  CPU-vs-R side passes `max_iter=None`, so its limit rose from 100 to 500, but
  no cell came near either.
- **`nhanes_cardio` on the GPUs moves.** It is the one real-data problem, and
  its FP32 path takes a different route:
  - CUDA: 29 → 26 iterations.
  - MPS: 28 → 25 iterations.
  - The FP32 optima land slightly further from the (unchanged) FP64 optimum:
    relative deficit CUDA 2.5e-5 → 5.0e-5, MPS 2.4e-5 → 3.0e-5.
  - Σ error vs FP64: CUDA 0.25% → 0.43% Frobenius (fp32_gate record:
    0.25% → 0.43%).
  - MPS-vs-CUDA agreement on this cell: 8.7e-7 → 2.0e-5 relative.
  - All still well inside the FP32 tier, and both fits converged.
- **The synthetic conditioning sweep changes a lot.** These are the
  `fp32_gate` κ-dialed problems. They are not standardized by the driver, and
  their variances span 1/√κ to √κ, so 8.0.0's standardization reaches them
  directly. FP64 optima are unchanged to ≤ 7e-7 absolute through κ = 3e5
  (1.3e-5 at 1e6). The FP32 fits end much closer to them:

  | κ | FP32 relative deficit v7.0.0 → v8.0.0 | Σ error (Frobenius) | FP32 `converged` |
  |---|---|---|---|
  | 1e1 | 4.5e-5 → 4.0e-5 | 0.81% → 0.72% | T → T |
  | 1e2 | 2.6e-5 → 2.2e-5 | 0.42% → 0.36% | T → T |
  | 1e3 | 3.4e-5 → 2.2e-5 | 0.46% → 0.34% | T → T |
  | 1e4 | 5.0e-5 → 1.0e-5 | 1.09% → 0.14% | T → T |
  | 3e4 | 8.1e-5 → 4.1e-6 | 1.40% → 0.08% | **T → F** (line search ABNORMAL) |
  | 1e5 | 8.4e-4 → 3.9e-5 | 2.53% → 0.12% | **F → T** |
  | 3e5 | 4.3e-3 → 8.5e-4 | 2.90% → 0.51% | **F → T** |
  | 1e6 | 4.1e-2 → 6.3e-3 | 2.99% → 0.95% | **F → T** |
  | 1e7 | 2.1e-1 → 3.9e-2 (refused) | 3.01% → 1.21% | F → F |
  | 1e9 | 7.5e-1 → 4.7e-1 (refused) | 1.39% → 3.30% | F → F |

  - The accept/refuse boundary is unchanged: accepted through κ = 1e6,
    `SingularMatrixError` at 1e7 and 1e9.
  - The FP64 reference at κ = 3e5 now reports `converged=False` (it was
    `True`), with the same optimum to 7e-7 absolute.
  - The κ = 3e4 FP32 fit stops with an L-BFGS-B line-search failure at a point
    20× closer to the optimum than v7.0.0's converged fit. It is reported
    `converged=False`, and 8.0.0 warns.
  - On the standardized survey-profile problems in the same file (simw/simg
    p=15-50), the deficit and Σ error are unchanged to 3 digits.
- **Raw-scale NHANES default fit** (the new artifact, Apple CPU, FP64):
  - **7.0.0 default** (`max_iter=100`): `converged=False` after 100
    iterations, log-likelihood −142,797.936, **no warning emitted**.
  - **7.0.0 with `max_iter=500`**: converges in 241 iterations at
    −142,796.339.
  - **8.0.0 default**: converges in **26** iterations at −142,796.327 (0.011
    higher, relative 8e-8). With `max_iter=500` pinned the result is the same.
  - So standardization, not the larger limit, is what makes the default fit
    converge quickly; the larger limit alone would also have converged, after
    241 iterations.

## Inference (standard errors)

New in 8.0.0. `MVNSolution.vcov` is the inverse of the analytic observed
information of the observed-data likelihood, computed in float64 on the CPU.
Three new artifacts cover it, all Apple CPU, PyPI 8.0.0, R 4.6.2 + lavaan
0.7.4:

- `se_lavaan_v800.json` (`se_lavaan_compare.py` + `se_lavaan.R`):
  agreement with lavaan.
- `se_autodiff_v800.json` (`se_autodiff_check.py`): check against an exact
  autodiff Hessian.
- `se_coverage_v800.json` (`se_coverage.py`): interval coverage.

All three fit the same datasets (`se_datasets.py`):

- `apple` and `missvals`, as bundled with pystatistics.
- `mar_scaled`: simulated, n=300, p=4, column SDs 0.09 to 981, MAR on two
  columns driven by the fully observed one.
- `nhanes_cardio`: in raw units, n=5,569, p=11.

The driver sends each matrix to R, so both engines fit identical bytes.

### Agreement with lavaan

The lavaan reference is a saturated model (all intercepts, variances and
covariances free) fitted with `missing="ml"`, `estimator="ML"`,
`information="observed"`, `observed.information="h1"` (analytic) and
`fixed.x=FALSE`. Correlation SEs come from `standardizedSolution()`.

Maximum relative difference, pystatistics vs lavaan, each at its own optimum:

| dataset | means est / SE | variances est / SE | covariances est / SE | correlations est / SE | info. cond. |
|---|---|---|---|---|---|
| apple (n=18, p=2) | 5e-7 / 1.3e-6 | 2.7e-6 / 4.9e-6 | 1.9e-6 / 3.4e-6 | 2e-7 / 1.5e-6 | 4e3 |
| missvals (n=13, p=5) | 1.2e-6 / 5.9e-6 | 1.2e-5 / 2.2e-5 | 4.5e-5 / 2.1e-5 | 3.9e-5 / 1.6e-5 | 1e10 |
| mar_scaled (n=300, p=4) | 2.2e-6 / 4.9e-6 | 1.5e-5 / 3.0e-5 | 6.9e-5 / 1.9e-5 | 7.0e-5 / 1.4e-5 | 2e16 (units) |
| nhanes_cardio (n=5,569, p=11) | 1.3e-5 / 1.0e-5 | 2.8e-5 / **4.9e-5** | 4.3e-3* / 4.2e-5 | 4.3e-3* / 3.8e-5 | 9e8 |

\* A near-zero covariance (0.17 against an SE of 1.04). In SE units the
largest estimate difference anywhere is 0.004 SE (NHANES). SDs, derived from
the variance SEs with the same delta method, agree to 3.5e-5.

**The SE differences come from optimizer tolerance, not the SE formulas.** I
evaluated pystatistics' analytic information at lavaan's estimates, so both
engines were judged at one point. The SEs then agree to:

- ≤ 5e-12 relative on apple, mar_scaled and NHANES;
- 6e-9 on missvals, the nearly singular case.

The remaining gap, up to 4.9e-5 (NHANES variances), is the two optimizers
stopping at slightly different points. That is a little above the ≤ 2e-5
expected in the brief. On NHANES, lavaan's point is the marginally higher one:
3.5e-5 higher on a log-likelihood of about −1.4e5, after 969 lavaan
iterations against pystatistics' 26.

**Condition numbers.** "info. cond." is the condition number of the observed
information in the data's own units. mar_scaled's 2e16 comes from its
10⁸-wide spread of parameter scales, not from near-singularity, and it does
not degrade agreement.

### Exact-Hessian check (torch autodiff)

`se_autodiff_check.py` writes the observed-data log-likelihood independently
in torch, then takes its Hessian by reverse-mode autodiff in float64. Two
comparisons:

- **At pystatistics' estimate:** the analytic information matches the
  autodiff Hessian to ≤ 6e-12 of the largest entry, and the SEs to ≤ 9e-9
  (missvals). Elsewhere both are ≤ 4e-12.
- **At lavaan's estimate** (shared by both lavaan options, which differ only
  in their SEs), SE agreement with autodiff:

| dataset | pystatistics (analytic) | lavaan `h1` | lavaan `hessian` (numerical) |
|---|---|---|---|
| apple | 8e-16 | 4e-15 | 1.1e-8 |
| missvals (cond 1e10) | 6.6e-9 | 8.6e-9 | **0.31** (`cov[x4,x3]`) |
| mar_scaled | 2e-15 | 5e-15 | 5e-10 |
| nhanes_cardio | 2e-11 | 2e-11 | 6.7e-6 |

lavaan's `observed.information="hessian"` differentiates the gradient
numerically. On the nearly singular missvals fit it is off by up to 31%, so
it must not be used as a reference. Its `h1` option is exact.

### Coverage of nominal 95% intervals under MAR

**Design:**

- Cells: p ∈ {3, 5} × n ∈ {100, 500}.
- Column scales: (1, 0.1, 1000) for p=3; (1, 0.1, 10, 1000, 1) for p=5.
- Correlations 0.6^|i−j|.
- Column 0 is fully observed and drives MAR missingness in every other column:
  logistic, slope 1.5, realized marginal rates 0.20 / 0.30 / 0.40.
- 5,000 replications per cell from fixed `SeedSequence` children (seed
  20261208).
- Every replication converged and is used.
- Monte Carlo SE per parameter: 0.0031.

Coverage, min-max across the parameters of each type (mean in parentheses):

| cell | means (Wald) | SDs (log-scale Wald) | variances (Wald) | covariances (Wald) | correlations (Fisher z) |
|---|---|---|---|---|---|
| p=3, n=100 | 0.944-0.950 (0.946) | 0.941-0.948 (0.944) | **0.920-0.932** (0.928) | 0.933-0.943 (0.937) | 0.943-0.946 (0.945) |
| p=3, n=500 | 0.947-0.949 (0.948) | 0.946-0.955 (0.949) | 0.943-0.950 (0.946) | 0.945-0.947 (0.946) | 0.946-0.948 (0.947) |
| p=5, n=100 | 0.944-0.948 (0.946) | 0.941-0.945 (0.944) | **0.921-0.933** (0.929) | 0.932-0.953 (0.944) | 0.940-0.947 (0.944) |
| p=5, n=500 | 0.944-0.950 (0.948) | 0.943-0.952 (0.947) | 0.941-0.948 (0.945) | 0.944-0.954 (0.949) | 0.945-0.953 (0.949) |

How to read it:

- **Means, SDs and correlations** are within about 2 Monte Carlo SEs of 0.95
  in every cell, from n=100 up. Column scale makes no difference.
- **Variances (and covariances) at n=100** use symmetric Wald intervals on a
  skewed sampling distribution, and undercover by 2-3 points. This is the
  usual small-sample behaviour, not a defect in the SEs. It is gone at n=500.
  The log-scale SD interval on the same quantity already covers at n=100.
- If the paper reports variance intervals for small samples, it should say
  so, or point readers to `sd_conf_int`.

## Numbers that move enough to change a claim

Everything not listed here reproduces v7.0.0 within run-to-run noise.

| Claim (v7.0.0 wording) | v7.0.0 | v8.0.0 | Action for the paper |
|---|---|---|---|
| FP32 conditioning sweep: relative deficit at κ = 1e3 / 3e4 / 1e5 / 3e5 / 1e6 | 3e-5 / 8e-5 / 8e-4 / 4e-3 / 4e-2 | 2e-5 / 4e-6 / 4e-5 / 8e-4 / 6e-3 | **Rewrite**: an order of magnitude better from 1e4 up |
| FP32 conditioning sweep: covariance error across the sweep | 0.5% → 3.0% | 0.3% → 1.0% (accepted fits); 1.2-3.3% at the refused κ | **Rewrite** |
| FP32 conditioning sweep: `converged` pattern | converged through 3e4, not from 1e5 | converged through 1e4, **not at 3e4**, converged 1e5-1e6 | **Rewrite** if cited |
| NHANES: "both GPUs within 2.5e-5 relative of the FP64 fit" | 2.5e-5 / 2.4e-5 | **5.0e-5** (CUDA) / 3.0e-5 (MPS) | **Update** to "within 5e-5" |
| NHANES iteration counts | MPS 28, CUDA 29 | MPS 25, CUDA 26 | Update if cited |
| NHANES Σ error, FP32 vs FP64 (CUDA) | 0.25% | 0.43% | Update if cited |
| Raw-scale NHANES default fit | not converged in 100 iter (7.0.0) | converges in 26 (8.0.0) | New fact; cite the new artifact |
| CPU vs R speedup, simw p ≤ 20 (warm) | 129-371× | 104-321× | **Update** (small-p fixed overhead) |
| CPU vs R speedup, simg p = 15-25 | 873-1,246× | 712-1,083× | Update if cited |
| CPU vs R speedup, NHANES | 148× | 135× | Update if cited |
| CPU vs R speedup, simw p = 25 (R 2,238 s) | 152× (14.7 s) | 150× (14.9 s) | No change in substance |
| MPS faster than CUDA, p = 50/100 cells | 2.5-4.4× | 2.5-4.1× | Update the upper end |
| Cross-backend agreement, p = 50/100 cells | ≤ 2e-7 | ≤ 2.8e-7 | Update to "≤ 3e-7" (MPS run-to-run noise; the MPS repeat spread is 4.6e-7) |
| semopy NHANES: pystatistics vs semopy time | 4.72 s vs 3.97 s (semopy faster) | 0.78 s vs 4.12 s | **Do not cite** either: a single cold GPU call dominated by start-up |

Unchanged within noise, and safe to keep: CPU vs R relative |Δloglik|
(2e-11 at p=5 to 1.6e-6 at p=20, identical to v7.0.0), FP32 vs FP64 at
p = 50/100, the attribution factors, the trace microbenchmark, the CUDA
factorial, and semopy simw.

## Headlines

- **FP64 reproduces v7.0.0 on unchanged hardware.** On every Forge and Apple
  CPU cell (simw p=5..100, simg p=5..100, NHANES) the log-likelihood agrees
  with v7.0.0 to at least 11 significant digits and the iteration count is
  identical.
  - Forge wall-clock at p ≥ 20 is within 2% (simw p=25: 14.9 s; p=100:
    693 s).
  - Apple M5 Pro wall-clock at p ≥ 50 is within 6% (simw p=100: 387 s).
- **CPU vs R** (one machine, Forge):
  - Relative |Δloglik| from 2.4e-11 (p=5) to 1.6e-6 (p=20).
  - Speedups 104-321× (simw p ≤ 20, warm), 712-1,083× (simg p=15-25), 135×
    (NHANES), and 150× at simw p=25 (R 2,238 s; CPU/FP64 14.9 s).
- **CUDA end-to-end** (Forge):
  - Same iteration and evaluation counts as v7.0.0 on every simulated cell.
  - Log-likelihoods within 1.3e-7 relative.
  - Wall 6.4 / 24.1 / 2.4 / 26.3 s (v7.0.0: 6.4 / 24.0 / 2.3 / 26.3 s).
  - Repeats bit-identical.
- **Cross-backend agreement**: relative ≤ 2.8e-7 on every p=50/100 cell, with
  identical iteration counts per cell (7, 6, 11, 7).
  - MPS (M5 Pro): 2.5 / 9.5 / 0.93 / 6.4 s, faster than CUDA in every cell by
    2.5-4.1×.
  - MPS repeat spread ≤ 4.6e-7 relative log-likelihood, 2-5% wall.
- **NHANES panel**: MPS 25, CUDA 26 iterations. Both are within 5.0e-5
  relative of the FP64 fit, which is unchanged (26 iterations,
  −5,638.4266).
- **FP32 vs FP64** (identical problems), unchanged:
  - Relative deficit 8-9e-5 at p=50 and 2-8e-4 at p=100.
  - Σ error 0.6-0.8% Frobenius at p=50.
- **Synthetic conditioning sweep**: changed, by design (see the table above).
  - FP32 relative deficit: 2e-5 (κ = 1e3), 4e-6 (3e4), 4e-5 (1e5), 8e-4
    (3e5), 6e-3 (1e6).
  - Covariance error at most 1.0% across the accepted range.
  - Gate boundary unchanged: accepted through 1e6, refused at 1e7 and 1e9.
- **Attribution (MPS, M5 Pro)**:
  - Batching: 3.1-5.8× (objective), 2.9-5.1× (gradient).
  - Matmul inverse: 23× on the objective at simw p=50 (4,067.86 → 176.44 ms).
  - Closed-form gradient: 18× on top of it (3,882.92 → 216.16 ms).
  - Every cell is within 0-7% of v7.0.0's frozen factorial.
  - CUDA factorial: within 0-3% of v7.0.0.
- **Trace microbenchmark (MPS, M5 Pro)**:
  - solve/blocked 41-133× across v=25-100.
  - The naive MPS-vs-CUDA solve gap at v=50 is ~419×.
- **semopy** (M5 Pro):
  - simw p=10: 69× slower than pystatistics, 12% covariance error.
  - NHANES: 82% covariance error (the timing is not a benchmark; see the
    table above).
