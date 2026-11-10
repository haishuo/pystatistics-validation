# mvnmle v7.0.0 — canonical evidence (redistributable problem set)

Generated 2026-11-10 against `pip install pystatistics==7.0.0` (PyPI).
Problems as for v6.1.5: simulated survey profiles `simw`/`simg` (seeds
20260826/27, `drivers/_shared/mvn_sim.py`) + the `nhanes_cardio` extract.
Artifacts: `artifacts/mvnmle/v7.0.0/runs/`.

7.0.0 removes the inverse-Cholesky reference objective and
`solver='reference'`, replaces pattern grouping and the starting values with
independently written code, and adds a NumPy forward-Cholesky CPU path for
installs without PyTorch. No driver called the removed option.

## Machines

- **Apple side: Apple M5 Pro (48 GB), macOS 26.6.2**, Python 3.13.13,
  torch 2.14.1, numpy 2.5.2, scipy 1.18.1. This replaces the Apple M2 Max of
  v6.1.5, so every Apple timing changes for hardware reasons. torch moved from
  2.13.0 to 2.14.1 because the MPS strided-matmul misread is only mitigated
  from the 2.14 line on; `mps_matmul_canary()` returned `clean`
  (max deviation 2.2e-4) before and after the sweep.
- **Forge (unchanged)**: AMD Ryzen 5 7600X + NVIDIA RTX 5070 Ti, Python
  3.11.14, torch 2.11.0.dev20251226+cu128 (CUDA 12.8), numpy 2.3.5, scipy
  1.16.3; R 4.3.3, mvnmle 0.1-11.2.

## Protocol

As v6.1.5 (same arguments, repetitions and warm-up), with one change: the
end-to-end sweeps and FP64 anchors run **one process per (dataset, p) cell**
(`bench_endtoend_isolated.py`). Consequence: every FP64-anchor cell
(warm-up 0) now includes the library start-up, which is visible only at
p <= 10 (simw p=10 on Forge: 0.24 s; 0.10 s at v6.1.5 in a shared process).
A single-process rerun of the CUDA end-to-end sweep gave the same wall-clock
as the isolated one, so isolation does not move the GPU timings.

## Carried forward, not regenerated

- **R**: every R record. `compare_r_v700_forge.json` regenerates the
  pystatistics side on Forge and carries the R records unchanged from
  `compare_r_v615_forge.json` (`carried_from` on each; problems verified
  identical by n and pattern count). `compare_r_v615_forge_p25long.json` and
  `r_simw_p50_fail_v615_m2.json` are R-only and copied as they are.
- **`trace_backend_cuda.csv`**: torch-only, Forge torch build unchanged.
- **semopy p=25**: the censored record (9.5 h CPU, not repeated).
- **Dropped**: the Mac-side CPU-vs-R file (`compare_r_v615.json`); its R side
  ran on the M2 Max, which is no longer a benchmark machine. It stays frozen
  under `v6.1.5/`.

## Headlines

- **FP64 reproduces v6.1.5 on unchanged hardware.** On every Forge cell (simw
  p=5..100, simg p=15..100, NHANES) the log-likelihood agrees with v6.1.5 to at
  least 10 significant digits and the iteration count is identical. Wall-clock
  is 2-6% lower at p >= 20 (simw p=25: 14.7 s vs 15.5 s; p=100: 695 s vs 712 s).
- **CPU vs R** (one machine): relative |dloglik| 2e-11 (p=5) to 6e-6 (p=25);
  speedups 129-371x (p <= 20, warm), 152x at p=25 (R 2,238 s; CPU/FP64 14.7 s).
- **CUDA end-to-end**: same iteration and evaluation counts as v6.1.5; three of
  four log-likelihoods bit-identical, simg p=50 moved by 7e-8 relative. Wall
  6.4 / 24.0 / 2.3 / 26.3 s (v6.1.5: 7.2 / 28.2 / 3.0 / 29.3 s). Per-evaluation
  cost is unchanged (factorial), so the gain is in problem set-up. Repeats
  bit-identical.
- **Cross-backend agreement**: relative <= 2e-7 on every end-to-end cell,
  identical iteration counts per cell (7, 6, 11, 7). MPS (M5 Pro) 2.5 / 9.7 /
  0.9 / 6.0 s: faster than CUDA in every cell, by 2.5-4.4x. MPS repeat spread
  <= 2e-7 relative loglik, 6-12% wall.
- **NHANES panel**: the two GPUs no longer share an iteration count (MPS 28,
  CUDA 29; v6.1.5: 29 and 27); both within 2.5e-5 relative of the FP64 fit.
- **FP32 vs FP64** (identical problems): unchanged, 8-9e-5 relative (p=50) to
  2-8e-4 (p=100); Sigma error 0.6-0.8% Frobenius at p=50.
- **Synthetic conditioning sweep: changed, by design.** From kappa = 1e3 up the
  pairwise-complete correlation of these problems is indefinite, so the start
  is repaired, and 7.0.0 repairs it differently (correlation shrinkage instead
  of a diagonal ridge). FP64 optima are unchanged (to 1e-7 absolute through
  kappa = 1e6); the FP32 fits end closer to them: relative deficit 3e-5 (1e3),
  8e-5 (3e4, now converged), 8e-4 (1e5), 4e-3 (3e5), 4e-2 (1e6); v6.1.5: 5e-5,
  1e-4, 1e-3, 9e-3, 9e-2. Covariance error 0.5% -> 3.0% across the sweep
  (v6.1.5: 0.5% -> 2.6%). The FP32 fit at kappa = 1e6 now passes the default
  degeneracy check (refused at v6.1.5). kappa = 10 and 100 are unchanged.
- **Attribution (MPS, M5 Pro)**: batching 3.2-5.5x (obj) / 2.8-5.1x (grad);
  matmul inverse 23x on the objective at simw p=50 (4,006.24 -> 170.94 ms);
  closed-form gradient 19x atop it (3,890.46 -> 202.12 ms). Three factorial
  runs were taken; the first overlapped with other CPU work and read 5-8%
  slower on the large cells, the second and third agree to a few percent, and
  the second is the frozen one. CUDA: unchanged from v6.1.5.
- **Trace microbenchmark (MPS, M5 Pro)**: solve/blocked 41-129x across
  v=25-100; naive MPS-vs-CUDA solve gap at v=50 ~424x = ~92x software x ~4.6x
  hardware (M2 Max: ~840x = ~125x x ~7x).
- **semopy** (M5 Pro): simw p=10 65x slower, 12% covariance error; NHANES 82%
  covariance error.
