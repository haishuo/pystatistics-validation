# mice v8.2.2 — canonical evidence (all studies, one version)

Generated 2026-12-15/16 against `pip install pystatistics==8.2.2` (PyPI) by
`drivers/mice/`, with the same designs, seeds, commands and machines as
[v8.2.1](mice-v8.2.1.md). Artifacts: `artifacts/mice/v8.2.2/runs/`. Every
file's `env` block records `pystatistics_version: 8.2.2` and
`install_source: pypi`, except the deliberate same-machine baseline
`scale_heterogeneity_mps_v810_baseline.json` (8.1.0). The real-data extracts are
unchanged (`artifacts/mice/v7.0.0/data/`; both hosts record the same SHA-256).

**What changed in 8.2.2.** Only the GPU `polyreg`/`logreg` path. When an FP32
factorization of the Newton Hessian fails, 8.2.2 recomputes that factor in
double precision on the host instead of giving up. This removes the
intermittent "GPU MICE produced non-finite imputations" failure that v8.2.1
recorded on the M2 Max (a wrong FP32 matrix product from torch 2.14.1's MPS
backend). On CUDA the fallback never fires in these studies.

**Status: complete.** Every v8.2.1 study was rerun at 8.2.2 on both hosts
(Powerhouse 21:42–02:55, Forge 21:36–02:00 local). Every study exited cleanly.

**Headline findings**

1. **The M2 MPS failure is gone.** BRFSS n=50,000 on MPS, which failed under
   8.2.1, completes: 63.0 s, 39.7× faster than R, maximum per-variable TV 0.025
   (CUDA on the same cell: 59.5 s, TV 0.025). No pystatistics backend failed in
   any study.
2. **Everything else is unchanged from 8.2.1.** Every non-timing value in every
   CUDA artifact, and in every Apple artifact except the NHANES n=50,000 MPS
   cell, is identical to v8.2.1. Timings agree within run-to-run noise (median
   ratio 8.2.2/8.2.1 between 1.00 and 1.03 per study).
3. **The one Apple cell that moved**, NHANES n=50,000 on MPS, changed its
   imputations (worst categorical TV against R 0.053 → 0.061; the other
   categorical and numeric columns shift in the third decimal) but not its time
   (86.1 s vs 86.4 s). That cell runs near the edge of FP32 stability on MPS, so
   the recompute path or MPS run-to-run variation alters some draws; 8.2.1 on
   the same seed also passed or failed from run to run. Only the MPS arm at
   n=50,000 changed: the CPU arm, n=10,000 and the CUDA file are identical to
   v8.2.1.

## Machines

Unchanged from v8.2.1:

- **Apple: Powerhouse, Mac Studio M2 Max (12 CPU cores, 96 GB), macOS 26.6.2**;
  Python 3.13.18, torch 2.14.1, numpy 2.5.2, scipy 1.18.1; R 4.4.3 with `mice`
  3.19.0. The 8.2.2 environment differs from 8.2.1's only in pystatistics.
  Time Machine was disabled for the sweep.
- **Forge**: AMD Ryzen 5 7600X + NVIDIA RTX 5070 Ti, Python 3.11.14, torch
  2.11.0.dev20251226+cu128 (CUDA 12.8), numpy 2.3.5; R 4.3.3 with `mice` 3.19.0.

## Protocol

Unchanged from v8.2.1, including the idle gate on Powerhouse (each study waits
until Time Machine is idle and the 1-minute load is below 2.0) and the spawned
process for miceforest's LightGBM `gpu` arm.

## Results (old = v8.2.1)

### Row scaling, numeric pmm (m=20, maxit=10, p=20) — `scaling_{mps,cuda}_v822.json`

| n | Apple CPU (M2) | MPS (M2) | x86 CPU | CUDA FP32 | CUDA FP64 |
|---|---|---|---|---|---|
| 2,000 | 1.50 s | 1.00 s (1.5×) | 1.45 s | 0.21 s (6.9×) | 0.21 s (6.9×) |
| 5,000 | 3.50 s | 0.95 s (3.7×) | 3.12 s | 0.21 s (14.9×) | 0.36 s (8.7×) |
| 20,000 | 15.26 s | 1.17 s (13.0×) | 12.04 s | 0.35 s (34.4×) | 1.16 s (10.4×) |

Old: Apple CPU 1.50 / 3.45 / 15.17 s, MPS 0.99 / 0.96 / 1.16 s; x86 CPU
1.46 / 3.11 / 12.02 s; CUDA FP32 0.21 / 0.21 / 0.35 s, FP64 0.21 / 0.36 /
1.16 s.

### Speedup over R mice (m=50, maxit=20) — `r_fidelity_{mps,cuda}_v822.json`

| n | method | x86 CPU/R | CUDA/R | Apple CPU/R | MPS/R |
|---|---|---|---|---|---|
| 1,000 | pmm | 7.0× | 62× | 5.7× | 13.1× |
| 1,000 | norm | 12.3× | 66× | 8.3× | 12.6× |
| 5,000 | pmm | 7.1× | 228× | 5.4× | 43.4× |
| 5,000 | norm | 14.3× | 231× | 9.3× | 39.1× |
| 20,000 | pmm | 9.9× | 460× | 7.1× | 112.8× |
| 20,000 | norm | 19.7× | 574× | 13.1× | 138.5× |

R wall-clock: Forge 8.5 / 7.3 / 49.8 / 41.1 / 600.5 / 525.0 s; Powerhouse
7.4 / 6.4 / 45.4 / 37.1 / 540.5 / 470.7 s. All within 3% of v8.2.1 (CUDA/R at
n=5,000 228–231× vs 235–237×, from R and GPU run-to-run noise). CPU-vs-R
fidelity identical to v8.2.1.

### Correctness gate, ordinal ground truth, CPU-vs-R fidelity, Rubin validity

`mice_gate_v822{,_cuda}.json`, `ordinal_truth_{cuda,mps}_v822.json`,
`mice_compare_r_v822{,_forge}.json`, `validity_v822.json`: **every value
identical to v8.2.1** (tables in [v8.2.1](mice-v8.2.1.md)). Gate Rubin coverage
CPU 0.955, MPS 0.945, CUDA FP32 0.935, CUDA FP64 0.920; ordinal recovery TV
0.033–0.034 on every arm; MICE (CPU) slope coverage 0.924–0.978 (mean 0.948).
No failures.

### Mixed-type synthetic (m=20, maxit=10) — `categorical_{mps,cuda}_v822.json`

| n | x86 CPU/R | CUDA/R (s) | Apple CPU/R | MPS/R (s) |
|---|---|---|---|---|
| 2,000 | 3.7× | 17.4× (0.71) | 3.0× | 11.1× (1.18) |
| 10,000 | 4.6× | 38.3× (1.51) | 3.4× | 46.3× (1.34) |
| 50,000 | 4.9× | 48.3× (6.47) | 3.3× | 81.9× (3.91) |

Imputations identical to v8.2.1 on both hosts; MPS times 1–8% longer, CUDA
within 2%.

### Real data (m=20, maxit=10) — `categorical_survey_{nhanes,brfss}_{cuda,mps}_v822.json`

| dataset | n | x86 CPU/R | CUDA/R (s) | R, x86 (s) | Apple CPU/R | MPS/R (s) | R, Apple (s) |
|---|---|---|---|---|---|---|---|
| NHANES | 10,000 | 4.0× | 45.2× (6.01) | 272 | 2.7× | 56.3× (5.35) | 301 |
| NHANES | 50,000 | 4.3× | 48.1× (30.2) | 1,453 | 2.9× | 19.0× (86.1) | 1,633 |
| BRFSS | 10,000 | 2.7× | 43.3× (10.2) | 441 | 1.6× | 40.7× (12.0) | 489 |
| BRFSS | 50,000 | 2.6× | 37.7× (59.5) | 2,241 | 1.6× | **39.7× (63.0)** | 2,501 |

BRFSS n=50,000 on MPS failed under 8.2.1 and completes here. Its worst-variable
TV against R is 0.025, matching CUDA (0.025) and close to CPU (0.018). The CUDA
column is bit-for-bit identical to v8.2.1. NHANES n=50,000 on MPS still takes
about 86 s on the M2, as under 8.2.1 (M5 Pro under v8.2.0: 27 s), so that
ratio reflects the hardware.

### vs miceforest (m=5, 5 iterations) — `vs_miceforest_cuda_v822.json`, `vs_miceforest_brfss_cuda_v822.json`

| n (synthetic) | pystatistics CUDA | GPU mem | miceforest (CPU LightGBM) | ratio |
|---|---|---|---|---|
| 50,000 | 2.6 s | 0.14 GB | 20.2 s | 7.9× |
| 100,000 | 5.0 s | 0.26 GB | 28.6 s | 5.8× |
| 250,000 | 12.7 s | 0.63 GB | 55.5 s | 4.4× |
| 500,000 | 25.4 s | 1.24 GB | 96.7 s | 3.8× |
| 1,000,000 | 51.5 s | 2.45 GB | 180.2 s | 3.5× |

Unchanged from v8.2.1 (within 1%). miceforest's LightGBM `gpu` device failed at
every size as before (at 1M, `process aborted (exit code -6)` in its isolated
process); the study completed. On BRFSS, pystatistics CUDA takes 23.2 / 61.0 /
114.9 s at 100k / 250k / all 457,670 rows (CPU 264.0 s at 100k); miceforest
6.0.5 fails at every size on both devices (`data must be finite`).

### vs MIDASpy (m=5, 20 epochs, [256,256]) — `vs_midas_cuda_v822.json`

Third-party code, unchanged. Best legs (s): synthetic 2.5 / 3.6 / 7.1 / 12.9 /
25.4, BRFSS 9.6 / 17.3 / 31.3 (v8.2.1: 2.5 / 3.5 / 7.9 / 13.8 / 25.5 and 9.1 /
16.0 / 28.7). At BRFSS 100k the fastest leg is now the CPU one (the two legs are
within noise). Worst marginal TV unchanged; no leg failed.

### Scale heterogeneity — `scale_heterogeneity_{mps,cuda}_v822.json`, `scale_heterogeneity_mps_v810_baseline.json`

Every value identical to v8.2.1, including the 8.1.0 baseline: 8.2.2 coverage
(intercept / x1 / x2 / x3) CPU 0.96 / 0.93 / 0.95 / 0.95, MPS 0.94 / 0.93 /
0.95 / 0.96, CUDA 0.96 / 0.92 / 0.95 / 0.95, against R 0.95 / 0.93 / 0.95 /
0.95; 8.1.0's x2 coverage 0.17 (CPU) / 0.19 (MPS). No replication failed.

## Failures

- pystatistics: none, on any backend, in any study.
- R `mice`: none.
- miceforest: as before, its GPU device on every synthetic size and both
  devices on BRFSS.

## Wall-clock per study

| study | Apple (M2 Max) | Forge |
|---|---|---|
| scaling | 1.2 min | 1.0 min |
| gate | 6 s | 5 s |
| CPU-vs-R fidelity | 5 s | 2 s |
| R head-to-head | 26 min | 26 min |
| mixed-type synthetic | 13 min | 11 min |
| validity (500 reps, CPU only) | 5.1 min | — |
| ordinal ground truth | 15 min | 12.5 min |
| vs miceforest (synthetic) | — | 14 min |
| NHANES (10k + 50k) | 72 min | 52 min |
| BRFSS (10k + 50k) | 149 min | 101 min |
| vs miceforest (BRFSS) | — | 11.5 min |
| vs MIDASpy (synthetic + BRFSS) | — | 18 min |
| scale heterogeneity (with R; + 8.1.0 arm) | 17 + 8 min | 18 min |

## Reproduce

As for v8.2.1 with `v821` replaced by `v822` (commands in
`drivers/mice/README.md`); the Apple file names carry `_mps_`.
