# mice v8.2.1 — canonical evidence (all studies, one version)

Generated 2026-12-08 against `pip install pystatistics==8.2.1` (PyPI) by
`drivers/mice/`, with the same designs, seeds and commands as
[v8.2.0](mice-v8.2.0.md) and [v7.0.0](mice-v7.0.0.md). Artifacts:
`artifacts/mice/v8.2.1/runs/`. Every file's `env` block records
`pystatistics_version: 8.2.1` and `install_source: pypi`, except three
deliberate same-machine baselines that record the version they ran:
`scale_heterogeneity_mps_v810_baseline.json` (8.1.0),
`scaling_mps_v810_check.json` (8.1.0) and `scaling_mps_v820_check.json` (8.2.0).
The real-data extracts are unchanged (`artifacts/mice/v7.0.0/data/`; both hosts
record the same SHA-256).

**What changed in 8.2.1.** Only performance. 8.2.0's per-coefficient ridge
scale was computed by a separate pass over the n×k design
(`column_sumsq_safe(Xa)`), although the same values are the diagonal of the
`X'X` already formed. 8.2.1 reads `diag(X'X)` on both the CPU
(`methods/_linear.py`) and the GPU (`backends/_gpu_linreg.py`) paths. Draws
change only in the last floating-point bits.

**Status: complete.** Every v8.2.0 study was rerun at 8.2.1 on both hosts.

**Headline findings**

1. **The 8.2.0 CPU regression is gone.** On unchanged Forge hardware, x86 CPU
   `pmm` scaling is back to v7.0.0 (1.46 / 3.11 / 12.02 s vs 1.42 / 3.06 /
   11.91 s; 8.2.0 was 1.60 / 3.44 / 13.37 s), and the CPU-over-R ratios are back
   at the v7.0.0 level. Back to back on one Apple machine, 8.2.1 is within 1–4%
   of 8.1.0 and 8.2.0 is 8–16% slower (table below).
2. **Accuracy and validity are identical to 8.2.0**: gate coverage, validity
   coverage, ordinal recovery, agreement with R and the scale-heterogeneity
   study match to the reported precision.
3. **New finding, not caused by 8.2.1: the MPS backend is intermittently
   unstable on an M2 Max.** On the two real-data cells at n=50,000, GPU MICE
   sometimes stops with `ValidationError: GPU MICE produced non-finite
   imputations`. It happens under 8.1.0, 8.2.0 and 8.2.1 alike, and the same
   seed passes or fails from run to run. The M5 Pro (v7.0.0, v8.2.0) and CUDA
   never hit it. See "MPS instability on the M2 Max".

## Machines

- **Apple: Powerhouse, Mac Studio M2 Max (12 CPU cores, 96 GB), macOS 26.6.2.**
  **The Apple host changed** (v7.0.0 and v8.2.0 used an M5 Pro laptop): the
  Apple leg now runs on a headless server so it can run unattended. Python
  3.13.18, torch 2.14.1, numpy 2.5.2, scipy 1.18.1 (the M5 stack), in a
  micromamba environment; **R 4.4.3** with `mice` 3.19.0 from conda-forge
  (`mice` 3.19.0 is only built for R 4.4 there; v7.0.0 also used R 4.4.3, v8.2.0
  used R 4.6.2). `mps_matmul_canary()` returned `clean` (max deviation 9.5e-6)
  before the sweep. **Every Apple wall-clock time and ratio therefore moves for
  hardware reasons and is not comparable with v8.2.0's Apple column.** Use the
  same-machine checks below, or Forge, for before-and-after comparisons.
- **Forge (unchanged)**: AMD Ryzen 5 7600X + NVIDIA RTX 5070 Ti, Python
  3.11.14, torch 2.11.0.dev20251226+cu128 (CUDA 12.8), numpy 2.3.5; R 4.3.3 with
  `mice` 3.19.0. The environment differs from v8.2.0's only in pystatistics.
  Forge's R wall-clock times reproduce v8.2.0 to within 0.5%.

## Protocol

Unchanged: designs, timing rules (pystatistics times are the median of three
runs after one accelerator warm-up; R is one timed run on one BLAS thread),
"failures are data", the public real-data extracts. Each host ran its studies
strictly one after another. On Powerhouse each study waited until Time Machine
was idle and the 1-minute load was below 2.0 (the scheduled backup was paused
for the sweep).

**Harness change (vs miceforest only).** `run_miceforest.py` gained
`isolate=True`, and `generate_vs_miceforest.py` now runs the miceforest
**LightGBM `gpu` (OpenCL) arm in a fresh spawned process**
(`config.miceforest_gpu_isolated: true`). That device has never worked on Forge
(it raises `Unknown OpenCL Error` / `Out of Host Memory` at every size), but at
n=1,000,000, after four earlier failed OpenCL attempts in the same process, it
twice aborted the whole interpreter from native code (`terminate called without
an active exception`, exit 134) instead of raising, losing the study. Run alone
at 1M it raises normally; v8.2.0's run happened not to abort. The CPU arm and the
pystatistics arms are unchanged and still run in-process, so their timings stay
comparable (they match v8.2.0 to within 1.5%).

## The regression fix, same machine (Powerhouse M2 Max, `pmm` scaling design)

`scaling_mps_v810_check.json`, `scaling_mps_v820_check.json`,
`scaling_mps_v821.json`, run in one sweep with PyPI 8.1.0 / 8.2.0 / 8.2.1:

| n | 8.1.0 CPU | 8.2.0 CPU | 8.2.1 CPU | 8.1.0 MPS | 8.2.0 MPS | 8.2.1 MPS |
|---|---|---|---|---|---|---|
| 2,000 | 1.44 s | 1.67 s (+16%) | 1.50 s (+4%) | 0.98 s | 1.01 s | 0.99 s |
| 5,000 | 3.44 s | 3.72 s (+8%) | 3.45 s (+0%) | 0.93 s | 0.94 s | 0.96 s |
| 20,000 | 15.06 s | 16.60 s (+10%) | 15.17 s (+1%) | 1.16 s | 1.19 s | 1.16 s |

## Results (old = v8.2.0; Forge is the like-for-like comparison)

### Row scaling, numeric pmm (m=20, maxit=10, p=20) — `scaling_{mps,cuda}_v821.json`

| n | Apple CPU (M2) | MPS (M2) | x86 CPU | CUDA FP32 | CUDA FP64 |
|---|---|---|---|---|---|
| 2,000 | 1.50 s | 0.99 s (1.5×) | 1.46 s | 0.21 s (7.1×) | 0.21 s (6.8×) |
| 5,000 | 3.45 s | 0.96 s (3.6×) | 3.11 s | 0.21 s (15.0×) | 0.36 s (8.7×) |
| 20,000 | 15.17 s | 1.16 s (13.0×) | 12.02 s | 0.35 s (34.6×) | 1.16 s (10.3×) |

Old (Forge): x86 CPU 1.60/3.44/13.37 s, CUDA FP32 0.21/0.22/0.37 s, FP64
0.22/0.37/1.21 s. The CUDA paths are 0–5% faster here and 3–11% faster in the
R head-to-head below, consistent with the GPU side of the fix.

### Speedup over R mice (m=50, maxit=20) — `r_fidelity_{mps,cuda}_v821.json`

| n | method | x86 CPU/R | CUDA/R | Apple CPU/R | MPS/R |
|---|---|---|---|---|---|
| 1,000 | pmm | 7.0× | 63× | 5.7× | 13.1× |
| 1,000 | norm | 12.2× | 67× | 8.5× | 12.8× |
| 5,000 | pmm | 7.2× | 235× | 5.4× | 44.0× |
| 5,000 | norm | 14.3× | 237× | 9.7× | 39.6× |
| 20,000 | pmm | 10.0× | 460× | 7.0× | 111.8× |
| 20,000 | norm | 19.8× | 572× | 14.2× | 138.0× |

Forge old: x86 CPU 6.5/10.5/6.5/11.7/8.9/15.9× (v7.0.0
7.3/13.1/7.4/15.1/10.1/19.6×); CUDA 61/65/227/232/425/514× (v7.0.0
67/72/247/256/461/574×). R wall-clock on Forge 8.5/7.3/49.9/41.1/601/523 s
(unchanged); CUDA 0.135/0.109/0.212/0.173/1.31/0.92 s. R on Powerhouse (R 4.4.3,
M2) takes 7.3/6.5/45.0/37.2/534/466 s, 28–44% longer than on the M5 Pro with R
4.6.2, which raises every Apple ratio; the Apple ratios are not comparable with
v8.2.0's. CPU-vs-R fidelity is unchanged: maximum per-column Wasserstein-1
0.034–0.042 at n=1,000 and 0.008–0.009 at n=20,000 on both hosts.

### Correctness gate — `mice_gate_v821.json`, `mice_gate_v821_cuda.json`

| | CPU | MPS FP32 | CUDA FP32 | CUDA FP64 |
|---|---|---|---|---|
| Rubin coverage (40 reps, 200 checks) | 0.955 | 0.945 | 0.935 | 0.920 |
| fp32 gate covers truth (norm, pmm) | yes | yes | yes | yes |
| max pooled-estimate gap vs CPU | — | 0.011 | 0.021 | 0.011 |
| separated binary: imputed class-1 fraction | 0.510 | 0.492 | 0.494 | 0.494 |

Identical to v8.2.0 except the FP32 `pmm` estimate gap vs CPU (CUDA 0.011 →
0.021, MPS 0.004 → 0.007): last-bit changes in FP32 alter some matched donors.
The default `mice(data, seed=0)` call completes on both hosts.

### Ordinal ground truth (200 reps, n=2000, m=10) — `ordinal_truth_{cuda,mps}_v821.json`

| | recovery (TV) | sparse coverage | sparse bias |
|---|---|---|---|
| pystatistics CPU (x86) | 0.034 | 0.940 | −0.0000 |
| pystatistics CUDA | 0.034 | 0.925 | +0.0002 |
| R mice (Forge, R 4.3.3) | 0.033 | 0.905 | +0.0003 |
| pystatistics CPU (Apple) | 0.033 | 0.935 | +0.0000 |
| pystatistics MPS | 0.033 | 0.910 | −0.0001 |
| R mice (Apple, R 4.4.3) | 0.033 | 0.905 | +0.0003 |

Identical to v8.2.0 except CUDA sparse coverage 0.930 → 0.925 (one
replication). The Apple CPU and MPS values are identical on the M2 and the M5.
No failures.

### CPU-vs-R fidelity — `mice_compare_r_v821.json` (Apple), `..._forge.json`

Identical to v8.2.0 on both hosts to three decimals: Wasserstein-1 ≤ 0.045
(Apple) and ≤ 0.047 (Forge) on every column.

### Rubin validity by arm (500 reps) — `validity_v821.json`

Identical to v8.2.0 on every coefficient of every arm: MICE (CPU) slope
coverage 0.924–0.978 (mean 0.948); oracle, listwise and mean-imputation arms
0.946 / 0.949 / 0.002. No replication failed.

### Mixed-type synthetic (m=20, maxit=10) — `categorical_{mps,cuda}_v821.json`

| n | x86 CPU/R | CUDA/R (s) | Apple CPU/R | MPS/R (s) |
|---|---|---|---|---|
| 2,000 | 3.8× | 17.6× (0.70) | 3.0× | 11.6× (1.10) |
| 10,000 | 4.6× | 38.3× (1.50) | 3.3× | 48.6× (1.25) |
| 50,000 | 4.9× | 48.2× (6.47) | 3.3× | 82.6× (3.79) |

Forge unchanged from v8.2.0 within 1%. Agreement with R: Wasserstein ≤ 0.029 at
n=2,000 and ≤ 0.006 at n=50,000. No warnings.

### Real data (m=20, maxit=10) — `categorical_survey_{nhanes,brfss}_{cuda,mps}_v821.json`

| dataset | n | x86 CPU/R | CUDA/R (s) | R, x86 (s) | Apple CPU/R | MPS/R (s) | R, Apple (s) |
|---|---|---|---|---|---|---|---|
| NHANES | 10,000 | 4.0× | 45.4× (6.01) | 273 | 2.7× | 57.3× (5.17) | 296 |
| NHANES | 50,000 | 4.3× | 48.1× (30.2) | 1,451 | 3.0× | 18.6× (86.4) | 1,605 |
| BRFSS | 10,000 | 2.7× | 43.3× (10.2) | 442 | 1.6× | 39.9× (12.0) | 479 |
| BRFSS | 50,000 | 2.6× | 37.7× (59.5) | 2,246 | 1.6× | **failed** | 2,448 |

Forge is unchanged from v8.2.0 within 1%. On Powerhouse, the MPS run on BRFSS
n=50,000 failed with the non-finite-imputations `ValidationError` (see next
section); the CPU arm and R completed, and the record keeps the failure. MPS on
NHANES n=50,000 takes 80–86 s on the M2 (8.2.0 on the M2: 61–82 s; on the M5:
27 s), so that cell's ratio reflects the hardware. R completed every cell on
both hosts.

### MPS instability on the M2 Max (new)

Diagnostic log: `artifacts/mice/v8.2.1/diagnostics/m2_mps_gpu_stability.txt`.
The failing cell was rerun on Powerhouse, GPU only (`sc.fit_mice(...,
backend="gpu", repeats=1)`, the study's data, seed and settings), alternating
PyPI versions:

| cell | 8.2.1 | 8.2.0 | 8.1.0 |
|---|---|---|---|
| BRFSS, n=50,000 | 1 of 4 passed (+ the study run failed) | 1 of 4 passed | 0 of 1 |
| NHANES, n=50,000 | 4 of 4 passed (+ the study run passed) | 3 of 4 passed | — |

The failure predates 8.2.1 (8.1.0 has no ridge change and fails the same way)
and is non-deterministic at a fixed seed, so it comes from run-to-run variation
in FP32 MPS arithmetic on a problem near the edge of FP32 stability, not from
the release. CUDA FP32 and the M5 Pro's MPS completed both cells in every run so
far. The CPU backend is unaffected.

**Resolved in 8.2.2** (2026-12-15). The cause was a wrong FP32 matrix product
from torch 2.14.1's MPS backend feeding the `polyreg` Hessian; 8.2.2 recomputes
a failed FP32 `polyreg`/`logreg` factor in double precision on the host. With
PyPI 8.2.2 on Powerhouse (fresh environment, same cell and seed), BRFSS
n=50,000 on MPS completed 3 of 3 runs (56.3 / 57.1 / 63.0 s) and NHANES
n=50,000 1 of 1 (86.3 s); log appended to the diagnostic file. On Forge the fix
leaves the CUDA imputations bit-for-bit identical to 8.2.1 on both cells. The
tables in this report remain the 8.2.1 results.

### vs miceforest (m=5, 5 iterations) — `vs_miceforest_cuda_v821.json`, `vs_miceforest_brfss_cuda_v821.json`

| n (synthetic) | pystatistics CUDA | GPU mem | miceforest (CPU LightGBM) | ratio |
|---|---|---|---|---|
| 50,000 | 2.6 s | 0.14 GB | 20.2 s | 7.9× |
| 100,000 | 5.0 s | 0.26 GB | 28.7 s | 5.8× |
| 250,000 | 12.7 s | 0.63 GB | 55.6 s | 4.4× |
| 500,000 | 25.3 s | 1.24 GB | 97.1 s | 3.8× |
| 1,000,000 | 51.6 s | 2.45 GB | 181.0 s | 3.5× |

Unchanged from v8.2.0. miceforest's LightGBM `gpu` device failed at every size
(at 1M recorded as `process aborted (exit code -6)`; see Protocol). On BRFSS,
pystatistics CUDA takes 23.2 / 61.0 / 114.9 s at 100k / 250k / all 457,670 rows
(CPU 264.4 s at 100k); miceforest 6.0.5 again fails at every size on both
devices (`data must be finite`).

### vs MIDASpy (m=5, 20 epochs, [256,256]) — `vs_midas_cuda_v821.json`

Third-party code, unchanged. Best legs (s): synthetic 2.5 / 3.5 / 7.9 / 13.8 /
25.5, BRFSS 9.1 / 16.0 / 28.7 (v8.2.0: 3.3 / 3.7 / 7.8 / 12.8 / 25.5 and 7.8 /
16.9 / 28.6). The comparison stands as before; worst marginal TV unchanged. No
leg failed.

### Scale heterogeneity — `scale_heterogeneity_{mps,cuda}_v821.json`, `scale_heterogeneity_mps_v810_baseline.json`

| arm | coverage: intercept / x1 / x2 / x3 | relative bias x2 | nominal acc. | ordinal acc. |
|---|---|---|---|---|
| 8.1.0 CPU (M2) | 0.96 / 0.82 / **0.17** / 0.76 | +0.35 | 0.382 | 0.348 |
| 8.1.0 MPS (M2) | 0.95 / 0.84 / **0.19** / 0.77 | +0.35 | 0.384 | 0.347 |
| 8.2.1 CPU | 0.96 / 0.93 / 0.95 / 0.95 | −0.01 | 0.468 | 0.405 |
| 8.2.1 MPS (M2) | 0.94 / 0.93 / 0.95 / 0.96 | −0.01 | 0.470 | 0.403 |
| 8.2.1 CUDA (new) | 0.96 / 0.92 / 0.95 / 0.95 | −0.01 | 0.469 | 0.405 |
| R mice 3.19.0 | 0.95 / 0.93 / 0.95 / 0.95 | −0.02 | 0.474 | 0.406 |

Identical to v8.2.0 (and the 8.1.0 baseline identical to v8.2.0's, now on the
M2). This release adds the CUDA arm; it matches R as well. No replication
failed.

## Failures

- pystatistics: one, the MPS backend on BRFSS n=50,000 on the M2 Max
  (intermittent, pre-existing; see above). No other backend raised in any study.
- R `mice`: none.
- miceforest: as before, its GPU device on every synthetic size and both
  devices on BRFSS.

## Wall-clock per study (for the replication bundle)

| study | Apple (M2 Max) | Forge |
|---|---|---|
| scaling | 1.4 min | 1.0 min |
| gate | 18 s | 5 s |
| CPU-vs-R fidelity | 8 s | 2 s |
| R head-to-head | 26 min | 26 min |
| mixed-type synthetic | 13 min | 11 min |
| validity (500 reps, CPU only) | 5.2 min | — |
| ordinal ground truth | 15 min | 12 min |
| vs miceforest (synthetic) | — | 14 min |
| NHANES (10k + 50k) | 70 min | 52 min |
| BRFSS (10k + 50k) | 148 min | 101 min |
| vs miceforest (BRFSS) | — | 12 min |
| vs MIDASpy (synthetic + BRFSS) | — | 18 min |
| scale heterogeneity (with R; + 8.1.0 arm) | 17 + 8 min | 17 min |

## Reproduce

As for v8.2.0 with `v820` replaced by `v821` (commands in
`drivers/mice/README.md`); the Apple file names carry `_mps_`. The scale
heterogeneity study now also runs on Forge
(`--out .../scale_heterogeneity_cuda_v821.json --backends cpu,gpu`). The
same-machine regression check is the scaling command run once per PyPI version
in separate environments (8.1.0, 8.2.0, 8.2.1).
