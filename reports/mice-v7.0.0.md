# mice v7.0.0 — canonical evidence (all studies, one version)

Generated 2026-11-11 against `pip install pystatistics==7.0.0` (PyPI) by
`drivers/mice/`. Artifacts: `artifacts/mice/v7.0.0/runs/` (results) and
`artifacts/mice/v7.0.0/data/` (the two public real-data extracts). Every file's
`env` block records `pystatistics_version: 7.0.0`, read from the imported
module, and `install_source: pypi`.

This is the first mice evidence set in which **every** study behind the
gpu-mice paper is regenerated at one release. At v6.0.1 only scaling, the gate
and the CPU-vs-R fidelity check had canonical generators; the other studies
were legacy 3.13–3.16 runs of the paper's own drivers.

**Status: complete.** Every study has been run at 7.0.0 on both hosts.

## Machines

- **Apple: M5 Pro (48 GB), macOS 26.6.2**, Python 3.13.18, torch 2.14.1, numpy
  2.5.2, scipy 1.18.1; R 4.4.3 with `mice` 3.19.0 (conda-forge, a throwaway
  environment). This replaces the M2 Max of the v6.0.1 Apple runs, so every
  Apple timing changes for hardware reasons as well as software ones.
  `mps_matmul_canary()` returned `clean` (max deviation 2.2e-4) before and
  after the sweep. All Apple timings were taken docked, on mains power.
- **Forge (unchanged)**: AMD Ryzen 5 7600X + NVIDIA RTX 5070 Ti, Python
  3.11.14, torch 2.11.0.dev20251226+cu128 (CUDA 12.8), numpy 2.3.5; R 4.3.3
  with `mice` 3.19.0.

## Protocol

Designs are the paper's, unchanged (sizes, `m`, `maxit`, seeds, repeats,
warm-up). pystatistics timings are medians of three runs after one accelerator
warm-up; R is one timed run. Deliberate changes from the legacy drivers:

1. **Native generators.** The R head-to-head, validity, ordinal ground truth,
   categorical and miceforest studies are new `generate_*.py` scripts on the
   4.0+ API (`n_imputations`, `max_iter`, `backend='gpu_fp64'`), writing
   `validation-run/v1`.
2. **Failures are data.** A backend that raises, or an R worker that exits
   non-zero, is written into the record and the sweep continues. Nothing failed
   in any run reported here (see "Failures").
3. **R is serial.** The R subprocess runs with one BLAS/OpenMP thread. The
   conda R on the Mac links a multithreaded OpenBLAS and was using about 3.5
   cores when first run; those runs were discarded and redone. Forge's R links
   the single-threaded reference BLAS, so the setting changes nothing there
   (the Forge R head-to-head, gate cross-check and synthetic categorical records
   predate the field and do not carry `blas_threads`).
4. **Real data is public.** The registration-gated GSS and CSES problems are
   retired. They are replaced by two curated extracts built from SHA-256-pinned
   CDC downloads by `build_public_surveys.py`: pooled NHANES adults 1999–2018
   (55,081 × 13) and BRFSS 2024 (457,670 × 14). GSS and CSES were not run at
   7.0.0, so the real-data rows have no like-for-like predecessor.

## Results (old = the paper's previous value: 6.0.1 for scaling/gate/fidelity, 3.13–3.16 otherwise)

### Row scaling, numeric pmm (m=20, maxit=10, p=20) — `scaling_{mps,cuda}_v700.json`

| n | Apple CPU | MPS | x86 CPU | CUDA FP32 | CUDA FP64 |
|---|---|---|---|---|---|
| 2,000 | 1.09 s | 1.19 s (0.9×) | 1.42 s | 0.20 s (7.0×) | 0.21 s (6.8×) |
| 5,000 | 2.52 s | 0.97 s (2.6×) | 3.06 s | 0.20 s (15.7×) | 0.35 s (8.8×) |
| 20,000 | 12.69 s | 1.27 s (10.0×) | 11.91 s | 0.35 s (34.6×) | 1.16 s (10.2×) |

Old: Apple (M2 Max) 1.55/3.67/16.76 s CPU, 1.56/1.72/1.74 s MPS (1.0/2.1/9.6×);
CUDA FP32 0.12/0.12/0.30 s (12/26/40×); FP64 0.16/0.30/1.11 s (8.9/10/11×).
Peak CUDA memory at n=20,000: 0.18 GB FP32 (unchanged), 0.32 GB FP64.

**The CUDA FP32 path is slower at 7.0.0 on unchanged hardware**: +0.08 s at
n ≤ 5,000 (0.12 → 0.20 s) and +0.05 s at n=20,000. The x86 CPU times are
unchanged (1.41/3.08/12.05 → 1.42/3.06/11.91 s), so the FP32 speedup falls from
12/26/40× to 7/16/35×. The three repeats agree to 1%, so this is not noise.

### Speedup over R mice (m=50, maxit=20) — `r_fidelity_{mps,cuda}_v700.json`

| n | method | x86 CPU/R | CUDA/R | Apple CPU/R | MPS/R |
|---|---|---|---|---|---|
| 1,000 | pmm | 7.3× | 67× | 6.1× | 6.5× |
| 1,000 | norm | 13.1× | 72× | 10.1× | 5.9× |
| 5,000 | pmm | 7.4× | 247× | 6.1× | 30.8× |
| 5,000 | norm | 15.1× | 256× | 12.2× | 26.9× |
| 20,000 | pmm | 10.1× | 461× | 6.8× | 92.4× |
| 20,000 | norm | 19.6× | 574× | 12.0× | 120.1× |

Old: x86 CPU 7.1/13.0/7.3/14.2/9.9/19.9×; CUDA 106/122/408/442/495/629×;
MPS 9.7/9.8/26.7/25.7/121.8/164.3×; Apple CPU "6–13×".
R wall-clock: Forge 8.5/7.3/49.9/41.0/599/522 s; Apple 6.0/5.3/36.1/29.4/450/375 s.
CUDA wall-clock: 0.127/0.101/0.202/0.160/1.30/0.91 s.
The CUDA ratios fall for the reason above (a larger fixed cost per call); the
x86 CPU ratios are unchanged. The MPS ratios fall at n=20,000 (122 → 92×,
164 → 120×) with a different Mac, a different R, and a different release all
changing at once, so no single cause can be assigned. On MPS at n=1,000 the GPU
is slower than the CPU backend for `norm` (0.90 s vs 0.53 s).
CPU-vs-R fidelity inside these runs: maximum per-column Wasserstein-1
0.031–0.042 at n=1,000, 0.007–0.008 at n=20,000.

### Correctness gate — `mice_gate_v700.json`, `mice_gate_v700_cuda.json`

| | CPU | MPS FP32 | CUDA FP32 | CUDA FP64 |
|---|---|---|---|---|
| Rubin coverage (40 reps, 200 checks) | 0.955 | 0.945 | 0.935 | 0.920 |
| fp32 gate covers truth (norm, pmm) | yes | yes | yes | yes |
| max pooled-estimate gap vs CPU | — | 0.011 | 0.012 | 0.011 |
| separated binary: imputed class-1 fraction | 0.489 | 0.488 | 0.491 | 0.491 |

Coverage is identical to v6.0.1. The separation fractions were 0.486–0.489;
the CUDA value moves to 0.491 (no collapse on any backend). All 200 interval
checks ran on every backend (the driver would hide a raising fit; none raised).

### Ordinal ground truth (200 reps, n=2000, m=10) — `ordinal_truth_{cuda,mps}_v700.json`

| | recovery (TV) | sparse coverage | sparse bias |
|---|---|---|---|
| pystatistics CPU (x86) | 0.033 | 0.925 | +0.0002 |
| pystatistics CUDA | 0.034 | 0.925 | +0.0003 |
| R mice (Forge, R 4.3.3) | 0.033 | 0.905 | +0.0003 |
| pystatistics CPU (Apple) | 0.033 | 0.940 | +0.0001 |
| pystatistics MPS | 0.033 | 0.925 | +0.0001 |
| R mice (Apple, R 4.4.3) | 0.033 | 0.905 | +0.0003 |

Old (Forge, 3.16.2): 0.033 / 0.034 / 0.033; coverage 0.93 / 0.93 / 0.91; bias
+0.0002 / +0.0003 / +0.0003. R failures: 0 of 200 on both hosts; no
pystatistics fit raised. R's scores are identical on the two hosts.

### CPU-vs-R fidelity — `mice_compare_r_v700.json` (Apple), `..._forge.json`

Apple: identical to v6.0.1 to three decimals (x0 0.028/0.044, |Δ| 0.016, W1
0.045; x1 0.005/0.027; x2 0.044/0.048; binary x3 0.007/0.005; ordered x4
0.056/0.057). The Forge cross-check agrees with R equally well but its
pystatistics imputed means differ from the Apple ones (x0 0.009 vs 0.028, x1
0.064 vs 0.042), so **the CPU backend's draws are not bit-identical across the
two hosts** (R's are). Within a host the CPU run is reproducible.

### Rubin validity by arm (500 reps) — `validity_v700.json`

MICE (CPU) slope coverage 0.938–0.960 (mean 0.947); complete-data oracle 0.946;
listwise 0.943–0.956; mean imputation 0.0003–0.004. No replication failed.
Old (3.13.0): MICE 0.94–0.96, mean imputation 0.00–0.004.

### Mixed-type synthetic (m=20, maxit=10) — `categorical_{mps,cuda}_v700.json`

| n | x86 CPU/R | CUDA/R (s) | Apple CPU/R | MPS/R (s) |
|---|---|---|---|---|
| 2,000 | 4.0× | 18.4× (0.67) | 3.4× | 8.8× (1.16) |
| 10,000 | 4.9× | 39.3× (1.48) | 3.9× | 31.4× (1.57) |
| 50,000 | 5.0× | 48.3× (6.45) | 3.3× | 57.9× (4.35) |

Old: x86 CPU 2.6/3.1/3.2×; CUDA 19.7/41.7/50.2× (0.6/1.4/6.3 s); MPS
0.8/3.3/6.7× (16.0/18.5/49.6 s); Apple CPU 2.2–2.4×.
**The MPS mixed-type path is an order of magnitude faster** (49.6 → 4.35 s at
n=50,000) and at that size is now faster than CUDA in wall-clock; the old
"MPS is modest, slower than R at the smallest size" no longer holds. The x86
CPU is also faster relative to R (3.2 → 5.0×). Per-column agreement with R
(Wasserstein for numeric, total variation for categorical) is ≤ 0.043 at
n=2,000 and ≤ 0.008 at n=50,000 on every backend.

### Real data (m=20, maxit=10) — `categorical_survey_{nhanes,brfss}_{cuda,mps}_v700.json`

| dataset | n | x86 CPU/R | CUDA/R (s) | R, x86 (s) | Apple CPU/R | MPS/R (s) | R, Apple (s) |
|---|---|---|---|---|---|---|---|
| NHANES | 10,000 | 3.9× | 45.5× (5.98) | 272 | 3.0× | 46.2× (5.01) | 232 |
| NHANES | 50,000 | 4.1× | 48.0× (30.1) | 1,446 | 2.5× | 45.6× (26.1) | 1,190 |
| BRFSS | 10,000 | 2.6× | 43.5× (10.1) | 441 | 1.7× | 17.5× (21.0) | 367 |
| BRFSS | 50,000 | 2.5× | 37.9× (59.1) | 2,237 | 1.4× | 17.8× (102.5) | 1,825 |

Each ratio is against R on the same host. R `mice` completed on every cell on
both hosts and no backend raised or warned. On NHANES the MPS backend is
slightly faster than CUDA in wall-clock; on BRFSS it is about half as fast
(21.0 vs 10.1 s, 102.5 vs 59.1 s). Agreement with R: on Forge, total variation
≤ 0.062 on every categorical column and Wasserstein ≤ 0.026 on every
standardized numeric column (CPU and CUDA); on the Apple host, total variation
≤ 0.073 and Wasserstein ≤ 0.037 (CPU and MPS). Every category keeps a non-zero
imputed share on every backend (smallest: BRFSS education "none/kindergarten",
0.1–0.3%). The MPS canary was clean before and after the Apple runs.

### vs miceforest (m=5, 5 iterations) — `vs_miceforest_cuda_v700.json`

| n (synthetic) | pystatistics CUDA | GPU mem | miceforest (CPU LightGBM) | ratio |
|---|---|---|---|---|
| 50,000 | 2.6 s | 0.14 GB | 20.1 s | 7.8× |
| 100,000 | 4.9 s | 0.26 GB | 28.4 s | 5.8× |
| 250,000 | 12.7 s | 0.63 GB | 55.2 s | 4.4× |
| 500,000 | 25.4 s | 1.24 GB | 96.7 s | 3.8× |
| 1,000,000 | 51.5 s | 2.45 GB | 180.2 s | 3.5× |

Old: 2.5/4.9/12.5/25.1/51.1 s; 20.3/28.9/56.2/99.1/187.2 s; 8.1/5.9/4.5/3.9/3.7×.
miceforest's LightGBM `gpu` device failed at every size, as before (OpenCL
error / out of host memory). 
On BRFSS (`vs_miceforest_brfss_cuda_v700.json`; 14 columns, the survey's own
nonresponse):

| n (BRFSS) | pystatistics CUDA | GPU mem | pystatistics CPU | miceforest |
|---|---|---|---|---|
| 100,000 | 23.1 s | 0.63 GB | 281.7 s | failed (CPU and GPU device) |
| 250,000 | 60.9 s | 1.55 GB | not run (by design above 100k) | failed |
| 457,670 (all rows) | 114.7 s | 2.81 GB | not run | failed |

**miceforest 6.0.5 does not complete on BRFSS at any size**, on either LightGBM
device: `ValueError: data must be finite, check for nan or inf values`. A
diagnostic rerun on a 20,000-row subsample places the error inside miceforest's
own mean-matching step (`_mean_match_nearest_neighbors` building a SciPy
`KDTree` over its candidate predictions) while imputing `education`, the
six-level ordered column whose rarest level holds 0.1% of respondents; the
input frame is the same finite-or-NaN frame pystatistics imputes. There is
therefore no miceforest time and no ratio for the real-data row. (At 3.16 the
replaced CSES study saw the same error on two subsamples but a completed
miceforest run on the full file, 342 s against 44 s.)

### vs MIDASpy (m=5, 20 epochs, [256,256]) — `vs_midas_cuda_v700.json`

MIDASpy 1.2.3 (TensorFlow 2.15.1, its own environment) on the same cells as the
miceforest study. Only MIDASpy is timed here; the pystatistics column repeats
the CUDA times above.

| dataset | n | MIDASpy best (s) | GPU b16 | CPU b16 | CPU b8192 | pystatistics CUDA (s) | worst marginal TV (best leg) |
|---|---|---|---|---|---|---|---|
| synthetic | 50,000 | 3.1 | 87.4 | 29.8 | 3.3 | 2.6 | 0.13 |
| synthetic | 100,000 | 3.5 | 168.1 | 61.4 | 6.3 | 4.9 | 0.28 |
| synthetic | 250,000 | 7.3 | skipped | skipped | 15.3 | 12.7 | 0.37 |
| synthetic | 500,000 | 12.8 | skipped | skipped | 31.3 | 25.4 | 0.36 |
| synthetic | 1,000,000 | 25.4 | skipped | skipped | 63.1 | 51.5 | 0.37 |
| BRFSS | 100,000 | 6.9 | 280.4 | 75.0 | 9.7 | 23.1 | 0.21 |
| BRFSS | 250,000 | 16.0 | skipped | skipped | 24.6 | 60.9 | 0.18 |
| BRFSS | 457,670 | 28.6 | skipped | skipped | 45.1 | 114.7 | 0.28 |

The best leg is the GPU with a training batch of 8192 in every row. MIDASpy is
faster than pystatistics CUDA at every size except 50,000 synthetic rows:
1.4–2.0× on synthetic data from 100,000 rows, 3.3–4.0× on BRFSS. At the
package's default batch of 16 its GPU leg is its slowest configuration and
loses to its own CPU. No leg failed; no output was non-finite. Default-batch
legs are skipped above 100,000 rows by design.

For reference, the paper's previous run of this study (August 2026, the
paper's legacy driver, CSES in place of BRFSS): MIDASpy best 3.3 / 4.4 / 6.8 /
14.0 / 25.8 s on the synthetic sizes, and 4.5 / 10.0 / 13.7 s against
pystatistics 4.6 / 12.3 / 19.8 s on CSES at 100k / 250k / 395k.

## Failures

None in pystatistics: no backend raised in any study, on either host. R `mice`
completed everywhere, including on every NHANES and BRFSS problem on both hosts. The recorded failures are all miceforest's: its GPU device on
the synthetic problems, and both devices on BRFSS at every size (finiteness
error in its mean matching, above).

## Wall-clock per study (for the replication bundle)

| study | Apple | Forge |
|---|---|---|
| scaling | 1.2 min | 1.0 min |
| gate | 15 s | 5 s |
| CPU-vs-R fidelity | 2 s | 2 s |
| R head-to-head | 21 min | 26 min |
| mixed-type synthetic | 10 min | 11 min |
| validity (500 reps, CPU only) | 3.8 min | — |
| ordinal ground truth | 12 min | 12 min |
| vs miceforest (synthetic) | — | 14 min |
| NHANES (10k + 50k) | 54 min | 52 min |
| BRFSS (10k + 50k) | 122 min | 104 min |
| vs miceforest (BRFSS) | — | 12 min |
| vs MIDASpy (synthetic + BRFSS) | — | 18 min |

## Reproduce

Commands are in `drivers/mice/README.md`. Rebuild the extracts with
`python drivers/mice/build_public_surveys.py --out <dir> --cache <dir>`; the
build is deterministic and was verified to reproduce the shipped
`nhanes_adults_1999_2018.csv.gz` byte for byte.
