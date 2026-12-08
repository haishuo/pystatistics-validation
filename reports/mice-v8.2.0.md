# mice v8.2.0 — canonical evidence (all studies, one version)

Generated 2026-12-08 against `pip install pystatistics==8.2.0` (PyPI) by
`drivers/mice/`, with the same designs, seeds and commands as
[v7.0.0](mice-v7.0.0.md). Artifacts: `artifacts/mice/v8.2.0/runs/`. The real-data
extracts are unchanged and are not duplicated: both hosts read
`artifacts/mice/v7.0.0/data/` (Forge a copy; both record the same extract SHA-256). Every file's `env`
block records `pystatistics_version: 8.2.0`, read from the imported module, and
`install_source: pypi`. The one exception is deliberate:
`scale_heterogeneity_v810_baseline.json` is the 8.1.0 arm of the new
scale-heterogeneity study and records `8.1.0`.

**What changed in 8.2.0.** The MICE conditional models became scale-equivariant
(issue #10): `norm`/`pmm` use a per-coefficient ridge `1e-5 * Diag(X'X)` solved in
equilibrated coordinates, and `logreg`/`polyreg`/`polr` carry a Normal(0, 2.5²)
slope prior in standardized units in place of the old scalar penalty. The
release also adds the `PYSTATISTICS_MICE_NAIVE` diagnostic switches, which are
off by default and were off in every run here.

**Status: complete.** Every v7.0.0 study was rerun at 8.2.0 on both hosts, plus
one new study (scale heterogeneity). Nothing failed in pystatistics.

**Headline findings**

1. **Accuracy and validity are unchanged where the data are on comparable
   scales.** The gate coverage is identical to three decimals, the validity
   coverage is identical for `norm` and within Monte Carlo noise for `pmm`, and
   agreement with R is at the same level everywhere.
2. **On heterogeneously scaled predictors the fix works.** In the new study,
   8.1.0 covers the small-scale coefficient 17–19% of the time; 8.2.0 covers it
   93–95%, the same as R.
3. **The CPU backend is 8–13% slower at 8.2.0.** This is a real regression
   introduced in 8.2.0, and its cause has been identified (see
   "Performance regression"). The CPU-over-R speedups in this report are
   correspondingly lower than at v7.0.0.

## Machines

- **Apple: M5 Pro (48 GB), macOS 26.6.2**: the same machine and Python stack as
  v7.0.0 (Python 3.13.18, torch 2.14.1, numpy 2.5.2). **R changed: R 4.6.2**
  with `mice` 3.19.0 (v7.0.0 used R 4.4.3), so every Apple R wall-clock time and
  every Apple ratio against R moves for that reason too. R on the Mac is 0.5–15% faster than at v7.0.0,
  depending on the problem. `mps_matmul_canary()` returned `clean` (max deviation
  4.3e-4) before and after the sweep.
- **Forge (unchanged)**: AMD Ryzen 5 7600X + NVIDIA RTX 5070 Ti, Python
  3.11.14, torch 2.11.0.dev20251226+cu128 (CUDA 12.8), numpy 2.3.5; R 4.3.3 with
  `mice` 3.19.0. Only the kernel patch level moved (6.8.0-147 → 151). Forge's R
  wall-clock times reproduce v7.0.0 to within 1%, so Forge is the clean
  host for before-and-after comparisons.

## Protocol

Unchanged from v7.0.0: the designs, the timing rules (pystatistics times are
the median of three runs after one accelerator warm-up; R is one timed run on
one BLAS thread), "failures are data", and the public real-data extracts. Each
host ran its studies strictly one after another.

## Performance regression in 8.2.0 (CPU backend)

On unchanged Forge hardware, the x86 CPU `pmm` scaling times rise 12–13% at every
size (1.42/3.06/11.91 → 1.60/3.45/13.37 s), and the three repeats agree to
within 2%. The R head-to-head shows the same pattern: the x86 CPU/R ratio for
`norm` falls from 13.1/15.1/19.6× to 10.5/11.7/15.9×. CUDA FP32 is 5–11%
slower; MPS scaling is flat.

**Bisection.** Rerunning the scaling design on the Mac with PyPI 8.1.0 and 8.2.0
back to back:

| n | 8.1.0 CPU | 8.2.0 CPU | 8.1.0 MPS | 8.2.0 MPS |
|---|---|---|---|---|
| 2,000 | 1.07 s | 1.19 s (+12%) | 1.02 s | 1.02 s |
| 5,000 | 2.52 s | 2.72 s (+8%) | 0.94 s | 0.96 s |
| 20,000 | 11.48 s | 12.88 s (+12%) | 1.09 s | 1.14 s |

The 8.1.0 CPU times match v7.0.0's, so the regression is in 8.2.0.

**Cause.** `methods/_linreg.py::bayes_linreg_draw` now computes the
per-coefficient ridge scale with `methods/_ridge.py::column_sumsq_safe(Xa)`. That
function makes a separate pass over the n×k design (`np.sum(X * X, axis=0)`,
allocating an n×k temporary). Those values are exactly the diagonal of `XtX`,
which the function has already computed one line earlier. Microbenchmarked at
k = 21, the extra pass costs 25%, 32% and 41% of a whole draw at
n = 1,600 / 4,000 / 16,000. That is more than the `X'X` product itself, which is
a BLAS call. Reading the diagonal of `XtX` (keeping the zero-column fallback)
should remove it. This changes the draws only in the last floating-point bits.
The GPU linear path (`_gpu_linreg.py`) was not profiled; its smaller CUDA
slowdown may have a similar cause.

## Results (old = v7.0.0)

### Row scaling, numeric pmm (m=20, maxit=10, p=20) — `scaling_{mps,cuda}_v820.json`

| n | Apple CPU | MPS | x86 CPU | CUDA FP32 | CUDA FP64 |
|---|---|---|---|---|---|
| 2,000 | 1.18 s | 1.10 s (1.1×) | 1.60 s | 0.21 s (7.6×) | 0.22 s (7.4×) |
| 5,000 | 2.83 s | 1.12 s (2.5×) | 3.45 s | 0.22 s (15.9×) | 0.37 s (9.4×) |
| 20,000 | 14.40 s | 1.20 s (12.0×) | 13.37 s | 0.37 s (36.0×) | 1.21 s (11.0×) |

Old: Apple CPU 1.09/2.52/12.69 s, MPS 1.19/0.97/1.27 s; x86 CPU 1.42/3.06/11.91 s,
CUDA FP32 0.20/0.20/0.35 s, FP64 0.21/0.35/1.16 s. The GPU speedups over CPU
*rise* slightly because the CPU denominator slowed (see above). The Apple CPU
time at n=20,000 in the sweep (14.40 s) is higher than in the bisection rerun
(12.88 s) on the same machine and release; the Mac CPU timings vary by about
10% between sessions.

### Speedup over R mice (m=50, maxit=20) — `r_fidelity_{mps,cuda}_v820.json`

| n | method | x86 CPU/R | CUDA/R | Apple CPU/R | MPS/R |
|---|---|---|---|---|---|
| 1,000 | pmm | 6.5× | 61× | 4.8× | 8.3× |
| 1,000 | norm | 10.5× | 65× | 7.4× | 7.7× |
| 5,000 | pmm | 6.5× | 227× | 5.4× | 18.5× |
| 5,000 | norm | 11.7× | 232× | 9.3× | 25.9× |
| 20,000 | pmm | 8.9× | 425× | 6.1× | 78.2× |
| 20,000 | norm | 15.9× | 514× | 10.0× | 103.1× |

Old: x86 CPU 7.3/13.1/7.4/15.1/10.1/19.6×; CUDA 67/72/247/256/461/574×;
Apple CPU 6.1/10.1/6.1/12.2/6.8/12.0×; MPS 6.5/5.9/30.8/26.9/92.4/120.1×.
R wall-clock: Forge 8.5/7.3/49.9/41.1/600/525 s (unchanged); Apple
5.1/4.5/34.0/26.4/415/365 s (R 4.6.2; was 6.0/5.3/36.1/29.4/450/375 s).
CUDA wall-clock: 0.139/0.112/0.220/0.177/1.41/1.02 s (was
0.127/0.101/0.202/0.160/1.30/0.91 s, +9–12%).
On Forge, R is unchanged, so the lower ratios come entirely from 8.2.0. On the
Mac, the faster R also lowers every ratio. MPS moved in both directions: it is
faster at n=1,000 (`pmm` 0.93 → 0.62 s, `norm` 0.90 → 0.58 s) and slower for
`pmm` at n=5,000 (1.17 → 1.84 s) and n=20,000 (4.87 → 5.31 s). The 8.1.0/8.2.0
bisection shows MPS scaling flat, so these shifts are not attributed to a cause.
CPU-vs-R fidelity: maximum per-column Wasserstein-1 0.034–0.042 at n=1,000 and
0.008–0.009 at n=20,000 (was 0.031–0.042 and 0.007–0.008).

### Correctness gate — `mice_gate_v820.json`, `mice_gate_v820_cuda.json`

| | CPU | MPS FP32 | CUDA FP32 | CUDA FP64 |
|---|---|---|---|---|
| Rubin coverage (40 reps, 200 checks) | 0.955 | 0.945 | 0.935 | 0.920 |
| fp32 gate covers truth (norm, pmm) | yes | yes | yes | yes |
| max pooled-estimate gap vs CPU | — | 0.011 | 0.011 | 0.011 |
| separated binary: imputed class-1 fraction | 0.510 | 0.492 | 0.494 | 0.494 |

Coverage is identical to v7.0.0. The separation fractions move (0.489–0.491 →
0.492–0.510) because `logreg` now carries the slope prior; no backend
collapses to one class.

### Ordinal ground truth (200 reps, n=2000, m=10) — `ordinal_truth_{cuda,mps}_v820.json`

| | recovery (TV) | sparse coverage | sparse bias |
|---|---|---|---|
| pystatistics CPU (x86) | 0.034 | 0.940 | −0.0000 |
| pystatistics CUDA | 0.034 | 0.930 | +0.0002 |
| R mice (Forge, R 4.3.3) | 0.033 | 0.905 | +0.0003 |
| pystatistics CPU (Apple) | 0.033 | 0.935 | +0.0000 |
| pystatistics MPS | 0.033 | 0.910 | −0.0001 |
| R mice (Apple, R 4.6.2) | 0.033 | 0.905 | +0.0003 |

Old: CPU 0.033/0.925 (x86), 0.033/0.940 (Apple); CUDA 0.034/0.925; MPS
0.033/0.925. Recovery is unchanged; sparse coverage moves within ±0.015
(binomial s.e. at 200 reps ≈ 0.017). R failures: 0 of 200 on both hosts. R's
scores are identical on both hosts and across R 4.4.3 → 4.6.2.

### CPU-vs-R fidelity — `mice_compare_r_v820.json` (Apple), `..._forge.json`

The imputed means move because the draws changed (Apple x0 0.028 → 0.035, x1
0.042 → 0.010; Forge x0 0.009 → 0.053, x1 0.064 → 0.029). Agreement with R is
at the v7.0.0 level: Wasserstein-1 ≤ 0.045 (Apple) and ≤ 0.047 (Forge) on every
column, against ≤ 0.057 and ≤ 0.052 at v7.0.0. As before, the two hosts' CPU
draws are not bit-identical.

### Rubin validity by arm (500 reps) — `validity_v820.json`

MICE (CPU) slope coverage 0.924–0.978 (mean 0.948; v7.0.0 0.924–0.970, mean
0.947). `norm` is identical to v7.0.0 except one coefficient (0.962 → 0.960);
the `pmm` values move by up to ±0.018 as matched donors change. The oracle,
listwise and mean-imputation arms do not involve pystatistics' imputation and
are identical (0.946 / 0.949 / 0.002). No replication failed.

### Mixed-type synthetic (m=20, maxit=10) — `categorical_{mps,cuda}_v820.json`

| n | x86 CPU/R | CUDA/R (s) | Apple CPU/R | MPS/R (s) |
|---|---|---|---|---|
| 2,000 | 3.8× | 17.3× (0.71) | 2.9× | 8.4× (1.09) |
| 10,000 | 4.7× | 38.3× (1.51) | 3.4× | 21.7× (2.03) |
| 50,000 | 4.9× | 48.2× (6.47) | 3.0× | 52.8× (4.40) |

Old: x86 CPU 4.0/4.9/5.0×; CUDA 18.4/39.3/48.3× (0.67/1.48/6.45 s); Apple CPU
3.4/3.9/3.3×; MPS 8.8/31.4/57.9× (1.16/1.57/4.35 s). Forge is unchanged within
5%. MPS at n=10,000 is slower (1.57 → 2.03 s; the repeats spread 1.82–2.15 s),
and the Apple ratios also fall because R 4.6.2 is 8–10% faster. Agreement with
R: total variation ≤ 0.019 and Wasserstein ≤ 0.022 at n=2,000; ≤ 0.003 and
≤ 0.006 at n=50,000 (unchanged).

### Real data (m=20, maxit=10) — `categorical_survey_{nhanes,brfss}_{cuda,mps}_v820.json`

| dataset | n | x86 CPU/R | CUDA/R (s) | R, x86 (s) | Apple CPU/R | MPS/R (s) | R, Apple (s) |
|---|---|---|---|---|---|---|---|
| NHANES | 10,000 | 4.0× | 45.5× (6.01) | 273 | 3.0× | 43.6× (5.16) | 225 |
| NHANES | 50,000 | 4.3× | 47.9× (30.2) | 1,447 | 2.5× | 43.6× (27.1) | 1,180 |
| BRFSS | 10,000 | 2.7× | 43.3× (10.2) | 442 | 1.8× | 24.3× (14.9) | 361 |
| BRFSS | 50,000 | 2.6× | 37.7× (59.4) | 2,240 | 1.5× | 18.1× (100.1) | 1,817 |

Old: CUDA/R 45.5/48.0/43.5/37.9×; MPS/R 46.2/45.6/17.5/17.8×; x86 CPU/R
3.9/4.1/2.6/2.5×. The real-data timings are essentially unchanged. The CPU here
is if anything slightly faster, because on these mixed-type problems the
categorical models dominate, not the linear draw. MPS on BRFSS at n=10,000 is
faster (21.0 → 14.9 s). R completed every cell on both hosts; no backend raised
or warned. Agreement with R: on Forge, total variation ≤ 0.077 and
Wasserstein ≤ 0.047 (v7.0.0: ≤ 0.062, ≤ 0.026); on the Apple host, ≤ 0.067 and
≤ 0.034 (v7.0.0: ≤ 0.073, ≤ 0.037). The largest values are again at n=10,000
and shrink at n=50,000.

### vs miceforest (m=5, 5 iterations) — `vs_miceforest_cuda_v820.json`, `vs_miceforest_brfss_cuda_v820.json`

| n (synthetic) | pystatistics CUDA | GPU mem | miceforest (CPU LightGBM) | ratio |
|---|---|---|---|---|
| 50,000 | 2.6 s | 0.14 GB | 20.1 s | 7.9× |
| 100,000 | 5.0 s | 0.26 GB | 28.5 s | 5.8× |
| 250,000 | 12.7 s | 0.63 GB | 55.4 s | 4.4× |
| 500,000 | 25.4 s | 1.24 GB | 98.1 s | 3.9× |
| 1,000,000 | 51.6 s | 2.45 GB | 183.7 s | 3.6× |

Unchanged from v7.0.0 (ratios 7.8/5.8/4.4/3.8/3.5×). miceforest's LightGBM `gpu`
device again failed at every size. On BRFSS, pystatistics CUDA takes 23.2 / 61.0 /
114.9 s at 100k / 250k / all 457,670 rows (CPU 265.7 s at 100k), and
**miceforest 6.0.5 again fails at every size on both devices** with the same
`data must be finite` error inside its mean matching.

### vs MIDASpy (m=5, 20 epochs, [256,256]) — `vs_midas_cuda_v820.json`

MIDASpy is third-party code and did not change. Best legs (s): synthetic
3.3 / 3.7 / 7.8 / 12.8 / 25.5, BRFSS 7.8 / 16.9 / 28.6 (v7.0.0: 3.1 / 3.5 / 7.3 /
12.8 / 25.4 and 6.9 / 16.0 / 28.6). At 50,000 synthetic rows the best leg is now
its CPU at batch 8192 (3.3 s; GPU 4.3 s). Against the pystatistics CUDA times
above, the comparison stands as at v7.0.0: MIDASpy is faster from 100,000
synthetic rows and on every BRFSS size. Its worst marginal TV is unchanged
(0.13–0.37 synthetic, 0.18–0.28 BRFSS). No leg failed.

### Scale heterogeneity (new) — `scale_heterogeneity_v820.json`, `scale_heterogeneity_v810_baseline.json`

Generator `generate_scale_heterogeneity.py` (R worker `_r/scale_heterogeneity.R`).
150 replications, n=600, m=10, maxit=10. Three correlated (ρ=0.3) standard-normal
latents are observed as predictors on scales 1000, 0.1 and 1. From them come a
binary `b` (logreg), a 3-class nominal `nom` (polyreg) and a 4-level ordinal
`ord` (polr), each 30% MCAR. Scored are coverage of the pooled logistic
regression of `b` on the predictors (true coefficients −0.3, 0.001, −10, 0.5)
and the share of imputed `nom`/`ord` cells that equal the held-out truth. The
scale of `x2` is 0.1, not 1e-3, because at 1e-3 R `mice` drops `x2` as a
near-constant predictor (300 logged events), which would leave no valid R
reference. At 0.1 R logged no events.

| arm | coverage: intercept / x1 / x2 / x3 | relative bias x2 | nominal acc. | ordinal acc. |
|---|---|---|---|---|
| 8.1.0 CPU | 0.96 / 0.82 / **0.17** / 0.76 | +0.35 | 0.382 | 0.348 |
| 8.1.0 MPS | 0.95 / 0.84 / **0.19** / 0.77 | +0.35 | 0.384 | 0.347 |
| 8.2.0 CPU | 0.96 / 0.93 / 0.95 / 0.95 | −0.01 | 0.468 | 0.405 |
| 8.2.0 MPS | 0.94 / 0.93 / 0.95 / 0.96 | −0.01 | 0.470 | 0.403 |
| R mice 3.19.0 (R 4.6.2) | 0.95 / 0.93 / 0.95 / 0.95 | −0.02 | 0.474 | 0.406 |

The 8.1.0 scalar penalty shrank the coefficient of the small-scale predictor.
The pooled analysis then under-covered it badly, and the categorical
imputations lost 6–9 points of accuracy. 8.2.0 is indistinguishable from R on
every measure. No replication failed in any arm. Runtime on the Apple host:
14 min with the R arm, 5 min for the 8.1.0 arm.

## Failures

None in pystatistics: no backend raised in any study, on either host. R `mice`
completed everywhere. As at v7.0.0, the recorded failures are all miceforest's
(its GPU device on the synthetic problems, both devices on BRFSS).

## Wall-clock per study (for the replication bundle)

| study | Apple | Forge |
|---|---|---|
| scaling | 1.2 min | 1.1 min |
| gate | 10 s | 5 s |
| CPU-vs-R fidelity | 3 s | 3 s |
| R head-to-head | 21 min | 27 min |
| mixed-type synthetic | 10 min | 11 min |
| validity (500 reps, CPU only) | 4.2 min | — |
| ordinal ground truth | 10 min | 12 min |
| vs miceforest (synthetic) | — | 14 min |
| NHANES (10k + 50k) | 53 min | 52 min |
| BRFSS (10k + 50k) | 116 min | 101 min |
| vs miceforest (BRFSS) | — | 12 min |
| vs MIDASpy (synthetic + BRFSS) | — | 19 min |
| scale heterogeneity (with R; + 8.1.0 arm) | 14 + 5 min | — |

## Reproduce

Commands are in `drivers/mice/README.md`; they are the v7.0.0 commands with
`v700` replaced by `v820`. The surveys read the v7.0.0 extracts
(`--curated artifacts/mice/v7.0.0/data/<file>`). The new study:

```sh
python drivers/mice/generate_scale_heterogeneity.py \
    --out artifacts/mice/v8.2.0/runs/scale_heterogeneity_v820.json --backends cpu,gpu
# 8.1.0 baseline, in a separate environment with pystatistics==8.1.0 from PyPI:
python drivers/mice/generate_scale_heterogeneity.py --no-r \
    --out artifacts/mice/v8.2.0/runs/scale_heterogeneity_v810_baseline.json
```
