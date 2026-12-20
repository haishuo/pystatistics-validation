# drivers/mvnmle — canonical mvnmle evidence generators

These scripts regenerate the frozen artifacts under `artifacts/mvnmle/v<X.Y.Z>/`.
They were migrated out of `forward-cholesky-mvnmle-paper/code/` and re-based on the
shared harness `pystatsval`; the paper is now a downstream consumer (see its
`replication/vendor/` snapshot).

| script | job |
|---|---|
| `run_pystatistics.py` | fit + time `pystatistics.mvnmle.mlest` (cpu/gpu) → canonical record |
| `run_r_mvnmle.py` + `r_mvnmle_timing.R` | fit + time R `mvnmle::mlest` (the reference; p ≤ 50) |
| `compare_r_reproduce.py` | CPU-vs-R head-to-head; `--r-from` carries frozen R records forward when only the pystatistics side is regenerated |
| `bench_endtoend.py` | end-to-end GPU fits across surveys × p (Table 1 / CUDA + MPS); optional `backend`/`warmup` args run the same sweep on the FP64 CPU path, which is how a double-precision anchor for the FP32 optima is produced |
| `bench_endtoend_isolated.py` | runs `bench_endtoend.py` one (dataset, p) cell per process and merges the records — the form used for the frozen end-to-end and FP64-anchor artifacts from v7.0.0 on |
| `factorial_ablation.py` | trace × gradient per-evaluation factorial (Fig. 2) |
| `trace_backend_compare.py` | per-pattern trace-term microbenchmark (Fig. 3) |
| `raw_scale_default_fit.py` | default CPU fit of `nhanes_cardio` on its raw (unstandardized) columns — the only driver that exercises badly scaled input; run once per pinned version (from v8.0.0 on) |
| `se_lavaan_compare.py` + `se_lavaan.R` (via `lavaan_bridge.py`) | standard errors vs R lavaan (saturated model, FIML, `observed.information="h1"`) per parameter type, plus SEs re-evaluated at lavaan's point |
| `se_autodiff_check.py` | analytic observed information vs an exact torch-autodiff Hessian (fp64); also scores lavaan's `h1` and numerical `hessian` options |
| `se_coverage.py` | Monte Carlo coverage of the nominal 95% intervals (means, SDs, variances, covariances, correlations) under MAR, p ∈ {3,5} × n ∈ {100,500} |
| (shared) `se_datasets.py` | the four SE problems: `apple`, `missvals`, simulated `mar_scaled`, raw `nhanes_cardio` |
| `compare_norm.py` + `r_norm_em.R` | CPU-vs-R `norm` (Schafer's EM: `prelim.norm` + `em.norm`) on the same problems, at two EM criteria (1e-4, 1e-8); both optima scored by one NumPy observed-data log-likelihood, so `loglik_deficit` (pystatistics − norm) compares like with like. No dimension limit, unlike `mvnmle` (from v8.2.2 on) |
| `build_nhanes_wide.py` + `nhanes_wide_pins.json` | builds the `nhanes_wide` problem (NHANES 2011–2018 adults, 73 lab/exam/exposure columns, log scale for concentrations) from 71 SHA-256-pinned CDC files; documents every exclusion (derived composites, duplicates, detection-limit-floored analytes); writes the CSV, a provenance JSON and the store `.h5` (from v8.2.2 on) |
| `collinearity_screening.py` | census of columns replaced by the collinearity screen per (survey, p) — curation-only, no `pystatistics` (Setup §) |
| (shared) `../_shared/survey_io.py`, `curate.py` | survey `.h5` → curated MVN problem |

## Requirements (PyPI only — never a local pystatistics checkout)

```bash
pip install "pystatistics==6.0.1"           # the version being validated, from PyPI
pip install -e ../../../pystatistics/validation   # pystatsval harness
export DATASETS_ROOT=/path/to/survey/h5    # wvs.h5, gss.h5 (see PROVENANCE.md in the dataset store)
```

CPU + MPS run on a Mac; **CUDA numbers require Forge** (per Dev `OPERATIONS.md`).
On macOS set `KMP_DUPLICATE_LIB_OK=TRUE` (libomp double-init).

## Verified

`run_pystatistics` (cpu) vs `run_r_mvnmle` on WVS p=5 (pystatistics 3.18.0 from
PyPI): |Δloglik| = 3.3e-6, |Δσ_fro| = 1.4e-5, 56× faster — confirming the migrated
driver reproduces the agreement claim through `pystatsval`.
