# drivers/mice — canonical mice evidence generators

Native generators for the `mice` subsystem, built on the shared harness `pystatsval`.
They emit the canonical `validation-run/v1` schema directly (superseding the one-shot
`drivers/_bootstrap/convert_mice.py` bridge, which only flattened the paper's legacy
result format into `artifacts/mice/v3.16.3/`; it was removed once every study had a
native generator and is in git history). The gpu-mice paper is a downstream consumer of what these produce.

| script | job |
|---|---|
| `run_pystatistics.py` | fit + time `pystatistics.mice.mice` (cpu/gpu) → canonical record, incl. peak memory (via `pystatsval.measure`) |
| `run_r_mice.py` + `_r/mice_run.R` | fit + time R `mice` (the reference); returns timing record + per-column imputed values for fidelity |
| `generate_scaling.py` | end-to-end: synthetic MCAR sweep × backend → a serialized run file |
| (shared) `../_shared/dgp.py` | seeded data-generating processes (known-truth linear + mixed-type) and MCAR/MAR missingness |
| `mice_gate.py` | fp32 truth gate, Rubin coverage by backend, perfect-separation case, default invocation |
| `compare_r_reproduce.py` | CPU-vs-R distributional fidelity on a mixed pmm/logreg/polr problem |
| `generate_r_fidelity.py` | numeric head-to-head with R `mice`: wall-clock + speedups per backend, CPU-vs-R fidelity |
| `generate_validity.py` + `analysis.py` | Monte-Carlo Rubin coverage/bias by analysis arm (MICE, oracle, listwise, mean imputation) |
| `generate_ordinal_truth.py` | ordinal imputation scored against a known proportional-odds DGP with a sparse, quasi-separated category (pystatistics backends and R) |
| `generate_categorical.py` + `survey_mixed.py` | mixed-type scaling and per-backend R fidelity, on synthetic data or a survey file from the store (`surveys/<name>.h5`) |
| `generate_vs_miceforest.py` + `run_miceforest.py` | scale comparison against the LightGBM-based imputer miceforest; its LightGBM `gpu` (OpenCL) arm runs in a spawned process (since v8.2.1), because that device can abort the interpreter natively instead of raising |
| `generate_vs_midas.py` + `run_midas_leg.py` | due-diligence comparison against the deep-learning multiple imputer MIDASpy on the same cells as the miceforest study; the worker runs under MIDASpy's own environment (`--midas-python`) |
| `generate_scale_heterogeneity.py` + `_r/scale_heterogeneity.R` | categorical imputation (logreg/polyreg/polr) with predictors on very different scales, scored against R `mice` and a known DGP: Rubin coverage/bias of a pooled logistic regression and imputation accuracy; R's logged events are recorded (since 8.2.0) |
| `study_common.py` | shared plumbing for the `generate_*` studies: timed fit that returns the solution, R call that records a failure as data, env-stamped `validation-run/v1` writer |

## Requirements (PyPI only — never a local pystatistics checkout)

```bash
pip install "pystatistics==7.0.0"           # the version under validation, from PyPI
pip install -e ../../../pystatistics/validation   # pystatsval harness
# R: install.packages("mice")  (reference pinned at mice 3.19.0)
```

Every generator stamps the run with whatever version is imported (read from the
module, never from install metadata) and refuses a non-PyPI install (`--allow-editable` for
smoke tests only). CPU + MPS run on a Mac; **CUDA requires Forge** (Dev `OPERATIONS.md`).
On macOS set `KMP_DUPLICATE_LIB_OK=TRUE`.

```bash
python generate_scaling.py --out ../../artifacts/mice/v3.16.3/runs/scaling_cpu.json \
    --n 2000,5000,20000 --backends cpu,gpu --m 100 --maxit 10
```

## Verified

Against the locally-installed PyPI pystatistics (3.18.0) on synthetic data:
`run_pystatistics` (cpu) fits + times mice and captures peak memory; `run_r_mice`
shells out to R mice 3.19.0 and returns imputed values + elapsed — both emit valid
`validation-run/v1` records. Regenerating the canonical **3.16.3** artifacts (and the
GPU rows) needs a PyPI 3.16.3 env / Forge; the driver is ready for it.

## Every study has a native generator (since v7.0.0)

The r-fidelity, validity, ordinal ground-truth, categorical/survey and
vs-miceforest studies used to exist only as the gpu-mice paper's legacy
`bench_*.py` drivers (written against the pre-4.0 `mice(m=, maxit=, use_fp64=)`
API) and reached the canonical schema through that bridge.
They are now native `generate_*.py` scripts on the 4.0+ API. The designs (sizes,
`m`, `maxit`, seeds, repeats, warm-up) are the paper's, unchanged; what changed
is the envelope (`validation-run/v1`, env block from `pystatsval.device`, PyPI
guard) and that a raising backend or a failing R worker is written into the
record instead of aborting the sweep.

The v7.0.0 regeneration (`artifacts/mice/v7.0.0/runs/`, `reports/mice-v7.0.0.md`):

```bash
H=<host label>; O=../../artifacts/mice/v7.0.0/runs   # or a scratch dir
python generate_scaling.py     --out $O/scaling_<mps|cuda>_v700.json --n 2000,5000,20000 \
    --backends cpu,gpu[,gpu_fp64] --m 20 --maxit 10 --repeats 3 --seed 20260617 --host $H
python mice_gate.py            mice_gate_v700[_cuda]
python compare_r_reproduce.py  mice_compare_r_v700
python generate_r_fidelity.py  --out $O/r_fidelity_<mps|cuda>_v700.json --backends cpu,gpu --host $H
python generate_categorical.py --out $O/categorical_<mps|cuda>_v700.json --backends cpu,gpu --host $H
python generate_categorical.py --out $O/categorical_survey_<cses|gss>_<mps|cuda>_v700.json \
    --survey <cses|gss> --sizes 10000,50000 --backends cpu,gpu --host $H
python generate_validity.py    --out $O/validity_v700.json --replications 500 \
    --arms cpu,complete,listwise,mean --host $H
python generate_ordinal_truth.py --out $O/ordinal_truth_<mps|cuda>_v700.json --reps 200 \
    --backends cpu,gpu --host $H
python generate_vs_miceforest.py --out $O/vs_miceforest_cuda_v700.json --survey cses --host $H
```

`Rscript` on `PATH` must provide `mice` 3.19.0 and `jsonlite`; the survey runs
need `DATASETS_ROOT` (the `surveys/` namespace is registration-gated microdata
and is not redistributable); the miceforest run needs `miceforest` + `lightgbm`.
Run one command at a time on an idle machine: these are wall-clock measurements.
Unit tests for the reductions: `pytest tests/test_mice_studies.py`.
