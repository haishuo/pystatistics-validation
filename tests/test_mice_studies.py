"""Tests for the mice study generators' reductions (``drivers/mice``).

The coverage, recovery and fidelity numbers the mice reports quote all pass
through a handful of small functions: the OLS + Rubin pooling helpers
(``analysis``), the ordinal ground-truth scoring (``generate_ordinal_truth``),
and the R-fidelity metrics (``generate_categorical`` / ``generate_r_fidelity``).
They are tested directly against known answers.

Needs pystatistics importable (any version with the 4.0+ ``pool`` signature);
the module is skipped otherwise. No R, GPU or dataset store is required.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
pytest.importorskip("pystatistics")
pytest.importorskip("pystatsval")

_DRIVERS = Path(__file__).resolve().parent.parent / "drivers"
for _p in (_DRIVERS / "mice", _DRIVERS / "_shared"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import study_common as sc  # noqa: E402
from analysis import (  # noqa: E402
    fit_ols, listwise, mean_impute, pool_mice_ols, single_fit_arm,
)
from dgp import default_beta, impose_mcar, make_complete  # noqa: E402
import generate_categorical as gc  # noqa: E402
import generate_ordinal_truth as ot  # noqa: E402
import generate_r_fidelity as rf  # noqa: E402
import generate_validity as gv  # noqa: E402


# ---- analysis -------------------------------------------------------------
def test_fit_ols_recovers_truth():
    d = make_complete(20_000, 5, seed=1)
    beta, var, df = fit_ols(d.matrix)
    assert df == 20_000 - 6
    np.testing.assert_allclose(beta, d.beta, atol=0.05)
    assert np.all(var > 0)


def test_single_fit_ci_brackets_estimate():
    arm = single_fit_arm(make_complete(2_000, 4, seed=2).matrix)
    assert np.all(arm.ci_low < arm.estimate)
    assert np.all(arm.estimate < arm.ci_high)
    assert np.all(np.isnan(arm.fmi))            # single fit -> no FMI


def test_mean_impute_and_listwise_remove_nans():
    miss = impose_mcar(make_complete(1_000, 4, seed=3).matrix, rate=0.3, seed=4)
    assert np.isnan(mean_impute(miss)).sum() == 0
    lw = listwise(miss)
    assert np.isnan(lw).sum() == 0
    assert lw.shape[0] < miss.shape[0]


def test_oracle_coverage_is_about_95_percent():
    """Complete-data CIs must cover the truth ~95% of the time; if this drifts,
    no arm's coverage number can be trusted."""
    truth = default_beta(4)
    reps = 300
    covered = np.zeros(len(truth))
    for r in range(reps):
        arm = single_fit_arm(make_complete(400, 4, seed=1000 + r).matrix)
        covered += (arm.ci_low <= truth) & (truth <= arm.ci_high)
    assert np.all(covered / reps > 0.90)


def test_pool_mice_ols_returns_finite_vectors():
    miss = impose_mcar(make_complete(1_000, 4, seed=5).matrix, rate=0.2, seed=6)
    _, sol = sc.fit_mice(miss, backend="cpu", m=5, maxit=3, seed=7,
                         capture_memory=False)
    arm = pool_mice_ols(sol.completed_datasets(), dfcom=miss.shape[0] - 5)
    assert arm.estimate.shape == (5,)           # p + 1 coefficients
    assert np.all(arm.se > 0)
    assert np.all(arm.ci_low < arm.estimate) and np.all(arm.estimate < arm.ci_high)
    assert np.all(np.isfinite(arm.fmi))


def test_pool_mice_ols_zero_between_variance_matches_single_fit():
    """m identical completed datasets -> B = 0 -> the pooled estimate and SE are
    the single-fit ones."""
    d = make_complete(500, 3, seed=8).matrix
    arm = pool_mice_ols([d, d, d], dfcom=d.shape[0] - 4)
    beta, var, _ = fit_ols(d)
    np.testing.assert_allclose(arm.estimate, beta, rtol=1e-12)
    np.testing.assert_allclose(arm.se, np.sqrt(var), rtol=1e-10)


# ---- validity -------------------------------------------------------------
def test_validity_aggregate_counts_coverage():
    truth = np.array([0.0, 1.0])
    from analysis import ArmEstimate
    nan = np.full(2, np.nan)
    ests = [ArmEstimate(np.array([0.0, 1.0]), np.ones(2), truth - 1, truth + 1, nan),
            ArmEstimate(np.array([0.2, 3.0]), np.ones(2), np.array([-1.0, 2.0]),
                        np.array([1.0, 4.0]), nan)]
    agg = gv.aggregate(truth, ests)
    assert agg["coverage"] == [1.0, 0.5]
    assert agg["coverage_slopes_mean"] == 0.5
    np.testing.assert_allclose(agg["bias"], [0.1, 1.0])
    assert agg["mean_fmi"] == [None, None]


def test_validity_replication_seed_is_deterministic_and_distinct():
    seeds = [gv.replication_seed(r) for r in range(5)]
    assert seeds[0] == sc.BASE_SEED + 1000
    assert len(set(seeds)) == 5


def test_validity_mar_leaves_driver_observed():
    d = make_complete(2_000, gv.P, seed=11, rho=gv.RHO)
    miss = gv.impose(d, "mar", 12)
    assert not np.isnan(miss[:, d.p]).any()     # driver column fully observed
    assert np.isnan(miss[:, 0]).any()
    with pytest.raises(ValueError):
        gv.impose(d, "mnar", 12)


# ---- ordinal ground truth -------------------------------------------------
def test_category_probs_are_valid_distributions():
    P = ot._category_probs(np.linspace(-5, 5, 50))
    assert P.shape == (50, ot.K)
    np.testing.assert_allclose(P.sum(axis=1), 1.0, atol=1e-12)
    assert np.all(P >= 0)
    assert P[-1, ot.SPARSE] > P[0, ot.SPARSE]


def test_sample_dgp_is_deterministic_and_covers_all_levels():
    a = ot._sample_dgp(20_000, np.random.default_rng(7))
    b = ot._sample_dgp(20_000, np.random.default_rng(7))
    for u, v in zip(a, b):
        np.testing.assert_array_equal(u, v)
    assert np.unique(np.rint(a[2]).astype(int)).size == ot.K


def test_rubin_ci_no_between_variance_is_wald():
    n = 2000
    qbar, lo, hi = ot._rubin_ci(np.full(10, 0.05), n)
    half = 1.96 * np.sqrt(0.05 * 0.95 / n)
    assert qbar == 0.05
    np.testing.assert_allclose([lo, hi], [0.05 - half, 0.05 + half], atol=1e-12)
    _, lo_s, hi_s = ot._rubin_ci(np.array([0.02, 0.04, 0.05, 0.06, 0.08] * 2), n)
    assert (hi_s - lo_s) > (hi - lo)            # between-imputation variance widens


def test_impose_mar_masks_y_and_x1_only():
    rng = np.random.default_rng(3)
    x1, x2, y = ot._sample_dgp(5000, rng)
    X, miss_y = ot._impose_mar(x1, x2, y, rng)
    assert np.isnan(X[:, 0]).any() and np.isnan(X[:, 2]).any()
    assert not np.isnan(X[:, 1]).any()
    np.testing.assert_array_equal(miss_y, np.isnan(X[:, 2]))


def test_score_perfect_recovery_is_zero_tv():
    rng = np.random.default_rng(11)
    x1, x2, y = ot._sample_dgp(4000, rng)
    _, miss_y = ot._impose_mar(x1, x2, y, rng)
    true_masked = y[miss_y]
    s = ot._score(np.tile(true_masked, (10, 1)), true_masked, y[~miss_y],
                  n=len(y), pi_true=float((y == ot.SPARSE).mean()))
    assert s["tv_to_truth"] < 1e-12
    assert s["sparse_covered"] is True


def test_score_collapsed_imputation_is_penalised():
    """Imputing every masked cell as category 0 must show up as a large TV and a
    negative sparse-category bias — the collapse the study exists to detect."""
    rng = np.random.default_rng(12)
    x1, x2, y = ot._sample_dgp(4000, rng)
    _, miss_y = ot._impose_mar(x1, x2, y, rng)
    true_masked = y[miss_y]
    s = ot._score(np.zeros((10, true_masked.size)), true_masked, y[~miss_y],
                  n=len(y), pi_true=float((y == ot.SPARSE).mean()))
    assert s["tv_to_truth"] > 0.3
    assert s["bias_by_cat"][ot.SPARSE] < 0


# ---- R-fidelity metrics ---------------------------------------------------
def test_categorical_fidelity_identical_and_disjoint():
    kinds = ("numeric", "ordered")
    same = {0: np.array([0.0, 1.0, 2.0]), 1: np.array([0.0, 1.0, 1.0, 2.0])}
    r = {"x0": np.array([0.0, 1.0, 2.0]), "x1": np.array([0.0, 1.0, 1.0, 2.0])}
    fid = gc.fidelity(same, r, kinds)
    assert fid["x0"]["wasserstein"] == 0.0 and fid["x0"]["mean_abs_diff"] == 0.0
    assert fid["x1"]["tv_distance"] == 0.0
    disjoint = gc.fidelity({1: np.zeros(4)}, {"x1": np.full(4, 2.0)}, kinds)
    assert disjoint["x1"]["tv_distance"] == 1.0
    assert gc.fidelity({1: np.zeros(4)}, {}, kinds) == {}   # no R values -> no entry


def test_category_spread_reports_levels_and_skips_numeric():
    spread = gc.category_spread({0: np.array([0.1, 0.2]), 1: np.array([0, 0, 1, 2.0])},
                                ("numeric", "categorical"))
    assert list(spread) == ["x1"]
    assert spread["x1"]["levels"] == [0, 1, 2]
    np.testing.assert_allclose(spread["x1"]["props"], [0.5, 0.25, 0.25])


def test_r_fidelity_compare_columns_shift():
    ours = {2: np.arange(100, dtype=float)}
    cmp = rf.compare_columns(ours, {"x2": np.arange(100, dtype=float) + 3.0})
    np.testing.assert_allclose(cmp["x2"]["mean_abs_diff"], 3.0)
    np.testing.assert_allclose(cmp["x2"]["wasserstein"], 3.0)


# ---- shared plumbing ------------------------------------------------------
def test_resolve_device_cpu_only_and_is_gpu():
    assert sc.resolve_device(["cpu"]) == "cpu"
    assert sc.is_gpu("gpu") and sc.is_gpu("gpu_fp64") and not sc.is_gpu("cpu")


def test_fit_mice_propagates_failure():
    """A fit that cannot run must raise, not return a placeholder."""
    with pytest.raises(Exception):
        sc.fit_mice(np.full((50, 3), np.nan), backend="cpu", m=2, maxit=1, seed=1)


def test_write_study_stamps_imported_version(tmp_path):
    import pystatistics
    out = sc.write_study(tmp_path / "run.json", study="t", config={"a": 1},
                         records=[{"x": 1}], backends=["cpu"], allow_editable=True)
    import json
    run = json.loads(out.read_text())
    assert run["schema"] == "validation-run/v1"
    assert run["env"]["pystatistics_version"] == pystatistics.__version__
    assert run["config"] == {"study": "t", "a": 1}
    with pytest.raises(ValueError):
        sc.write_study(tmp_path / "empty.json", study="t", config={}, records=[],
                       backends=["cpu"], allow_editable=True)


# ---- public-data extracts -------------------------------------------------
import build_public_surveys as bps  # noqa: E402
import public_survey  # noqa: E402


def test_recode_categorical_maps_listed_codes_and_blanks_the_rest():
    raw = np.array([1.0, 2.0, 7.0, 9.0, np.nan, 2.0])
    np.testing.assert_array_equal(
        bps.recode_categorical(raw, [2, 1]), [1.0, 0.0, np.nan, np.nan, np.nan, 0.0])


def test_recode_numeric_missing_codes_replacements_scale_and_denormal_zero():
    raw = np.array([88.0, 77.0, 99.0, 5.0, np.nan, 5.4e-79])
    out = bps.recode_numeric(raw, (77, 99), {88: 0}, scale=1.0)
    np.testing.assert_array_equal(out, [0.0, np.nan, np.nan, 5.0, np.nan, 0.0])
    np.testing.assert_allclose(bps.recode_numeric(np.array([2663.0]), scale=100.0), [26.63])


def test_nhanes_file_names_follow_the_cycle_conventions():
    assert bps.nhanes_files(1999, "")["tchol"] == "LAB13"
    assert bps.nhanes_files(2003, "_C")["ghb"] == "L10_C"
    assert bps.nhanes_files(2017, "_J") == {
        "demo": "DEMO_J", "bmx": "BMX_J", "bpx": "BPX_J", "smq": "SMQ_J",
        "huq": "HUQ_J", "ghb": "GHB_J", "tchol": "TCHOL_J"}


def test_every_source_file_is_pinned():
    stems = {f"{stem}.xpt" for y, s in bps.NHANES_CYCLES
             for stem in bps.nhanes_files(y, s).values()}
    assert stems | {bps.BRFSS_ZIP} == set(bps.SHA256)
    assert all(len(v) == 64 for v in bps.SHA256.values())


def test_fetch_refuses_a_file_that_does_not_match_its_pin(tmp_path):
    bad = tmp_path / "DEMO_J.xpt"
    bad.write_bytes(b"HEADER RECORD tampered")
    with pytest.raises(RuntimeError, match="sha256"):
        bps.fetch("unused://", bad)
    unpinned = tmp_path / "NOT_A_SOURCE.xpt"
    unpinned.write_bytes(b"x")
    with pytest.raises(RuntimeError, match="no SHA-256 pin"):
        bps.fetch("unused://", unpinned)


def _tiny_extract(tmp_path):
    meta = [{"name": "x", "kind": "numeric", "source_variable": "X", "levels": None,
             "missing_frac": 0.25},
            {"name": "g", "kind": "ordered", "source_variable": "G",
             "levels": ["a", "b", "c"], "missing_frac": 0.25}]
    m = np.array([[1.5, 0.0], [np.nan, 2.0], [3.5, np.nan], [5.5, 1.0]])
    return bps.write_extract(tmp_path, "tiny", "tiny", m, meta, [], "none"), m


def test_extract_roundtrip_and_deterministic_bytes(tmp_path):
    path, m = _tiny_extract(tmp_path)
    first = path.read_bytes()
    prob = public_survey.load_curated(path, standardize_numeric=False)
    np.testing.assert_array_equal(prob.X, m)
    assert prob.column_kinds == ("numeric", "ordered")
    assert prob.overall_missing_frac == 0.25
    std = public_survey.load_curated(path).X[:, 0]
    np.testing.assert_allclose(np.nanmean(std), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.nanstd(std, ddof=1), 1.0, rtol=1e-9)
    _tiny_extract(tmp_path)                       # rebuild -> identical bytes
    assert path.read_bytes() == first


def test_load_curated_refuses_an_edited_extract(tmp_path):
    import gzip
    path, _ = _tiny_extract(tmp_path)
    with gzip.open(path, "wb") as f:
        f.write(b"x,g\n1.5,0\n")
    with pytest.raises(ValueError, match="sha256"):
        public_survey.load_curated(path)
    with pytest.raises(FileNotFoundError):
        public_survey.load_curated(tmp_path / "absent.csv.gz")


def test_write_extract_refuses_an_all_missing_row(tmp_path):
    meta = [{"name": "x", "kind": "numeric", "source_variable": "X", "levels": None,
             "missing_frac": 0.5}]
    with pytest.raises(ValueError, match="no observed value"):
        bps.write_extract(tmp_path, "bad", "bad", np.array([[1.0], [np.nan]]),
                          meta, [], "none")


def test_subsample_rows_is_seeded_sorted_and_capped():
    X = np.arange(100.0).reshape(50, 2)
    a, b = sc.subsample_rows(X, 10, 3), sc.subsample_rows(X, 10, 3)
    np.testing.assert_array_equal(a, b)
    assert np.all(np.diff(a[:, 0]) > 0)
    assert sc.subsample_rows(X, 500, 3) is X


# ---- vs MIDASpy -----------------------------------------------------------

def test_midas_frame_labels_categoricals_and_keeps_missing():
    import run_midas_leg as ml
    X = np.array([[0.5, 1.0, 2.0, 0.0], [np.nan, 0.0, np.nan, 1.0],
                  [1.5, np.nan, 0.0, np.nan]])
    frame, cats, bins = ml.to_frame(X, ["numeric", "binary", "ordered", "categorical"])
    assert cats == ["ord2", "cat3"] and bins == ["bin1"]
    assert list(frame["ord2"][[0, 2]]) == ["L2", "L0"] and frame["ord2"].isna()[1]
    assert frame["cat3"].isna().tolist() == [False, False, True]
    assert np.isnan(frame["num0"][1]) and frame["bin1"].isna()[2]


def test_midas_marginal_gaps_zero_when_matching_and_one_when_disjoint():
    import pandas as pd
    import run_midas_leg as ml
    frame = pd.DataFrame({"bin0": [1.0, 0.0, np.nan, np.nan],
                          "cat1": ["La", "Lb", np.nan, np.nan]})
    onehot = ["cat1_La", "cat1_Lb"]
    same = pd.DataFrame({"bin0": [1.0, 0.0, 0.9, 0.1],
                         "cat1_La": [1, 0, 0.8, 0.2], "cat1_Lb": [0, 1, 0.2, 0.8]})
    gaps = ml.marginal_gaps(frame, same, ["cat1"], ["bin0"], [onehot])
    assert gaps == {"bin0": 0.0, "cat1": 0.0}
    skew = same.assign(bin0=[1.0, 0.0, 0.9, 0.9], cat1_La=[1, 0, 0.9, 0.9],
                       cat1_Lb=[0, 1, 0.1, 0.1])
    gaps = ml.marginal_gaps(frame, skew, ["cat1"], ["bin0"], [onehot])
    assert gaps["bin0"] == pytest.approx(0.5) and gaps["cat1"] == pytest.approx(0.5)


def test_midas_summarize_picks_fastest_completed_leg():
    import generate_vs_midas as vm
    rec = {"label": "x",
           "midas_gpu_b16": {"elapsed_s": None, "skipped": "s"},
           "midas_gpu_b8192": {"elapsed_s": 4.0, "max_marginal_tv": 0.3},
           "midas_cpu_b16": {"elapsed_s": None, "failed": "boom"},
           "midas_cpu_b8192": {"elapsed_s": 6.0, "max_marginal_tv": 0.1}}
    assert vm.summarize(rec) == {"midas_best_leg": "midas_gpu_b8192", "midas_best_s": 4.0,
                                 "midas_best_max_marginal_tv": 0.3}
    assert vm.summarize({"midas_gpu_b16": {"elapsed_s": None, "failed": "x"}})[
        "midas_best_s"] is None


def test_midas_spawn_leg_records_a_failing_worker(tmp_path):
    import generate_vs_midas as vm
    data = tmp_path / "X.npy"
    np.save(data, np.zeros((2, 1)))
    # The harness interpreter has no MIDASpy, so the worker must fail and the
    # failure must come back as data.
    leg = vm.spawn_leg(sys.executable, str(data), ["numeric"], device="cpu",
                       batch=16, epochs=1, m=1, lib_path="")
    assert leg["elapsed_s"] is None and "failed" in leg
