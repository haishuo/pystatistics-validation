"""
Analysis-model fitting and Rubin's-rules pooling for the validity study.

The estimand is the coefficient vector of ``lm(y ~ X)`` (response in column 0,
the rest predictors). This module provides the pieces every Study-B arm needs:

  * ``fit_ols`` — one OLS fit returning coefficients, their variances, and df.
  * ``pool_mice_ols`` — fit the analysis model on each completed dataset and
    combine with pystatistics' ``pool`` (the library function under test).
  * ``t_ci`` — t-based confidence interval for a single (non-MI) fit.
  * ``mean_impute`` / ``listwise`` — the naive reference arms.

Keeping the math here (not in the driver) lets it be unit-tested directly against
known truth. Ported from the gpu-mice paper's legacy harness; the only change is
the pystatistics 4.0+ ``pool`` signature (``df_complete``/``conf_level``, and the
``standard_errors``/``ci_lower``/``ci_upper`` result fields).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from pystatistics.mice import pool


@dataclass(frozen=True)
class ArmEstimate:
    """Per-coefficient inference from one analysis arm (vectors of length k)."""

    estimate: NDArray[np.float64]
    se: NDArray[np.float64]
    ci_low: NDArray[np.float64]
    ci_high: NDArray[np.float64]
    fmi: NDArray[np.float64]   # NaN for single-fit (non-MI) arms


def _design(matrix: NDArray, response_col: int) -> tuple[NDArray, NDArray]:
    """Split a data matrix into (X with intercept, y)."""
    y = matrix[:, response_col]
    X = np.delete(matrix, response_col, axis=1)
    Xa = np.column_stack([np.ones(X.shape[0]), X])
    return Xa, y


def fit_ols(
    matrix: NDArray[np.float64], response_col: int = 0
) -> tuple[NDArray, NDArray, int]:
    """OLS of ``y`` on the other columns. Returns (beta, var(beta), df).

    ``var`` is the diagonal of ``sigma^2 (X'X)^-1``; ``df = n - k``.
    """
    Xa, y = _design(matrix, response_col)
    n, k = Xa.shape
    beta, *_ = np.linalg.lstsq(Xa, y, rcond=None)
    resid = y - Xa @ beta
    df = n - k
    sigma2 = float(resid @ resid) / df
    cov = sigma2 * np.linalg.inv(Xa.T @ Xa)
    return beta, np.diag(cov).copy(), df


def t_ci(
    estimate: NDArray, var: NDArray, df: int, alpha: float = 0.05
) -> tuple[NDArray, NDArray]:
    """Two-sided t confidence interval from a single fit."""
    se = np.sqrt(var)
    crit = stats.t.ppf(1.0 - alpha / 2.0, df)
    return estimate - crit * se, estimate + crit * se


def single_fit_arm(
    matrix: NDArray[np.float64], *, response_col: int = 0, alpha: float = 0.05
) -> ArmEstimate:
    """Inference from one OLS fit (used by the complete/listwise/mean arms)."""
    beta, var, df = fit_ols(matrix, response_col)
    lo, hi = t_ci(beta, var, df, alpha)
    se = np.sqrt(var)
    return ArmEstimate(beta, se, lo, hi, np.full_like(beta, np.nan))


def pool_mice_ols(
    completed: list[NDArray[np.float64]],
    *,
    response_col: int = 0,
    dfcom: float | None = None,
    alpha: float = 0.05,
) -> ArmEstimate:
    """Fit OLS on each completed dataset, pool with Rubin's rules (pystatistics)."""
    estimates, variances = [], []
    for d in completed:
        beta, var, df = fit_ols(d, response_col)
        estimates.append(beta)
        variances.append(var)
    dfcom_val = df if dfcom is None else dfcom   # n - k from the last fit
    res = pool(np.array(estimates), np.array(variances),
               df_complete=dfcom_val, conf_level=1.0 - alpha)
    return ArmEstimate(
        estimate=np.atleast_1d(res.estimate),
        se=np.atleast_1d(res.standard_errors),
        ci_low=np.atleast_1d(res.ci_lower),
        ci_high=np.atleast_1d(res.ci_upper),
        fmi=np.atleast_1d(res.fmi),
    )


def mean_impute(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    """Single imputation: fill each column's NaNs with its observed mean."""
    out = matrix.astype(np.float64, copy=True)
    for j in range(out.shape[1]):
        col = out[:, j]
        nan = np.isnan(col)
        if nan.any():
            col[nan] = np.nanmean(col)
    return out


def listwise(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    """Complete-case rows (drop any row with a missing value)."""
    return matrix[~np.isnan(matrix).any(axis=1)]
