"""Dish-level paired comparisons for EXP-014 / EXP-015.

All tests operate on one row per dish. The signed difference is
`abs_err_candidate - abs_err_baseline` (negative = candidate is better).
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon


def _finite_diffs(diffs: Iterable[float]) -> np.ndarray:
    arr = np.asarray(list(diffs), dtype=np.float64).reshape(-1)
    return arr[np.isfinite(arr)]


def sign_test_two_sided(diffs: Iterable[float]) -> dict:
    """Two-sided sign test. Ties (diff == 0) are dropped, matching EXP-012."""
    d = _finite_diffs(diffs)
    n_pos = int(np.sum(d > 0))
    n_neg = int(np.sum(d < 0))
    n = n_pos + n_neg
    if n == 0:
        return {
            "n_nonzero": 0,
            "n_candidate_better": 0,
            "n_candidate_worse": 0,
            "n_tie": int(d.size),
            "sign_test_p_two_sided": float("nan"),
        }
    # Candidate better when abs-err difference is negative.
    k = n_neg
    p = float(binomtest(k, n, 0.5, alternative="two-sided").pvalue)
    return {
        "n_nonzero": n,
        "n_candidate_better": n_neg,
        "n_candidate_worse": n_pos,
        "n_tie": int(np.sum(d == 0)),
        "sign_test_p_two_sided": min(1.0, p),
    }


def wilcoxon_signed_rank_p(diffs: Iterable[float]) -> float:
    """Two-sided Wilcoxon signed-rank p-value. Returns NaN when the test cannot run."""
    d = _finite_diffs(diffs)
    d = d[d != 0]
    if d.size < 1:
        return float("nan")
    try:
        result = wilcoxon(d, alternative="two-sided", zero_method="wilcox", method="auto")
    except ValueError:
        return float("nan")
    return float(result.pvalue)


def bootstrap_mean_ci(
    values: Iterable[float],
    *,
    seed: int = 42,
    n_boot: int = 10000,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean, resampling dishes with replacement."""
    arr = _finite_diffs(values)
    if arr.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(int(seed))
    stats = np.empty(int(n_boot), dtype=np.float64)
    n = int(arr.size)
    for i in range(int(n_boot)):
        stats[i] = float(np.mean(rng.choice(arr, size=n, replace=True)))
    lo, hi = np.quantile(stats, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi)


def paired_abs_err_diffs(
    baseline: pd.DataFrame,
    candidate: pd.DataFrame,
    *,
    dish_col: str = "dish_id",
    true_col: str = "true_vol1_ml",
    pred_col: str = "pred_ml",
) -> pd.DataFrame:
    """Inner-join two per-dish tables and compute abs-err differences."""
    left = baseline[[dish_col, true_col, pred_col]].copy()
    right = candidate[[dish_col, true_col, pred_col]].copy()
    left[dish_col] = left[dish_col].astype(str)
    right[dish_col] = right[dish_col].astype(str)
    merged = left.merge(right, on=dish_col, suffixes=("_baseline", "_candidate"))
    if merged.empty:
        return merged
    true_b = pd.to_numeric(merged[f"{true_col}_baseline"], errors="coerce")
    true_c = pd.to_numeric(merged[f"{true_col}_candidate"], errors="coerce")
    if not np.allclose(true_b.to_numpy(dtype=np.float64), true_c.to_numpy(dtype=np.float64), equal_nan=True):
        raise ValueError("paired tables disagree on ground-truth volume")
    pred_b = pd.to_numeric(merged[f"{pred_col}_baseline"], errors="coerce")
    pred_c = pd.to_numeric(merged[f"{pred_col}_candidate"], errors="coerce")
    out = pd.DataFrame({
        dish_col: merged[dish_col],
        "true_vol1_ml": true_b,
        "pred_baseline_ml": pred_b,
        "pred_candidate_ml": pred_c,
        "abs_err_baseline_ml": (pred_b - true_b).abs(),
        "abs_err_candidate_ml": (pred_c - true_c).abs(),
    })
    out["abs_err_diff_ml"] = out["abs_err_candidate_ml"] - out["abs_err_baseline_ml"]
    return out


def paired_dish_comparison(
    baseline: pd.DataFrame,
    candidate: pd.DataFrame,
    *,
    seed: int = 42,
    n_boot: int = 10000,
    dish_col: str = "dish_id",
    true_col: str = "true_vol1_ml",
    pred_col: str = "pred_ml",
) -> dict:
    """95% dish-bootstrap CI, two-sided sign test, and Wilcoxon signed-rank p-value."""
    paired = paired_abs_err_diffs(
        baseline, candidate, dish_col=dish_col, true_col=true_col, pred_col=pred_col,
    )
    diffs = paired["abs_err_diff_ml"].to_numpy(dtype=np.float64) if len(paired) else np.array([])
    signs = sign_test_two_sided(diffs)
    lo, hi = bootstrap_mean_ci(diffs, seed=seed, n_boot=n_boot)
    mean_diff = float(np.mean(diffs)) if diffs.size else float("nan")
    return {
        "n_dishes": int(len(paired)),
        "n_candidate_better": signs["n_candidate_better"],
        "n_candidate_worse": signs["n_candidate_worse"],
        "n_tie": signs["n_tie"],
        "mean_abs_err_diff_ml": mean_diff,
        "boot95_lo_ml": lo,
        "boot95_hi_ml": hi,
        "bootstrap_n": int(n_boot),
        "bootstrap_seed": int(seed),
        "bootstrap_unit": "dish",
        "sign_test_p_two_sided": signs["sign_test_p_two_sided"],
        "wilcoxon_p_two_sided": wilcoxon_signed_rank_p(diffs),
        "paired": paired,
    }
