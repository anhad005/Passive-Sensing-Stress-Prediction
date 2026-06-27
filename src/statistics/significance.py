"""
Statistical significance testing for BRF-TED.
Paired t-tests and Wilcoxon signed-rank tests for comparing model performance.
"""
from __future__ import annotations

import logging
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

logger = logging.getLogger(__name__)


def paired_statistical_test(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    name_a: str = "Model A",
    name_b: str = "Model B",
) -> Dict:
    """
    Run paired t-test and Wilcoxon signed-rank test between two score arrays.

    Parameters
    ----------
    scores_a : Per-fold scores for model A.
    scores_b : Per-fold scores for model B.
    name_a   : Label for model A.
    name_b   : Label for model B.

    Returns
    -------
    Dict with t-statistic, p-value (t), Wilcoxon W, p-value (W), Cohen's d.
    """
    t, p_t = ttest_rel(scores_a, scores_b)
    diff = scores_a - scores_b

    if not np.allclose(diff, 0):
        w, p_w = wilcoxon(
            scores_a, scores_b, zero_method="wilcox", alternative="two-sided"
        )
    else:
        w, p_w = float("nan"), float("nan")

    d = (scores_a.mean() - scores_b.mean()) / (diff.std() + 1e-9)

    result = {
        "vs": name_b,
        "t": round(float(t), 3),
        "p_t": round(float(p_t), 4),
        "W": round(float(w), 1) if not np.isnan(w) else float("nan"),
        "p_W": round(float(p_w), 4) if not np.isnan(p_w) else float("nan"),
        "Cohen_d": round(float(d), 3),
        "mean_diff": round(float(scores_a.mean() - scores_b.mean()), 4),
    }
    logger.info(
        "%s vs %s: t=%.3f p(t)=%.4f  W=%.1f p(W)=%.4f  d=%.3f",
        name_a, name_b, t, p_t, w if not np.isnan(w) else 0, p_w if not np.isnan(p_w) else 1, d,
    )
    return result


def run_all_baseline_tests(
    v4_scores: np.ndarray,
    baseline_scores: Dict[str, np.ndarray],
) -> pd.DataFrame:
    """
    Run paired tests between BRF-TED and all baseline models.

    Returns
    -------
    DataFrame with one row per baseline model.
    """
    rows = []
    for name, bl_scores in baseline_scores.items():
        row = paired_statistical_test(v4_scores, bl_scores, "BRF-TED v4", name)
        rows.append(row)
    return pd.DataFrame(rows)
