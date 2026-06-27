"""
Evaluation metrics and LOSO cross-validation for BRF-TED.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)

METRIC_KEYS = [
    "accuracy",
    "macro_f1",
    "weighted_f1",
    "precision",
    "recall",
    "kappa",
    "balanced_acc",
    "auc_ovr",
]


def compute_fold_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> Dict[str, float]:
    """
    Compute all BRF-TED evaluation metrics for one LOSO fold.

    Parameters
    ----------
    y_true  : Ground-truth class labels.
    y_pred  : Predicted class labels.
    y_proba : Predicted probability matrix, shape (n_samples, n_classes).

    Returns
    -------
    Metric dict with keys matching METRIC_KEYS.
    """
    metrics: Dict[str, float] = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "kappa": (
            cohen_kappa_score(y_true, y_pred) if len(set(y_pred)) > 1 else 0.0
        ),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
    }
    try:
        metrics["auc_ovr"] = roc_auc_score(
            y_true, y_proba, multi_class="ovr", average="macro"
        )
    except Exception:
        metrics["auc_ovr"] = float("nan")
    return metrics


def aggregate_loso_results(
    results: List[Dict],
    metric_keys: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Aggregate per-fold LOSO results into a summary table.

    Returns
    -------
    summary_df : DataFrame indexed by metric with columns
                 [Mean, Median, Std, 95%_CI, CI_lower, CI_upper].
    """
    metric_keys = metric_keys or METRIC_KEYS
    res_df = pd.DataFrame(results)
    rows = []
    for k in metric_keys:
        vals = res_df[k].dropna()
        m, s, med = vals.mean(), vals.std(), vals.median()
        ci = 1.96 * s / np.sqrt(len(vals))
        rows.append(
            {
                "Metric": k,
                "Mean": round(m, 4),
                "Median": round(med, 4),
                "Std": round(s, 4),
                "95%_CI": f"{m:.4f} ± {ci:.4f}",
                "CI_lower": round(m - ci, 4),
                "CI_upper": round(m + ci, 4),
            }
        )
    return pd.DataFrame(rows).set_index("Metric")
