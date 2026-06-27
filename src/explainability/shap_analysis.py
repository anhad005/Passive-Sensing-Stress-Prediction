"""
SHAP explainability module for BRF-TED.
Uses TreeExplainer on the XGBoost component to generate per-instance SHAP values.
"""
from __future__ import annotations

import logging
from typing import Dict, List

import numpy as np
import pandas as pd
import shap

logger = logging.getLogger(__name__)

N_CLASSES = 3


def compute_shap_values(
    clf_xgb,
    X_test: np.ndarray,
    feat_names: List[str],
    y_test: np.ndarray,
    student_id: str,
) -> List[Dict]:
    """
    Compute SHAP values for one LOSO test fold using XGBoost TreeExplainer.

    Parameters
    ----------
    clf_xgb    : Fitted XGBoost classifier.
    X_test     : Test feature matrix, shape (n_test, n_features).
    feat_names : Feature names corresponding to columns of X_test.
    y_test     : True labels for the test fold.
    student_id : Student identifier (for tracking).

    Returns
    -------
    List of dicts with keys: feature, shap_val, feat_val, class, student.
    """
    explainer = shap.TreeExplainer(clf_xgb)
    sv = explainer.shap_values(X_test, approximate=True)

    rows: List[Dict] = []
    sv_arr = np.asarray(sv)

    if isinstance(sv, list):
        # Old SHAP API: list of (n_samples, n_features) per class
        for ci in range(N_CLASSES):
            for row_i in range(len(y_test)):
                for fi, fn in enumerate(feat_names):
                    rows.append({
                        "feature": fn,
                        "shap_val": float(sv[ci][row_i, fi]),
                        "feat_val": float(X_test[row_i, fi]),
                        "class": ci,
                        "student": student_id,
                    })
    elif sv_arr.ndim == 3:
        # New SHAP API: (n_samples, n_features, n_classes)
        for row_i in range(len(y_test)):
            for fi, fn in enumerate(feat_names):
                for ci in range(N_CLASSES):
                    rows.append({
                        "feature": fn,
                        "shap_val": float(sv_arr[row_i, fi, ci]),
                        "feat_val": float(X_test[row_i, fi]),
                        "class": ci,
                        "student": student_id,
                    })
    else:
        raise ValueError(f"Unexpected SHAP array shape: {sv_arr.shape}")

    logger.debug("SHAP rows collected for student %s: %d", student_id, len(rows))
    return rows


def top_features_by_mean_abs_shap(
    shap_df: pd.DataFrame,
    top_k: int = 15,
) -> List[str]:
    """Return the top-K feature names by mean absolute SHAP value."""
    return (
        shap_df.groupby("feature")["shap_val"]
        .apply(lambda x: np.abs(x).mean())
        .sort_values(ascending=False)
        .head(top_k)
        .index.tolist()
    )
