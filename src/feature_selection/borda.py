"""
Borda Rank Fusion Feature Selection
=====================================
Combines mutual information and Random Forest permutation importance
rankings to select the top-K features per LOSO fold.

Mathematical basis:
  For each feature j:
    rank_MI[j]  = rank of feature j by mutual information (ascending = best)
    rank_RF[j]  = rank of feature j by RF feature importance (ascending = best)
    borda[j]    = rank_MI[j] + rank_RF[j]
  Selected features = argsort(borda)[:top_k]

The Borda count is a rank-aggregation method that is robust to scale
differences between MI and RF importance (one is KNN-entropy based,
the other is impurity-decrease based).
"""
from __future__ import annotations

import logging
from typing import List, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif

logger = logging.getLogger(__name__)


def borda_feature_selection(
    X_train: np.ndarray,
    y_train: np.ndarray,
    sample_weight: np.ndarray | None = None,
    top_k: int = 100,
    seed: int = 42,
    rf_n_estimators: int = 80,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Select top-K features using Borda rank fusion of MI and RF importance.

    Parameters
    ----------
    X_train       : Training feature matrix, shape (n_samples, n_features).
    y_train       : Training labels, shape (n_samples,).
    sample_weight : Optional per-sample weights for class balancing.
    top_k         : Number of features to select.
    seed          : Random seed for reproducibility.
    rf_n_estimators : Number of trees in the RF selector.

    Returns
    -------
    sel_indices : Indices of selected features (in original feature space).
    mi_scores   : Raw mutual information scores.
    rf_scores   : Raw RF feature importances.
    """
    # Mutual information ranking
    mi_scores = mutual_info_classif(X_train, y_train, random_state=seed)
    mi_rank = np.argsort(np.argsort(-mi_scores))  # 0 = best

    # RF importance ranking
    rf_sel = RandomForestClassifier(
        n_estimators=rf_n_estimators, n_jobs=-1, random_state=seed
    )
    fit_kwargs = {}
    if sample_weight is not None:
        fit_kwargs["sample_weight"] = sample_weight
    rf_sel.fit(X_train, y_train, **fit_kwargs)
    rf_scores = rf_sel.feature_importances_
    rf_rank = np.argsort(np.argsort(-rf_scores))  # 0 = best

    # Borda fusion
    borda_scores = mi_rank + rf_rank
    k = min(top_k, X_train.shape[1])
    sel_indices = np.argsort(borda_scores)[:k]

    logger.debug("Borda selection: %d → %d features", X_train.shape[1], k)
    return sel_indices, mi_scores, rf_scores


def get_selected_feature_names(
    all_feature_names: List[str],
    sel_indices: np.ndarray,
) -> List[str]:
    """Map selected indices back to feature names."""
    return [all_feature_names[i] for i in sel_indices]
