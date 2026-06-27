"""
Soft-Voting Ensemble for BRF-TED.

The ensemble averages the class probability estimates of all
component classifiers (XGBoost, LightGBM, CatBoost, Random Forest)
and assigns the class with the highest averaged probability.

Mathematical definition:
  P_ensemble(c | x) = (1/K) * Σ_k P_k(c | x)
  ŷ = argmax_c P_ensemble(c | x)

where K=4 component models and c ∈ {0, 1, 2}.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


def soft_vote(
    proba_dict: Dict[str, np.ndarray],
    weights: Optional[List[float]] = None,
) -> np.ndarray:
    """
    Compute soft-voting ensemble probabilities.

    Parameters
    ----------
    proba_dict : Mapping from model name to predicted probability matrix
                 of shape (n_samples, n_classes).
    weights    : Optional per-model weights (uniform by default).

    Returns
    -------
    proba_ens : Averaged probability matrix, shape (n_samples, n_classes).
    """
    names = list(proba_dict.keys())
    K = len(names)
    if weights is None:
        weights = [1.0 / K] * K
    else:
        total = sum(weights)
        weights = [w / total for w in weights]

    proba_ens = sum(
        w * proba_dict[name] for name, w in zip(names, weights)
    )
    return proba_ens  # type: ignore[return-value]


def predict_from_proba(proba_ens: np.ndarray) -> np.ndarray:
    """Return hard class predictions from probability matrix."""
    return proba_ens.argmax(axis=1)


def train_and_predict_ensemble(
    classifiers: Dict[str, object],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """
    Train all component classifiers and return per-model probability arrays.

    Parameters
    ----------
    classifiers  : Dict mapping model name to unfitted classifier.
    X_train      : Training features.
    y_train      : Training labels.
    X_test       : Test features.
    sample_weight: Optional per-sample weights.

    Returns
    -------
    proba_dict : Dict mapping model name → predicted probabilities on X_test.
    """
    proba_dict: Dict[str, np.ndarray] = {}
    fit_kwargs = {}
    if sample_weight is not None:
        fit_kwargs["sample_weight"] = sample_weight

    for name, clf in classifiers.items():
        clf.fit(X_train, y_train, **fit_kwargs)
        proba_dict[name] = clf.predict_proba(X_test)
        logger.debug("Trained and predicted: %s", name)

    return proba_dict
