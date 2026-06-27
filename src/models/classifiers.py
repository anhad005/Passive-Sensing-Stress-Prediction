"""
Model factory for BRF-TED component classifiers.
Provides functions to instantiate XGBoost, LightGBM, CatBoost, and Random Forest
with the hyperparameters specified in configs/models.yaml.
"""
from __future__ import annotations

import logging
from typing import Any, Dict

import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier

logger = logging.getLogger(__name__)


def make_xgboost(params: Dict[str, Any]) -> xgb.XGBClassifier:
    """Instantiate XGBoost classifier from config params."""
    clf = xgb.XGBClassifier(**params)
    logger.debug("XGBoost instantiated: %s", params)
    return clf


def make_lightgbm(params: Dict[str, Any]) -> lgb.LGBMClassifier:
    """Instantiate LightGBM classifier from config params."""
    clf = lgb.LGBMClassifier(**params)
    logger.debug("LightGBM instantiated: %s", params)
    return clf


def make_catboost(params: Dict[str, Any]) -> CatBoostClassifier:
    """Instantiate CatBoost classifier from config params."""
    clf = CatBoostClassifier(**params)
    logger.debug("CatBoost instantiated: %s", params)
    return clf


def make_random_forest(params: Dict[str, Any]) -> RandomForestClassifier:
    """Instantiate Random Forest classifier from config params."""
    clf = RandomForestClassifier(**params)
    logger.debug("Random Forest instantiated: %s", params)
    return clf


def make_all_classifiers(
    xgb_params: Dict[str, Any],
    lgb_params: Dict[str, Any],
    cb_params: Dict[str, Any],
    rf_params: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Instantiate all four BRF-TED component classifiers.

    Returns
    -------
    dict mapping model name to classifier instance.
    """
    return {
        "XGBoost": make_xgboost(xgb_params),
        "LightGBM": make_lightgbm(lgb_params),
        "CatBoost": make_catboost(cb_params),
        "RandomForest": make_random_forest(rf_params),
    }
