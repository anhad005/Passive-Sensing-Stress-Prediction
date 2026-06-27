#!/usr/bin/env python3
"""
scripts/train.py
================
Main BRF-TED LOSO training script.

Usage:
    python scripts/train.py [--config configs/experiment.yaml]

Runs the full Leave-One-Subject-Out cross-validation pipeline:
  1. Load engineered feature matrix
  2. For each held-out student:
     a. Borda feature selection (top-K)
     b. Train XGBoost, LightGBM, CatBoost, Random Forest
     c. Soft-vote ensemble
     d. Compute metrics + SHAP
  3. Aggregate and save results
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_sample_weight

# Ensure src/ is on sys.path when running as a script
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from utils.config import load_yaml, set_global_seed
from preprocessing.loader import load_dataset
from feature_engineering.brf_ted import engineer_features
from feature_selection.borda import (
    borda_feature_selection,
    get_selected_feature_names,
)
from models.classifiers import make_all_classifiers
from ensemble.soft_voting import train_and_predict_ensemble, soft_vote, predict_from_proba
from evaluation.metrics import compute_fold_metrics, aggregate_loso_results
from explainability.shap_analysis import compute_shap_values

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
)
logger = logging.getLogger("brf_ted.train")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BRF-TED LOSO Training")
    parser.add_argument(
        "--config", default="configs/experiment.yaml", help="Path to experiment config"
    )
    parser.add_argument(
        "--model-config", default="configs/models.yaml", help="Path to model config"
    )
    parser.add_argument(
        "--dataset-config", default="configs/dataset.yaml", help="Path to dataset config"
    )
    parser.add_argument(
        "--paths-config", default="configs/paths.yaml", help="Path to paths config"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load all configs
    exp_cfg = load_yaml(args.config)
    model_cfg = load_yaml(args.model_config)
    ds_cfg = load_yaml(args.dataset_config)
    paths_cfg = load_yaml(args.paths_config)

    seed = exp_cfg["reproducibility"]["seed"]
    set_global_seed(seed)

    # Output paths
    out_tables = Path(paths_cfg["results"]["tables"])
    out_shap = Path(paths_cfg["results"]["shap"])
    out_loso = Path(paths_cfg["results"]["loso"])
    for d in [out_tables, out_shap, out_loso]:
        d.mkdir(parents=True, exist_ok=True)

    # Load data
    raw_csv = Path(paths_cfg["data"]["raw"])
    df_raw, feat_cols = load_dataset(raw_csv)

    # Feature engineering
    logger.info("Running BRF-TED feature engineering …")
    df_eng, eng_cols = engineer_features(df_raw, feat_cols)

    # Prepare arrays
    X_all = df_eng[eng_cols].values.astype(np.float32)
    y_all = df_eng["label"].values.astype(int)
    uid_all = df_eng["uid"].values
    students = df_eng["uid"].unique()

    top_k = model_cfg["feature_selection"]["top_k"]
    xgb_params = model_cfg["xgboost"]
    lgb_params = model_cfg["lightgbm"]
    cb_params = model_cfg["catboost"]
    rf_params = model_cfg["random_forest"]

    results = []
    shap_rows = []

    logger.info("Starting LOSO over %d students  (Top-K=%d)", len(students), top_k)
    t0 = time.time()

    for i, sid in enumerate(students):
        fold_t = time.time()
        mask = uid_all == sid
        X_tr, y_tr = X_all[~mask], y_all[~mask]
        X_te, y_te = X_all[mask], y_all[mask]
        sw_tr = compute_sample_weight("balanced", y_tr)

        # Borda feature selection
        sel_idx, _, _ = borda_feature_selection(
            X_tr, y_tr, sample_weight=sw_tr, top_k=top_k, seed=seed
        )
        feat_names_sel = get_selected_feature_names(eng_cols, sel_idx)
        Xtr_s = X_tr[:, sel_idx]
        Xte_s = X_te[:, sel_idx]

        # Train all component models
        classifiers = make_all_classifiers(xgb_params, lgb_params, cb_params, rf_params)
        proba_dict = train_and_predict_ensemble(classifiers, Xtr_s, y_tr, Xte_s, sw_tr)

        # Soft-vote ensemble
        proba_ens = soft_vote(proba_dict)
        y_pred = predict_from_proba(proba_ens)

        # Metrics
        fold_m = compute_fold_metrics(y_te, y_pred, proba_ens)
        fold_m.update({
            "student": sid,
            "n_test": len(y_te),
            "y_true": y_te.tolist(),
            "y_pred": y_pred.tolist(),
            "proba": proba_ens.tolist(),
            "feat_names_sel": feat_names_sel,
        })
        results.append(fold_m)

        # SHAP (XGBoost component)
        xgb_clf = classifiers["XGBoost"]
        fold_shap = compute_shap_values(xgb_clf, Xte_s, feat_names_sel, y_te, sid)
        shap_rows.extend(fold_shap)

        elapsed = time.time() - fold_t
        logger.info(
            "[%2d/%d] %s  F1=%.3f  Acc=%.3f  AUC=%.3f  (%.1fs)",
            i + 1, len(students), sid,
            fold_m["macro_f1"], fold_m["accuracy"], fold_m["auc_ovr"], elapsed,
        )

    logger.info("LOSO complete in %.1f min", (time.time() - t0) / 60)

    # Save results
    res_df = pd.DataFrame(results)
    metric_keys = [
        "accuracy", "macro_f1", "weighted_f1", "precision",
        "recall", "kappa", "balanced_acc", "auc_ovr",
    ]
    res_df[["student", "n_test"] + metric_keys].to_csv(
        out_tables / "loso_per_fold.csv", index=False
    )

    summary_df = aggregate_loso_results(results, metric_keys)
    summary_df.to_csv(out_tables / "loso_summary.csv")

    shap_df = pd.DataFrame(shap_rows)
    shap_df.to_csv(out_shap / "shap_values.csv", index=False)

    # Also save full results as JSON for downstream scripts
    with open(out_loso / "loso_results.json", "w") as f:
        json.dump(results, f)

    logger.info("Summary:\n%s", summary_df[["Mean", "Median", "Std", "95%_CI"]].to_string())
    logger.info("Saved: %s", out_tables / "loso_summary.csv")


if __name__ == "__main__":
    main()
