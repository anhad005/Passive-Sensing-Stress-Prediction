#!/usr/bin/env python3
"""
scripts/ablation.py
===================
Ablation Study: A0 (full) through A7 (each module removed).

Each configuration removes exactly one BRF-TED module group.
Results are compared to A0_Full via paired t-test and Wilcoxon.

Usage:
    python scripts/ablation.py [--config configs/experiment.yaml]
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from utils.config import load_yaml, set_global_seed
from preprocessing.loader import load_dataset
from feature_engineering.brf_ted import engineer_features
from feature_selection.borda import borda_feature_selection
from models.classifiers import make_all_classifiers
from ensemble.soft_voting import train_and_predict_ensemble, soft_vote, predict_from_proba
from statistics.significance import run_all_baseline_tests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
)
logger = logging.getLogger("brf_ted.ablation")

# Feature tag definitions for each ablation module
ABLATION_TAGS = {
    "BRF_lag": lambda c: any(f"_lag{n}" in c for n in [1, 3, 7]),
    "BRF_roll": lambda c: any(f"_rm{w}" in c or f"_rs{w}" in c for w in [3, 7, 14]),
    "BRF_delta": lambda c: "_d1" in c or "_d7" in c,
    "TED": lambda c: "_ted" in c,
    "SWI": lambda c: "swi" in c,
    "Stability": lambda c: "behavioral_" in c,
    "CrossModal": lambda c: "_x_" in c,
}


def get_drop_mask(module: str, eng_cols: list) -> np.ndarray:
    """Return boolean mask — True for features belonging to `module`."""
    fn = ABLATION_TAGS[module]
    return np.array([fn(c) for c in eng_cols])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BRF-TED Ablation Study")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--model-config", default="configs/models.yaml")
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    parser.add_argument("--paths-config", default="configs/paths.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    exp_cfg = load_yaml(args.config)
    model_cfg = load_yaml(args.model_config)
    ds_cfg = load_yaml(args.dataset_config)
    paths_cfg = load_yaml(args.paths_config)

    seed = exp_cfg["reproducibility"]["seed"]
    set_global_seed(seed)

    out_ablation = Path(paths_cfg["results"]["ablation"])
    out_tables = Path(paths_cfg["results"]["tables"])
    out_ablation.mkdir(parents=True, exist_ok=True)
    out_tables.mkdir(parents=True, exist_ok=True)

    df_raw, feat_cols = load_dataset(Path(paths_cfg["data"]["raw"]))
    df_eng, eng_cols = engineer_features(df_raw, feat_cols)

    X_full = df_eng[eng_cols].values.astype(np.float32)
    y_all = df_eng["label"].values.astype(int)
    uid_all = df_eng["uid"].values
    students = df_eng["uid"].unique()

    top_k = model_cfg["feature_selection"]["top_k"]
    xgb_params = model_cfg["xgboost"]
    lgb_params = model_cfg["lightgbm"]
    cb_params = model_cfg["catboost"]
    rf_params = model_cfg["random_forest"]

    # Resume from checkpoint if available
    ckpt_path = out_ablation / "ablation_checkpoint.pkl"
    ab_records: dict = {}
    if ckpt_path.exists():
        with open(ckpt_path, "rb") as f:
            ab_records = pickle.load(f)
        logger.info("Resumed %d configs from checkpoint.", len(ab_records))

    # Load A0 from LOSO results if available
    loso_results_path = Path(paths_cfg["results"]["loso"]) / "loso_results.json"
    if "A0_Full" not in ab_records and loso_results_path.exists():
        with open(loso_results_path) as f:
            loso_results = json.load(f)
        ab_records["A0_Full"] = np.array([r["macro_f1"] for r in loso_results])
        logger.info("A0_Full loaded from LOSO results: %.4f", ab_records["A0_Full"].mean())

    # Precompute MI cache (once per student, shared across all ablation configs)
    logger.info("Precomputing MI cache …")
    mi_cache: dict = {}
    for sid in students:
        mask = uid_all == sid
        from sklearn.feature_selection import mutual_info_classif
        mi_cache[sid] = mutual_info_classif(X_full[~mask], y_all[~mask], random_state=seed)

    ablations = exp_cfg["ablation"]["configurations"]

    for ab_name, drop_module in ablations.items():
        if ab_name in ab_records:
            logger.info("%s: skipped (already computed or reused)", ab_name)
            continue

        ab_t = time.time()
        if drop_module is None:
            # A0_Full — run full pipeline if not loaded from LOSO
            X_ab = X_full
            col_idx = np.arange(X_full.shape[1])
        else:
            keep = ~get_drop_mask(drop_module, eng_cols)
            X_ab = X_full[:, keep]
            col_idx = np.where(keep)[0]

        fold_f1s = []
        for sid in students:
            mask = uid_all == sid
            Xtr_a, ytr_a = X_ab[~mask], y_all[~mask]
            Xte_a, yte_a = X_ab[mask], y_all[mask]
            sw_a = compute_sample_weight("balanced", ytr_a)

            mi_a = mi_cache[sid][col_idx]
            mi_rnk = np.argsort(np.argsort(-mi_a))

            from sklearn.ensemble import RandomForestClassifier
            rf_tmp = RandomForestClassifier(n_estimators=80, n_jobs=-1, random_state=seed)
            rf_tmp.fit(Xtr_a, ytr_a, sample_weight=sw_a)
            pi_rnk = np.argsort(np.argsort(-rf_tmp.feature_importances_))
            k_a = min(top_k, Xtr_a.shape[1])
            sel_a = np.argsort(mi_rnk + pi_rnk)[:k_a]

            Xtr_as, Xte_as = Xtr_a[:, sel_a], Xte_a[:, sel_a]

            classifiers = make_all_classifiers(xgb_params, lgb_params, cb_params, rf_params)
            proba_dict = train_and_predict_ensemble(classifiers, Xtr_as, ytr_a, Xte_as, sw_a)
            proba_ens = soft_vote(proba_dict)
            yp_a = predict_from_proba(proba_ens)
            fold_f1s.append(f1_score(yte_a, yp_a, average="macro", zero_division=0))

        ab_records[ab_name] = np.array(fold_f1s)
        logger.info(
            "%s: %.4f ± %.4f  (%ds)",
            ab_name, np.mean(fold_f1s), np.std(fold_f1s), int(time.time() - ab_t),
        )

        with open(ckpt_path, "wb") as f:
            pickle.dump(ab_records, f)

    # Statistical tests vs A0
    a0 = ab_records["A0_Full"]
    ab_df_rows = []
    for name, arr in ab_records.items():
        if name == "A0_Full":
            continue
        from scipy.stats import ttest_rel, wilcoxon
        t, p_t = ttest_rel(a0, arr)
        diff = a0 - arr
        w, p_w = (
            wilcoxon(a0, arr, zero_method="wilcox", alternative="two-sided")
            if not np.allclose(diff, 0)
            else (float("nan"), float("nan"))
        )
        d = (a0.mean() - arr.mean()) / (diff.std() + 1e-9)
        ab_df_rows.append({
            "Ablation": name,
            "Mean_F1": round(arr.mean(), 4),
            "Median_F1": round(float(np.median(arr)), 4),
            "Std_F1": round(arr.std(), 4),
            "A0_Mean": round(a0.mean(), 4),
            "Delta_F1": round(a0.mean() - arr.mean(), 4),
            "t-stat": round(float(t), 3),
            "p-val(t)": round(float(p_t), 4),
            "W-stat": round(float(w), 1) if not np.isnan(w) else float("nan"),
            "p-val(W)": round(float(p_w), 4) if not np.isnan(p_w) else float("nan"),
            "Cohen_d": round(float(d), 3),
        })

    ab_stats = pd.DataFrame(ab_df_rows)
    ab_stats.to_csv(out_tables / "ablation_study.csv", index=False)
    logger.info("Ablation study saved → %s", out_tables / "ablation_study.csv")
    logger.info("\n%s", ab_stats[["Ablation", "Mean_F1", "Delta_F1", "p-val(t)", "Cohen_d"]].to_string(index=False))

    if ckpt_path.exists():
        ckpt_path.unlink()


if __name__ == "__main__":
    main()
