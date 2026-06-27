"""
BRF-TED Feature Engineering
============================
Implements:
  - Behavioral Rhythm Fusion (BRF): lags, rolling statistics, deltas
  - Temporal Exposure Deviation (TED): per-student deviation from 14-day baseline
  - Social Withdrawal Index (SWI): composite social signal biomarker
  - Behavioral Stability: coefficient-of-variation composites
  - Cross-Modal Interaction features
"""
from __future__ import annotations

import logging
import time
from typing import List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Social-signal columns used to compute SWI
SWI_COLUMNS = [
    "call_count",
    "sms_count",
    "conversation_count",
    "conversation_duration_mean",
]

# Rolling window sizes (days)
ROLLING_WINDOWS = [3, 7, 14]

# Lag steps (days)
LAG_STEPS = [1, 3, 7]

# TED baseline window (days)
TED_BASELINE_WINDOW = 14
TED_MIN_PERIODS = 3


def engineer_features(
    df_raw: pd.DataFrame,
    feat_cols: List[str],
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Apply BRF-TED feature engineering to all students.

    For each base feature column and each student:
      BRF Lags    : f_lag1, f_lag3, f_lag7
      BRF Rolling : f_rm3, f_rm7, f_rm14, f_rs3, f_rs7, f_rs14
      BRF Deltas  : f_d1, f_d7
      TED         : f_ted  (signed deviation from 14-day baseline)
                    f_ted_abs (absolute deviation)

    Then student-level composites:
      behavioral_consistency, behavioral_instability, behavioral_variability
      swi, swi_7d_mean
      activity_x_audio, unlock_x_conv

    Parameters
    ----------
    df_raw    : Raw DataFrame with uid, date, label, and feat_cols.
    feat_cols : List of base feature column names to expand.

    Returns
    -------
    df_eng   : DataFrame with all engineered features.
    eng_cols : List of engineered feature column names (excludes id/label).
    """
    NON_FEAT = {"uid", "date", "label", "stress_score"}
    t0 = time.time()
    dfs = []

    for uid, grp in df_raw.groupby("uid"):
        g = grp.sort_values("date").copy()

        for col in feat_cols:
            s = g[col].ffill().fillna(0)

            # ── BRF: Lags ────────────────────────────────────────────────────
            for lag in LAG_STEPS:
                g[f"{col}_lag{lag}"] = s.shift(lag)

            # ── BRF: Rolling statistics ───────────────────────────────────────
            for w in ROLLING_WINDOWS:
                g[f"{col}_rm{w}"] = s.rolling(w, min_periods=1).mean()
                g[f"{col}_rs{w}"] = (
                    s.rolling(w, min_periods=1).std().fillna(0)
                )

            # ── BRF: Deltas ───────────────────────────────────────────────────
            g[f"{col}_d1"] = s.diff(1)
            g[f"{col}_d7"] = s.diff(7)

            # ── TED: Deviation from 14-day personal baseline ──────────────────
            baseline = (
                s.rolling(TED_BASELINE_WINDOW, min_periods=TED_MIN_PERIODS)
                .mean()
                .fillna(s.expanding().mean())
            )
            g[f"{col}_ted"] = s - baseline
            g[f"{col}_ted_abs"] = (s - baseline).abs()

        # ── Behavioral Stability composites ───────────────────────────────────
        rm7_mat = pd.concat(
            [g[f"{c}_rm7"] for c in feat_cols], axis=1
        ).values
        rs7_mat = pd.concat(
            [g[f"{c}_rs7"] for c in feat_cols], axis=1
        ).values
        cv_mat = rs7_mat / (np.abs(rm7_mat) + 1e-8)

        g["behavioral_consistency"] = 1.0 / (1.0 + cv_mat.mean(axis=1))
        g["behavioral_instability"] = cv_mat.mean(axis=1)
        g["behavioral_variability"] = cv_mat.std(axis=1)

        # ── Social Withdrawal Index (SWI) ─────────────────────────────────────
        soc_cols = [c for c in SWI_COLUMNS if c in feat_cols]
        if soc_cols:
            g["swi"] = -g[soc_cols].mean(axis=1)
            g["swi_7d_mean"] = g["swi"].rolling(7, min_periods=1).mean()
        else:
            logger.warning("SWI columns not found for student %s; SWI set to 0.", uid)
            g["swi"] = 0.0
            g["swi_7d_mean"] = 0.0

        # ── Cross-modal interaction features ──────────────────────────────────
        if "activity_mean" in g.columns and "audio_mean" in g.columns:
            g["activity_x_audio"] = g["activity_mean"] * g["audio_mean"]
        else:
            g["activity_x_audio"] = 0.0

        if "unlock_count" in g.columns and "conversation_count" in g.columns:
            g["unlock_x_conv"] = g["unlock_count"] * g["conversation_count"]
        else:
            g["unlock_x_conv"] = 0.0

        dfs.append(g)

    df_eng = pd.concat(dfs, ignore_index=True)
    eng_cols = [c for c in df_eng.columns if c not in NON_FEAT]

    # Fill any remaining NaNs (from lags/diffs at the start of each student's window)
    df_eng[eng_cols] = df_eng[eng_cols].fillna(0)
    df_eng = df_eng.reset_index(drop=True)

    elapsed = time.time() - t0
    logger.info(
        "Feature engineering complete in %.1fs — total features: %d  NaN remaining: %d",
        elapsed, len(eng_cols), df_eng[eng_cols].isnull().sum().sum(),
    )
    return df_eng, eng_cols
