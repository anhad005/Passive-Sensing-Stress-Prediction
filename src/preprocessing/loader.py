"""
Data loading and validation for the StudentLife dataset.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Set, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

NON_FEATURE_COLUMNS: Set[str] = {"uid", "date", "label", "stress_score"}
CLASS_NAMES = {0: "Low Stress", 1: "Moderate", 2: "High Stress"}


def load_dataset(
    csv_path: str | Path,
    parse_dates: List[str] | None = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Load and validate the StudentLife CSV dataset.

    Parameters
    ----------
    csv_path : path to the raw CSV file.
    parse_dates : list of columns to parse as datetime.

    Returns
    -------
    df : Sorted DataFrame with uid, date, label, and raw features.
    feat_cols : List of base feature column names.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. "
            "Please download the StudentLife dataset and place it at the configured path."
        )

    parse_dates = parse_dates or ["date"]
    df = pd.read_csv(csv_path, parse_dates=parse_dates)
    df = df.sort_values(["uid", "date"]).reset_index(drop=True)

    feat_cols = [c for c in df.columns if c not in NON_FEATURE_COLUMNS]

    logger.info("Dataset loaded: shape=%s", df.shape)
    logger.info("N students    : %d", df["uid"].nunique())
    logger.info("Date range    : %s → %s", df["date"].min().date(), df["date"].max().date())
    logger.info("Base features : %d", len(feat_cols))
    logger.info("Label classes : %s", sorted(df["label"].unique()))
    logger.info("Missing values: %d", df.isnull().sum().sum())

    return df, feat_cols


def audit_dataset(df: pd.DataFrame, feat_cols: List[str]) -> None:
    """Print a data audit report to the logger."""
    class_dist = df["label"].value_counts().sort_index()
    n = len(df)
    for cls, cnt in class_dist.items():
        logger.info(
            "Class %d (%s): %d (%.1f%%)",
            cls, CLASS_NAMES.get(cls, cls), cnt, 100 * cnt / n,
        )
    per_student = df.groupby("uid").size()
    logger.info(
        "Per-student records: %.1f ± %.1f  [%d, %d]",
        per_student.mean(), per_student.std(),
        per_student.min(), per_student.max(),
    )
