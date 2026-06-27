#!/usr/bin/env python3
"""
scripts/generate_figures.py
============================
Generate all publication figures (300 DPI, PNG + PDF) from saved results.

Usage:
    python scripts/generate_figures.py [--config configs/experiment.yaml]

Requires that scripts/train.py and scripts/ablation.py have been run first.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from utils.config import load_yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")
logger = logging.getLogger("brf_ted.figures")

# ── Plot theme ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi": 300, "figure.facecolor": "#0F0F1A",
    "axes.facecolor": "#1A1A2E", "axes.edgecolor": "#3A3A5C",
    "axes.labelcolor": "#E0E0F0", "xtick.color": "#A0A0C0",
    "ytick.color": "#A0A0C0", "text.color": "#E0E0F0",
    "grid.color": "#2A2A4A", "grid.alpha": 0.4,
    "legend.facecolor": "#1A1A2E", "legend.edgecolor": "#3A3A5C",
    "font.family": "monospace", "font.size": 9,
    "axes.titlesize": 11, "axes.labelsize": 9,
})
PAL = {"v": "#7C3AED", "c": "#06B6D4", "a": "#F59E0B", "g": "#10B981", "r": "#EF4444", "n": "#6B7280"}
MODEL_COLORS = {
    "BRF-TED v4": "#7C3AED", "Random Forest": "#06B6D4",
    "XGBoost": "#F59E0B", "LightGBM": "#10B981", "CatBoost": "#EF4444",
}
CLASS_NAMES = {0: "Low Stress", 1: "Moderate", 2: "High Stress"}
SEED = 42


def save_fig(fig: plt.Figure, stem: str, figs_dir: Path) -> None:
    fig.savefig(figs_dir / f"{stem}.png", bbox_inches="tight", dpi=300)
    fig.savefig(figs_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    logger.info("  ✓ %s.png/.pdf", stem)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate BRF-TED Figures")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--paths-config", default="configs/paths.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths_cfg = load_yaml(args.paths_config)

    tables_dir = Path(paths_cfg["results"]["tables"])
    figs_dir = Path(paths_cfg["results"]["figures"])
    shap_dir = Path(paths_cfg["results"]["shap"])
    loso_dir = Path(paths_cfg["results"]["loso"])
    figs_dir.mkdir(parents=True, exist_ok=True)

    # Load results
    loso_results_path = loso_dir / "loso_results.json"
    if not loso_results_path.exists():
        logger.error("LOSO results not found. Run scripts/train.py first.")
        sys.exit(1)

    with open(loso_results_path) as f:
        results = json.load(f)

    res_df = pd.DataFrame(results)

    # ── FIG 3: LOSO F1 per student ──────────────────────────────────────────
    fold_f1 = res_df[["student", "macro_f1"]].sort_values("macro_f1", ascending=False)
    colors = [PAL["g"] if v >= 0.8 else PAL["a"] if v >= 0.6 else PAL["r"] for v in fold_f1["macro_f1"]]
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.bar(range(len(fold_f1)), fold_f1["macro_f1"].values, color=colors, edgecolor="#3A3A5C", lw=0.5)
    ax.axhline(fold_f1["macro_f1"].mean(), color=PAL["c"], ls="--", lw=1.5,
               label=f'Mean={fold_f1["macro_f1"].mean():.3f}')
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Student (sorted by F1)")
    ax.set_ylabel("Macro-F1")
    ax.set_title("BRF-TED v4 — LOSO Macro-F1 per Student", fontweight="bold")
    ax.set_xticks(range(len(fold_f1)))
    ax.set_xticklabels(fold_f1["student"].values, rotation=90, fontsize=7)
    ax.legend()
    ax.set_facecolor("#1A1A2E")
    fig.patch.set_facecolor("#0F0F1A")
    fig.tight_layout()
    save_fig(fig, "fig03_loso_f1_per_student", figs_dir)

    # ── FIG 5: Confusion Matrix ──────────────────────────────────────────────
    all_true = np.concatenate([f["y_true"] for f in results])
    all_pred = np.concatenate([f["y_pred"] for f in results])
    cm = confusion_matrix(all_true, all_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    cmap_cm = LinearSegmentedColormap.from_list("bv", ["#0F0F1A", "#3730A3", "#7C3AED", "#E0E0F0"])
    im = ax.imshow(cm_norm, cmap=cmap_cm, vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, shrink=0.8, label="Normalised rate")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm_norm[i,j]:.2f}\n({cm[i,j]})",
                    ha="center", va="center",
                    color="white" if cm_norm[i, j] < 0.5 else "black", fontsize=10)
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels([CLASS_NAMES[k] for k in [0, 1, 2]], rotation=20)
    ax.set_yticklabels([CLASS_NAMES[k] for k in [0, 1, 2]])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix — BRF-TED v4 (LOSO Aggregate)", fontweight="bold")
    fig.patch.set_facecolor("#0F0F1A")
    fig.tight_layout()
    save_fig(fig, "fig05_confusion_matrix", figs_dir)

    # ── FIG 8: SHAP Beeswarm ──────────────────────────────────────────────────
    shap_path = shap_dir / "shap_values.csv"
    if shap_path.exists():
        shap_df = pd.read_csv(shap_path)
        top_feats = (
            shap_df.groupby("feature")["shap_val"]
            .apply(lambda x: np.abs(x).mean())
            .sort_values(ascending=False)
            .head(15)
            .index.tolist()
        )
        shap_top = shap_df[shap_df["feature"].isin(top_feats)].copy()
        feat_order = (
            shap_top.groupby("feature")["shap_val"]
            .apply(lambda x: np.abs(x).mean())
            .sort_values(ascending=True)
            .index.tolist()
        )
        rng = np.random.default_rng(SEED)
        fig, ax = plt.subplots(figsize=(9, 7))
        for yi, feat in enumerate(feat_order):
            sub = shap_top[shap_top["feature"] == feat]
            jitter = rng.uniform(-0.3, 0.3, len(sub))
            sc = ax.scatter(sub["shap_val"], yi + jitter,
                            c=sub["feat_val"], cmap="coolwarm", s=8, alpha=0.6, linewidths=0)
        ax.set_yticks(range(len(feat_order)))
        ax.set_yticklabels(feat_order, fontsize=8)
        ax.axvline(0, color="#888", lw=0.8, ls="--")
        ax.set_xlabel("SHAP value (impact on log-odds)")
        ax.set_title("SHAP Beeswarm — Top 15 Features (BRF-TED v4)", fontweight="bold")
        cbar = plt.colorbar(sc, ax=ax, shrink=0.6)
        cbar.set_label("Feature value", fontsize=8)
        ax.set_facecolor("#1A1A2E")
        fig.patch.set_facecolor("#0F0F1A")
        fig.tight_layout()
        save_fig(fig, "fig08_shap_beeswarm", figs_dir)
    else:
        logger.warning("SHAP values not found. Skipping fig08.")

    # ── FIG 7: Ablation Bar Chart ─────────────────────────────────────────────
    ab_path = tables_dir / "ablation_study.csv"
    if ab_path.exists():
        ab_stats = pd.read_csv(ab_path)
        a0_mean = ab_stats["A0_Mean"].iloc[0]
        ab_plot = ab_stats.sort_values("Mean_F1", ascending=True)
        ab_colors = [PAL["r"] if p < 0.05 else PAL["n"] for p in ab_plot["p-val(t)"]]
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh(ab_plot["Ablation"], ab_plot["Mean_F1"], color=ab_colors, edgecolor="#3A3A5C", lw=0.8)
        ax.axvline(a0_mean, color=PAL["c"], ls="--", lw=1.5, label=f"A0 Full = {a0_mean:.4f}")
        for i, (_, row) in enumerate(ab_plot.iterrows()):
            ax.text(row["Mean_F1"] + 0.002, i,
                    f'{row["Mean_F1"]:.4f}  (Δ={row["Delta_F1"]:+.4f})', va="center", fontsize=8)
        ax.set_xlabel("Macro-F1")
        ax.set_title("Ablation Study — Module Contribution (LOSO Ensemble)", fontweight="bold")
        ax.legend(handles=[
            ax.get_lines()[0],
            Patch(facecolor=PAL["r"], label="p<0.05 (significant drop)"),
            Patch(facecolor=PAL["n"], label="p≥0.05"),
        ], loc="lower right")
        ax.set_facecolor("#1A1A2E")
        fig.patch.set_facecolor("#0F0F1A")
        fig.tight_layout()
        save_fig(fig, "fig07_ablation_study", figs_dir)
    else:
        logger.warning("Ablation results not found. Skipping fig07.")

    # ── FIG 10: Performance Radar Chart ──────────────────────────────────────
    cats = ["Accuracy", "Macro-F1", "Precision", "Recall", "Balanced Acc", "AUC-OVR"]
    metric_keys = ["accuracy", "macro_f1", "precision", "recall", "balanced_acc", "auc_ovr"]
    v4_vals = [res_df[k].mean() for k in metric_keys]
    N = len(cats)
    angles = [n / float(N) * 2 * np.pi for n in range(N)] + [0]
    v4_vals_r = v4_vals + [v4_vals[0]]
    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(111, polar=True)
    fig.patch.set_facecolor("#0F0F1A")
    ax.set_facecolor("#1A1A2E")
    ax.fill(angles, v4_vals_r, alpha=0.25, color=PAL["v"])
    ax.plot(angles, v4_vals_r, color=PAL["v"], lw=2, label="BRF-TED v4")
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(cats, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.yaxis.set_tick_params(labelcolor="#A0A0C0")
    ax.set_title("BRF-TED v4 — Performance Radar", fontweight="bold", y=1.08)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1))
    save_fig(fig, "fig10_radar_metrics", figs_dir)

    logger.info("All figures saved to %s", figs_dir)


if __name__ == "__main__":
    main()
