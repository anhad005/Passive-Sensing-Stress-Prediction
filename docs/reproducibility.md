# Reproducibility Guide

This document describes every step required to exactly reproduce the BRF-TED results from the paper.

---

## Environment Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/BRF-TED-Passive-Sensing-Stress-Prediction.git
cd BRF-TED-Passive-Sensing-Stress-Prediction

# Create Conda environment (recommended)
conda env create -f environment.yml
conda activate brf-ted

# Or: pip install
pip install -r requirements.txt
pip install -e .
```

### Package versions (critical for exact reproducibility)

| Package | Version |
|---------|---------|
| Python | 3.10 |
| numpy | 1.23+ |
| pandas | 1.5+ |
| scikit-learn | 1.1+ |
| xgboost | 1.7+ |
| lightgbm | 3.3+ |
| catboost | 1.1+ |
| shap | 0.41+ |

---

## Dataset

Download the StudentLife dataset from [https://studentlife.cs.dartmouth.edu/](https://studentlife.cs.dartmouth.edu/) and place the processed CSV at:

```
data/raw/studentlife_real_dataset.csv
```

Expected CSV columns (minimum):
- `uid` — student ID
- `date` — observation date (YYYY-MM-DD)
- `label` — stress class (0=Low, 1=Moderate, 2=High)
- `stress_score` — continuous stress score
- Activity, audio, phone usage, social interaction feature columns

---

## Execution Order

Run scripts in this exact order:

```bash
# Step 1: Preprocess (validate + sort data)
python scripts/preprocess.py

# Step 2: Feature engineering
python scripts/feature_engineering.py

# Step 3: Main LOSO training (≈15–20 min on 49 students)
python scripts/train.py

# Step 4: Evaluate and generate tables
python scripts/evaluate.py

# Step 5: Ablation study (≈7× longer than Step 3)
python scripts/ablation.py

# Step 6: SHAP analysis (included in train.py; can regenerate from saved values)
python scripts/shap_analysis.py

# Step 7: Statistical significance tests
python scripts/statistical_tests.py

# Step 8: Generate all publication figures
python scripts/generate_figures.py
```

---

## Random Seeds

All random sources are fixed to `SEED=42`:

```python
import os, random
import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

# XGBoost: random_state=42
# LightGBM: random_state=42
# CatBoost: random_seed=42
# RandomForest: random_state=42
# mutual_info_classif: random_state=42
```

---

## Hardware Notes

- Results were produced on a machine with 8 CPU cores.
- LOSO runtime: ~15–20 minutes on modern hardware.
- Ablation runtime: ~7× LOSO runtime (8 configurations).
- Minor floating-point differences may occur across different CPU architectures (expected; does not affect reported means/conclusions).

---

## Expected Output Files

After running all scripts, the following files should be present:

```
results/
├── tables/
│   ├── loso_summary.csv
│   ├── loso_per_fold.csv
│   ├── baseline_comparison.csv
│   ├── baseline_stats.csv
│   ├── ablation_study.csv
│   ├── brf_ted_v4_main_results.csv
│   ├── feature_statistics.csv
│   ├── icc_analysis.csv
│   ├── jaccard_feature_similarity.csv
│   ├── temporal_persistence_baseline.csv
│   ├── stress_transition_matrix.csv
│   ├── per_participant_analysis.csv
│   ├── error_analysis.csv
│   └── perclass_report.csv
├── figures/
│   ├── fig03_loso_f1_per_student.png/.pdf
│   ├── fig05_confusion_matrix.png/.pdf
│   ├── fig07_ablation_study.png/.pdf
│   ├── fig08_shap_beeswarm.png/.pdf
│   ├── fig10_radar_metrics.png/.pdf
│   └── ...
└── shap/
    └── shap_values.csv
```

---

## Checkpointing

The ablation script saves a checkpoint after each configuration:

```
results/ablation/ablation_checkpoint.pkl
```

If interrupted, restart `scripts/ablation.py` and it will resume from the last completed configuration.
