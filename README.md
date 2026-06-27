# BRF-TED: Behavioral Rhythm Fusion with Temporal Exposure Deviation for Passive Sensing Stress Prediction

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![GitHub Stars](https://img.shields.io/github/stars/yourusername/BRF-TED-Passive-Sensing-Stress-Prediction?style=social)](https://github.com/yourusername/BRF-TED-Passive-Sensing-Stress-Prediction)
[![GitHub Issues](https://img.shields.io/github/issues/yourusername/BRF-TED-Passive-Sensing-Stress-Prediction)](https://github.com/yourusername/BRF-TED-Passive-Sensing-Stress-Prediction/issues)
[![Last Commit](https://img.shields.io/github/last-commit/yourusername/BRF-TED-Passive-Sensing-Stress-Prediction)](https://github.com/yourusername/BRF-TED-Passive-Sensing-Stress-Prediction/commits)

---

## 📄 Research Paper

**"Behavioral Rhythm Fusion and Temporal Exposure Deviation for Passive Sensing Stress Prediction in University Students"**

> *Submitted to [Conference/Journal Name], 2025*

---

## 📌 Abstract

We present **BRF-TED** (Behavioral Rhythm Fusion + Temporal Exposure Deviation), a novel passive sensing framework for predicting psychological stress in university students from smartphone behavioral data. BRF-TED captures multi-scale temporal behavioral rhythms (lags, rolling statistics, deltas), models each student's deviation from their personal behavioral baseline (TED), and introduces Social Withdrawal Index (SWI) and behavioral stability composites as interpretable stress biomarkers.

A soft-voting ensemble of four gradient-boosted tree models (XGBoost, LightGBM, CatBoost, Random Forest), trained on features selected via a Borda rank fusion of mutual information and permutation importance, is evaluated using Leave-One-Subject-Out (LOSO) cross-validation on the **StudentLife dataset** (N=49 students). Comprehensive ablation studies, SHAP explanations, and statistical significance testing demonstrate the contribution of each framework component.

---

## 🔑 Key Contributions

1. **Behavioral Rhythm Fusion (BRF)**: Multi-scale temporal feature engineering capturing lagged values, rolling statistics, and first/weekly deltas across all sensor modalities.
2. **Temporal Exposure Deviation (TED)**: Per-student deviation from a 14-day rolling personal behavioral baseline, enabling individualized stress modeling.
3. **Social Withdrawal Index (SWI)**: A composite biomarker aggregating social signal features sensitive to stress-induced withdrawal behaviors.
4. **Behavioral Stability Features**: Coefficient-of-variation composites capturing within-person routine disruption.
5. **Borda Feature Selection**: Consensus ranking of features via mutual information and RF permutation importance for robust dimensionality reduction.
6. **Soft-Voting Ensemble**: Calibrated probability fusion across XGBoost, LightGBM, CatBoost, and Random Forest.
7. **Rigorous Evaluation**: LOSO cross-validation, fair baseline comparisons on identical engineered features, comprehensive ablation (A0–A7), SHAP explainability, ICC analysis, Jaccard feature similarity, temporal persistence baseline, and paired statistical tests.

---

## 📁 Repository Structure

```
BRF-TED-Passive-Sensing-Stress-Prediction/
│
├── README.md                       # This file
├── LICENSE                         # MIT License
├── CITATION.cff                    # Citation metadata
├── requirements.txt                # Python dependencies
├── environment.yml                 # Conda environment
├── setup.py                        # Package setup
├── .gitignore
│
├── docs/                           # Extended documentation
│   ├── methodology.md              # BRF-TED framework description
│   ├── architecture.md             # System architecture
│   ├── experimental_protocol.md    # Complete experimental protocol
│   └── reproducibility.md         # Step-by-step reproducibility guide
│
├── data/                           # Data directory (gitignored raw data)
│   ├── README.md                   # Data preparation instructions
│   ├── raw/                        # Original StudentLife CSV
│   ├── processed/                  # Preprocessed data
│   └── feature_matrix/             # Engineered feature matrices
│
├── src/                            # Core library
│   ├── preprocessing/              # Data loading & validation
│   ├── feature_engineering/        # BRF + TED + SWI + Stability
│   ├── feature_selection/          # Borda rank fusion
│   ├── models/                     # Individual model wrappers
│   ├── ensemble/                   # Soft-voting ensemble
│   ├── evaluation/                 # LOSO & metrics
│   ├── explainability/             # SHAP analysis
│   ├── visualization/              # Figure generation
│   ├── statistics/                 # Statistical tests
│   └── utils/                      # Shared utilities
│
├── experiments/                    # Standalone experiment modules
│   ├── loso/                       # Main LOSO evaluation
│   ├── ablation/                   # Ablation study (A0–A7)
│   ├── baselines/                  # Fair baseline comparisons
│   ├── shap/                       # SHAP explainability
│   ├── runtime/                    # Runtime analysis
│   └── notebooks/                  # Original research notebooks
│
├── configs/                        # YAML configuration files
│   ├── dataset.yaml
│   ├── models.yaml
│   ├── experiment.yaml
│   └── paths.yaml
│
├── results/                        # Outputs (gitignored except structure)
│   ├── tables/
│   ├── figures/
│   ├── shap/
│   ├── ablation/
│   ├── loso/
│   └── statistical_tests/
│
├── scripts/                        # End-to-end runnable scripts
│   ├── preprocess.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluate.py
│   ├── ablation.py
│   ├── shap_analysis.py
│   ├── statistical_tests.py
│   └── generate_figures.py
│
└── assets/                         # Static assets
    ├── architecture.png
    ├── pipeline.png
    └── workflow.png
```

---

## 🛠 Installation

### Option 1: pip (recommended)

```bash
git clone https://github.com/yourusername/BRF-TED-Passive-Sensing-Stress-Prediction.git
cd BRF-TED-Passive-Sensing-Stress-Prediction
pip install -r requirements.txt
pip install -e .
```

### Option 2: Conda environment

```bash
conda env create -f environment.yml
conda activate brf-ted
pip install -e .
```

### Requirements

- Python 3.8+
- See `requirements.txt` for full dependency list

---

## 📦 Dataset Preparation

BRF-TED is evaluated on the **StudentLife dataset** (Wang et al., 2014).

1. Download the dataset from [https://studentlife.cs.dartmouth.edu/](https://studentlife.cs.dartmouth.edu/)
2. Place the raw CSV file at:
   ```
   data/raw/studentlife_real_dataset.csv
   ```
3. Run preprocessing:
   ```bash
   python scripts/preprocess.py --config configs/dataset.yaml
   ```

The processed dataset will be written to `data/processed/`.

See `data/README.md` for the expected CSV schema and column descriptions.

---

## 🚀 Running Experiments

### Full Pipeline (recommended)

```bash
# 1. Preprocess
python scripts/preprocess.py

# 2. Feature engineering (BRF + TED + SWI + Stability)
python scripts/feature_engineering.py

# 3. LOSO evaluation
python scripts/train.py

# 4. Evaluate and generate tables
python scripts/evaluate.py

# 5. Ablation study
python scripts/ablation.py

# 6. SHAP analysis
python scripts/shap_analysis.py

# 7. Statistical significance tests
python scripts/statistical_tests.py

# 8. Generate all publication figures
python scripts/generate_figures.py
```

### Individual Experiments

```bash
# LOSO evaluation only
python experiments/loso/run_loso.py --config configs/experiment.yaml

# Ablation study only
python experiments/ablation/run_ablation.py --config configs/experiment.yaml

# Baseline comparisons
python experiments/baselines/run_baselines.py --config configs/experiment.yaml
```

---

## 📊 Reproducing Results

All experiments use fixed random seeds (`SEED=42`) set globally for NumPy, Python, and all model libraries. Full reproducibility is guaranteed when:

- Using the same Python and package versions specified in `requirements.txt`
- Running on the same hardware (minor floating-point differences may appear across CPUs)

Expected LOSO results (N=49 students):

| Metric        | Mean ± Std | Median | 95% CI |
|---------------|------------|--------|--------|
| Accuracy      | — | — | — |
| Macro-F1      | — | — | — |
| AUC-OVR       | — | — | — |
| Cohen's κ     | — | — | — |
| Balanced Acc  | — | — | — |

*(Results populate after running the pipeline on your StudentLife data copy.)*

See `results/tables/brf_ted_v4_main_results.csv` for populated values.

---

## 🔬 Ablation Studies

Eight ablation configurations (A0–A7) are evaluated, each removing exactly one module group:

| Config | Removed Module | Description |
|--------|----------------|-------------|
| A0 | — | Full BRF-TED ensemble (baseline) |
| A1 | BRF Lags | Remove lag-1, lag-3, lag-7 features |
| A2 | BRF Rolling | Remove rolling mean/std features |
| A3 | BRF Deltas | Remove 1-day and 7-day deltas |
| A4 | TED | Remove temporal deviation features |
| A5 | SWI | Remove Social Withdrawal Index |
| A6 | Stability | Remove behavioral stability composites |
| A7 | Cross-Modal | Remove cross-modal interaction features |

```bash
python scripts/ablation.py --output results/ablation/
```

Results: `results/tables/ablation_study.csv`

---

## 🔍 SHAP Analysis

SHAP explanations are computed using TreeExplainer on XGBoost per LOSO fold:

```bash
python scripts/shap_analysis.py --output results/shap/
```

Outputs:
- `results/shap/shap_values.csv` — per-instance SHAP values
- `results/figures/fig08_shap_beeswarm.png` — beeswarm plot (top 15 features)

---

## 📐 Statistical Tests

Paired Wilcoxon signed-rank tests and paired t-tests are run for:
- BRF-TED vs each individual baseline (Macro-F1, N=49 folds)
- Each ablation variant vs A0 Full

```bash
python scripts/statistical_tests.py
```

Results: `results/tables/baseline_stats.csv`, `results/tables/ablation_study.csv`

---

## 🖼 Generated Figures

All figures are saved at 300 DPI in both PNG and PDF formats:

| Figure | Description |
|--------|-------------|
| fig01_class_distribution | StudentLife label class distribution |
| fig02_per_student_counts | Per-student record counts |
| fig03_loso_f1_per_student | LOSO Macro-F1 per student |
| fig04_model_comparison | Fair baseline comparison bar chart |
| fig05_confusion_matrix | Aggregated LOSO confusion matrix |
| fig06_perclass_f1_boxplot | Per-class F1 distribution |
| fig07_ablation_study | Ablation module contribution |
| fig08_shap_beeswarm | SHAP beeswarm (top 15 features) |
| fig09_correlation_matrix | Base feature correlation matrix |
| fig10_radar_metrics | Performance radar chart |
| fig11_stress_transition_matrix | Day-to-day stress transition probabilities |
| fig12_per_participant_f1 | Per-participant F1 vs sample count |
| fig13_jaccard_feature_similarity | Cross-student feature selection similarity |

```bash
python scripts/generate_figures.py
```

---

## 📝 Citation

If you use this code or the BRF-TED framework in your research, please cite:

```bibtex
@inproceedings{brf_ted_2025,
  title     = {Behavioral Rhythm Fusion and Temporal Exposure Deviation for
               Passive Sensing Stress Prediction in University Students},
  author    = {Author, First and Author, Second},
  booktitle = {Proceedings of [Conference Name]},
  year      = {2025},
  pages     = {--},
  doi       = {10.xxxx/xxxxxx},
  url       = {https://github.com/yourusername/BRF-TED-Passive-Sensing-Stress-Prediction}
}
```

Also see `CITATION.cff` for machine-readable citation metadata.

---

## 📜 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- **StudentLife dataset**: Wang et al., "StudentLife: Assessing Mental Health, Academic Performance and Behavioral Trends of College Students using Smartphones", UbiComp 2014.
- **SHAP**: Lundberg & Lee, "A Unified Approach to Interpreting Model Predictions", NeurIPS 2017.
- **XGBoost / LightGBM / CatBoost**: Chen et al. (2016), Ke et al. (2017), Prokhorenkova et al. (2018).

---

## 📧 Contact

For questions about the research or codebase, please open a [GitHub Issue](https://github.com/yourusername/BRF-TED-Passive-Sensing-Stress-Prediction/issues) or contact the corresponding author at `[email@institution.edu]`.
