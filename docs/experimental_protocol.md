# Experimental Protocol

## Dataset: StudentLife

- **Source**: Wang et al., UbiComp 2014 ([https://studentlife.cs.dartmouth.edu/](https://studentlife.cs.dartmouth.edu/))
- **Participants**: N=49 Dartmouth undergraduate/graduate students
- **Study duration**: ~10 weeks (Spring 2013 semester)
- **Passive sensing modalities**: physical activity, ambient audio, phone usage (calls, SMS), app usage, conversation detection, sleep, location

## Pipeline Stages

```
StudentLife Dataset (CSV)
        │
        ▼
1. Preprocessing
   ├── Sort by (uid, date)
   ├── Forward-fill + zero-fill missing values
   └── Audit: shape, class distribution, per-student counts

        │
        ▼
2. Feature Engineering (BRF-TED)
   ├── BRF Lags       (lag 1, 3, 7 days per feature)
   ├── BRF Rolling    (mean + std: 3, 7, 14 days per feature)
   ├── BRF Deltas     (diff 1, 7 days per feature)
   ├── TED            (deviation from 14-day personal baseline)
   ├── TED_abs        (absolute deviation)
   ├── Behavioral Stability (CoV composites)
   ├── SWI            (Social Withdrawal Index)
   └── Cross-modal    (activity×audio, unlock×conversation)

        │
        ▼
3. LOSO Cross-Validation (N=49 folds)
   For each student s:
   ├── Train: data from all 48 other students
   ├── Test:  data from student s
   ├── Borda Feature Selection (MI + RF, top-100)
   ├── Train 4 classifiers (XGB, LGB, CB, RF)
   ├── Soft-vote ensemble
   ├── Compute 8 metrics
   └── SHAP explanations (XGBoost TreeExplainer)

        │
        ▼
4. Aggregate Metrics
   Mean ± Std, Median, 95% CI across 49 folds

        │
        ▼
5. Fair Baseline Comparison
   Same LOSO protocol + same engineered features
   for each individual component model

        │
        ▼
6. Ablation Study (A0–A7)
   Remove one module group per configuration
   Paired t-test + Wilcoxon vs A0_Full

        │
        ▼
7. Publication Analyses
   ├── ICC (label reliability)
   ├── Jaccard feature similarity
   ├── Temporal persistence baseline
   ├── Stress transition matrix
   ├── Per-participant analysis
   └── Error analysis

        │
        ▼
8. SHAP Analysis
   Top-15 features by mean absolute SHAP
   Beeswarm plot

        │
        ▼
9. Statistical Tests
   Paired t-test + Wilcoxon (BRF-TED vs baselines)
   Cohen's d effect sizes

        │
        ▼
10. Results
    Tables: CSV files in results/tables/
    Figures: PNG + PDF at 300 DPI in results/figures/
```

## Hyperparameters

All hyperparameters were fixed (no grid search) to avoid overfitting the LOSO evaluation:

| Component | Hyperparameter | Value |
|-----------|---------------|-------|
| XGBoost | n_estimators | 300 |
| XGBoost | max_depth | 5 |
| XGBoost | learning_rate | 0.05 |
| XGBoost | subsample | 0.8 |
| XGBoost | colsample_bytree | 0.8 |
| LightGBM | n_estimators | 300 |
| LightGBM | max_depth | 5 |
| LightGBM | learning_rate | 0.05 |
| LightGBM | num_leaves | 31 |
| CatBoost | iterations | 300 |
| CatBoost | depth | 5 |
| CatBoost | learning_rate | 0.05 |
| Random Forest | n_estimators | 300 |
| Random Forest | min_samples_leaf | 2 |
| Borda selection | top_k | 100 |
| Borda selection | RF selector n_estimators | 80 |
| TED baseline | window | 14 days |
| TED baseline | min_periods | 3 |
| All models | random_seed | 42 |

## Class Weighting

All classifiers use `sklearn.utils.class_weight.compute_sample_weight('balanced', y)` to address class imbalance without artificially upsampling the training data.
