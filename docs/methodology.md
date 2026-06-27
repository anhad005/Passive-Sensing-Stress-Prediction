# BRF-TED Methodology

## Framework Overview

BRF-TED (**Behavioral Rhythm Fusion** + **Temporal Exposure Deviation**) is a passive sensing framework that predicts psychological stress in university students by modeling behavioral patterns captured via smartphone sensors over time.

The key insight is that stress does not manifest as a single snapshot of behavior but as a **disruption of an individual's normal behavioral rhythm**. BRF-TED operationalizes this by (1) constructing rich temporal representations of each sensor modality (BRF), and (2) computing deviation from each student's own personalized behavioral baseline (TED).

---

## 1. Behavioral Rhythm Fusion (BRF)

For each base feature `f` and each student, BRF generates three families of temporal descriptors applied to the forward-filled sensor time series `s_t`:

### 1.1 Lags

Captures short-term autocorrelation and memory effects:

```
f_lag1 = s_{t-1}
f_lag3 = s_{t-3}
f_lag7 = s_{t-7}
```

Past behavior is a strong predictor of current stress state. Lags provide the model direct access to recent history without relying solely on the current day's reading.

### 1.2 Rolling Statistics

Captures medium-term behavioral tendencies:

```
f_rmW  = (1/W) * Σ_{i=0}^{W-1} s_{t-i}    (rolling mean, W ∈ {3, 7, 14})
f_rsW  = std(s_{t-W+1:t})                   (rolling std, W ∈ {3, 7, 14})
```

Rolling means smooth noise and reflect stable behavioral levels. Rolling standard deviations capture day-to-day variability (instability), which is clinically associated with stress.

### 1.3 Deltas

Captures behavioral change velocity:

```
f_d1 = s_t - s_{t-1}    (1-day delta)
f_d7 = s_t - s_{t-7}    (7-day delta / weekly change)
```

Rapid behavioral shifts — sudden drops in social activity, sharp reductions in physical movement — are important stress indicators.

---

## 2. Temporal Exposure Deviation (TED)

For each student and feature, TED computes how much today's behavior deviates from that student's own recent average:

```
baseline_t = mean(s_{t-14:t-1})    (14-day rolling personal mean, min 3 periods)
TED_t      = s_t - baseline_t      (signed deviation)
TED_abs_t  = |s_t - baseline_t|    (magnitude of deviation)
```

TED is the core individualization mechanism. Rather than comparing a student's behavior to population norms, TED compares it to that student's own recent self. This is critical for heterogeneous student populations where absolute behavioral levels vary widely.

*Mathematical intuition*: If a student normally makes 5 calls per day and today makes 0, TED = -5. If another student normally makes 0 calls and today makes 0, TED = 0. Raw call count alone cannot distinguish these, but TED can.

---

## 3. Social Withdrawal Index (SWI)

The Social Withdrawal Index aggregates social behavioral signals into a single biomarker:

```
SWI_t = -mean(call_count_t, sms_count_t, conversation_count_t, conversation_duration_mean_t)
SWI_7d_mean_t = mean(SWI_{t-6:t})
```

The negation makes SWI increase when social activity decreases (i.e., higher SWI = more withdrawn). Social isolation is a well-documented stress correlate in college populations (Wang et al., 2014; Harari et al., 2017).

---

## 4. Behavioral Stability Features

Coefficient-of-variation composites capture routine disruption:

```
CV_j,t     = rs7_j,t / (|rm7_j,t| + ε)          (per-feature CoV)
behavioral_consistency_t = 1 / (1 + mean_j(CV_j,t))
behavioral_instability_t = mean_j(CV_j,t)
behavioral_variability_t = std_j(CV_j,t)
```

Students with disrupted routines show high behavioral instability. These composites provide cross-feature summaries that complement the per-feature rolling statistics.

---

## 5. Cross-Modal Interaction Features

```
activity_x_audio  = activity_mean_t × audio_mean_t
unlock_x_conv     = unlock_count_t × conversation_count_t
```

These products capture joint behavioral patterns that single-modality features cannot. For example, a student who is both physically inactive and acoustically passive may be in a distinct state from one who is inactive but socially engaged.

---

## 6. Borda Feature Selection

After engineering, each LOSO fold operates on a high-dimensional feature space. To prevent overfitting and ensure generalization, BRF-TED applies Borda rank fusion per fold:

```
rank_MI[j]    = rank of feature j by mutual information (0 = most informative)
rank_RF[j]    = rank of feature j by RF permutation importance (0 = most important)
borda_score[j] = rank_MI[j] + rank_RF[j]
selected       = argsort(borda_score)[:100]
```

The Borda count is a rank-aggregation method that is robust to scale differences between MI (entropy-based) and RF importance (impurity-based).

*Key property*: MI is computed per-column and is independent of which other features are present, so its rankings can be cached across ablation configurations. RF importance genuinely depends on feature subsets and is recomputed per ablation.

---

## 7. Soft-Voting Ensemble

Four gradient-boosted tree classifiers are trained per fold:

- **XGBoost** (Extreme Gradient Boosting)
- **LightGBM** (Light Gradient Boosting Machine)
- **CatBoost** (Categorical Boosting)
- **Random Forest**

Each predicts a 3-class probability distribution P_k(c | x). The ensemble averages these:

```
P_ensemble(c | x) = (1/4) * Σ_k P_k(c | x)
ŷ = argmax_c P_ensemble(c | x)
```

All models use `compute_sample_weight('balanced', y)` to handle class imbalance.

*Why these four models?*
- XGBoost and LightGBM are state-of-the-art gradient boosting with different tree-growing strategies (level-wise vs leaf-wise), providing diverse decision boundaries.
- CatBoost uses symmetric trees and ordered boosting, offering robustness to overfitting.
- Random Forest provides diverse randomized base learners that complement boosting-based methods.

---

## 8. Leave-One-Subject-Out (LOSO) Evaluation

LOSO cross-validation provides the strictest generalization estimate for personalized sensing:

```
For each student s ∈ {1, …, 49}:
    Train on data from all other 48 students
    Test on data from student s
    Record per-fold metrics
Aggregate metrics across 49 folds (mean, std, 95% CI)
```

LOSO ensures zero leakage: no observation from the test student appears in training, and the model must generalize to an entirely unseen individual. This closely mirrors real-world deployment where the model serves new users with no prior data.

---

## 9. SHAP Explainability

SHAP (SHapley Additive exPlanations) values are computed using TreeExplainer on the XGBoost component per fold. SHAP quantifies how much each feature contributes to moving the prediction away from the expected model output:

```
f(x) = φ_0 + Σ_j φ_j(x_j)
```

where `φ_j` is the Shapley value of feature `j` for instance `x`. The beeswarm plot visualizes SHAP value distributions across all test instances, colored by feature value.
