# Investigating Cross-Hospital Generalization, Calibration, and Explainability of Machine Learning Models for Heart Disease Prediction

**Subtitle:** *A multi-site evaluation using the UCI Heart Disease dataset*  
**Repository:** `cross-hospital-heart-disease-ml`

---

## 1. Abstract

Clinical machine learning models frequently exhibit optimistic performance under internal cross-validation while degrading when deployed to external hospitals. Using the official UCI Heart Disease dataset (`N = 920` records across four historical hospital cohorts: Cleveland, Hungarian, Switzerland, and VA Long Beach), we systematically evaluated cross-hospital generalization, probability calibration, class-imbalance handling, SHAP feature-ranking stability, and exploratory subgroup behavior across four model families (`LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`, and `XGBClassifier`). All preprocessing, hyperparameter selection, resampling, and calibration steps were strictly isolated within training splits and verified by automated leakage tests. Under within-hospital 5×5 repeated stratified cross-validation on Cleveland, models achieved ROC-AUC between `0.891` (`XGBoost`) and `0.916` (`Logistic Regression`). Under Leave-One-Hospital-Out (LOHO) external validation, macro-average ROC-AUC dropped to `0.782–0.807`, with pronounced site-level heterogeneity (`0.892` on Hungarian vs. `0.734` on VA Long Beach for Logistic Regression). Furthermore, extreme cross-site prevalence shifts (`36.05%` in Hungarian to `93.50%` in Switzerland) caused substantial probability miscalibration (`ECE = 0.280–0.339` on Switzerland) that training-only Platt scaling or isotonic calibration could not correct. SHAP analysis showed that chest pain type (`cp`), ST depression (`oldpeak`), exercise-induced angina (`exang`), and maximum heart rate (`thalach`) remained consistent across LOHO settings (`Spearman ρ = 0.654–0.885` for Logistic Regression), whereas within-hospital Cleveland rankings diverged (`ρ = 0.176` vs. `LOHO_cleveland`) due to `83%–99%` missingness of `ca` and `thal` in external cohorts. These findings underscore the necessity of multi-site validation, local recalibration, and missingness-aware auditing before any clinical deployment.

---

## 2. Introduction

Predictive models in biomedical informatics are commonly benchmarked using random train-test splits or *k*-fold cross-validation within a single institution. Such internal validation assumes that training and deployment populations are drawn from the same distribution—an assumption routinely violated across hospitals due to differences in referral patterns, disease prevalence, diagnostic equipment, and missingness mechanisms. This study constructs a transparent, reproducible experimental framework to quantify how cross-hospital domain shift affects discrimination, probability calibration, resampling efficacy, and post-hoc feature explanations.

---

## 3. Research Motivation

The UCI Heart Disease dataset is widely used in introductory machine learning benchmarks, often using only the 303-patient Cleveland subset or pooled random splits that ignore hospital boundaries. Treating multi-site data as a single homogeneous cohort masks site-specific missingness, prevalence shift, and covariate shift. Evaluating all four hospital cohorts under strict Leave-One-Hospital-Out (LOHO) validation provides a rigorous, reproducible testbed for studying external validity in tabular clinical ML.

---

## 4. Research Questions

1. **RQ1 (Cross-Hospital Generalization):** How well do models trained on three hospitals generalize to an unseen fourth hospital under LOHO validation compared with within-hospital 5×5 CV?
2. **RQ2 (Calibration):** Do predicted probabilities remain calibrated across hospitals, and do training-only `sigmoid` (Platt) or `isotonic` calibration improve external reliability?
3. **RQ3 (Class Imbalance):** How do `class_weight`, `RandomOverSampler`, and `SMOTENC` affect within-hospital and cross-hospital performance when applied strictly inside training folds?
4. **RQ4 (Explainability & Feature Stability):** Are SHAP feature importance rankings consistent across LOHO experiments and between within-hospital and cross-hospital settings?
5. **RQ5 (Exploratory Subgroup Analysis):** How does LOHO performance vary across age groups (`<50`, `50–59`, `>=60`), sex, and hospital sites?

---

## 5. Dataset Description

Data were downloaded directly from the official UCI Machine Learning Repository (`https://archive.ics.uci.edu/dataset/45/heart+disease`, Dataset ID 45) with SHA-256 checksums recorded in `data/raw/dataset_metadata.json`. The four processed-format hospital files yielded **920** total observations (`509` positive, `411` negative; `55.33%` overall prevalence):

| Hospital | Observations | Positive (`num > 0`) | Negative (`num = 0`) | Prevalence (%) |
|---|---:|---:|---:|---:|
| Cleveland | 303 | 139 | 164 | 45.87% |
| Hungarian | 294 | 106 | 188 | 36.05% |
| Switzerland | 123 | 115 | 8 | 93.50% |
| VA Long Beach | 200 | 149 | 51 | 74.50% |
| **ALL** | **920** | **509** | **411** | **55.33%** |

The original multi-class `num` column (`0–4`) was binarized to `target = 1` (`num > 0`) vs. `0` (`num == 0`), while preserving `num` and `hospital` for traceability and strictly excluding both from model features. Duplicate auditing confirmed **0** identical feature vectors shared across hospitals (and 4 within-hospital duplicate rows: 2 in Hungarian, 2 in VA).

Missingness (`?`) varied dramatically by site: `ca` was missing in `1.32%` of Cleveland vs. `98.98%` (Hungarian), `95.93%` (Switzerland), and `99.00%` (VA); `thal` was missing in `0.66%` of Cleveland vs. `90.48%` (Hungarian), `42.28%` (Switzerland), and `83.00%` (VA); `slope` was missing in `0.00%` of Cleveland vs. `64.63%` (Hungarian) and `51.00%` (VA).

---

## 6. Data Preprocessing

Thirteen clinical predictors were separated into **5 continuous** (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`) and **8 coded categorical** (`sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`, `thal`) features.

Zero-value auditing revealed that `chol == 0` occurred in `100.00%` (`123/123`) of Switzerland and `24.50%` (`49/200`) of VA records, and `trestbps == 0` occurred in `0.50%` (`1/200`) of VA records. Because zero serum cholesterol and zero resting blood pressure are physiologically impossible, a custom `ZeroToNanTransformer` converted zeros in `chol` and `trestbps` to `NaN` inside the pipeline while preserving legitimate zeros (`oldpeak`: `40.22%`, `fbs`: `75.22%`, `exang`: `57.39%`, `ca`: `19.67%`). Continuous features were median-imputed (and standardized via `StandardScaler` for Logistic Regression); categorical features were most-frequent imputed and one-hot encoded with `handle_unknown="ignore"`.

---

## 7. Experimental Methodology

All experiments used fixed random seed `42` and centralized settings in `config.yaml`:
- **Experiment A (Within-Hospital):** 5-fold, 5-repeat stratified CV (25 folds) on Cleveland with inner 3-fold `GridSearchCV` (`roc_auc` scoring).
- **Experiment B (LOHO):** Four experiments holding out each hospital in turn, tuning hyperparameters on the 3 training hospitals via group-aware `LeaveOneGroupOut` inner CV, and evaluating once on the held-out hospital with 1,000-iteration percentile bootstrap 95% confidence intervals.
- **Experiment C (Class Imbalance):** Compared `none`, `class_weight="balanced"` (or `scale_pos_weight` for XGBoost), `RandomOverSampler`, and `SMOTENC` (applied on imputed mixed features *prior* to one-hot encoding so no fractional categories are generated).
- **Experiment D (Calibration):** Compared `uncalibrated`, `sigmoid` (Platt scaling), and `isotonic` calibration (5-fold CV on training hospitals only; `n_train >= 200` satisfied for all 4 LOHO splits).
- **Experiment E (Explainability & Subgroups):** Computed SHAP values on held-out observations using training-only backgrounds, aggregated one-hot attributions back to the 13 clinical features, and evaluated Spearman rank correlations and exploratory subgroup metrics.

---

## 8. Validation Strategy & Data Leakage Audit

An automated leakage audit (`tests/test_leakage.py`) verified that: (1) `num`, `target`, `hospital`, and `record_id` are rejected if passed as features; (2) `StandardScaler` and `SimpleImputer` statistics match training data only even under extreme test-set shifts; (3) `SMOTENC` produces strictly integer-valued discrete categories; and (4) zero cross-hospital duplicate records exist.

---

## 9. Models

Four classifiers were evaluated: `LogisticRegression` (interpretable linear baseline with L2 regularization `C ∈ {0.1, 1.0, 10.0}`), `RandomForestClassifier` (`n_estimators=100`, `max_depth ∈ {4, 8, None}`, `min_samples_leaf ∈ {1, 3}`), `HistGradientBoostingClassifier` (`max_iter=100`, `max_depth ∈ {3, 5}`, `learning_rate ∈ {0.05, 0.1}`), and `XGBClassifier` (`n_estimators=100`, `max_depth ∈ {3, 5}`, `learning_rate ∈ {0.05, 0.1}`).

---

## 10. Evaluation Metrics

Models were evaluated using Accuracy, Precision, Recall/Sensitivity, Specificity, F1-score, Balanced Accuracy, ROC-AUC, PR-AUC, Brier Score, Expected Calibration Error (ECE, 10 uniform bins), and logistic calibration intercept and slope at default threshold `0.5`.

---

## 11. Results

### 11.1 Within-Hospital Benchmark (Cleveland, 5×5 CV)

| Model | ROC-AUC | PR-AUC | Accuracy | Balanced Acc | F1 | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | **0.916 ± 0.033** | **0.915 ± 0.033** | **0.854 ± 0.048** | **0.850 ± 0.049** | **0.834 ± 0.057** | **0.116 ± 0.024** | 0.118 ± 0.025 |
| **Random Forest** | 0.915 ± 0.037 | 0.912 ± 0.040 | 0.834 ± 0.045 | 0.830 ± 0.045 | 0.812 ± 0.053 | 0.123 ± 0.019 | 0.125 ± 0.027 |
| **HistGradientBoosting** | 0.897 ± 0.037 | 0.894 ± 0.038 | 0.825 ± 0.045 | 0.822 ± 0.046 | 0.803 ± 0.052 | 0.130 ± 0.027 | **0.114 ± 0.030** |
| **XGBoost** | 0.891 ± 0.041 | 0.891 ± 0.040 | 0.822 ± 0.048 | 0.818 ± 0.050 | 0.797 ± 0.062 | 0.137 ± 0.031 | 0.116 ± 0.029 |

### 11.2 Cross-Hospital Generalization (LOHO)

| Held-Out Hospital | Logistic Regression AUC (95% CI) | Random Forest AUC (95% CI) | HistGradientBoosting AUC (95% CI) | XGBoost AUC (95% CI) |
|---|---|---|---|---|
| **Cleveland** (`n=303`) | 0.846 (0.802–0.890) | 0.846 (0.802–0.890) | **0.850** (0.806–0.893) | 0.837 (0.791–0.882) |
| **Hungarian** (`n=294`) | **0.892** (0.850–0.931) | 0.886 (0.841–0.925) | 0.867 (0.822–0.909) | 0.866 (0.822–0.907) |
| **Switzerland** (`n=123`) | 0.754 (0.552–0.949) | **0.764** (0.550–0.963) | 0.757 (0.541–0.958) | 0.755 (0.539–0.958) |
| **VA Long Beach** (`n=200`) | **0.734** (0.643–0.810) | 0.717 (0.624–0.798) | 0.701 (0.615–0.783) | 0.670 (0.580–0.759) |
| **Macro-Average** | **0.807 ± 0.075** | 0.803 ± 0.077 | 0.794 ± 0.079 | 0.782 ± 0.088 |

### 11.3 Calibration Across Hospitals (LOHO Macro-Average)

| Model | Method | Brier Score | ECE | Cal Slope | Cal Intercept |
|---|---|---:|---:|---:|---:|
| **Logistic Regression** | Uncalibrated | **0.1777** | **0.1850** | 1.0013 | 0.3038 |
| Logistic Regression | Sigmoid | 0.1806 | 0.1928 | 0.9903 | 0.1053 |
| Logistic Regression | Isotonic | 0.1828 | 0.1922 | 0.7442 | 0.2114 |
| **Random Forest** | Uncalibrated | 0.1821 | 0.2030 | 1.3496 | 0.2715 |
| Random Forest | Sigmoid | **0.1761** | **0.1847** | 1.0318 | 0.1678 |
| Random Forest | Isotonic | 0.1770 | 0.1848 | 0.8440 | 0.2437 |
| **HistGradientBoosting** | Uncalibrated | **0.1799** | **0.1724** | 0.8914 | 0.5106 |
| **XGBoost** | Sigmoid | **0.1861** | 0.1959 | 1.0274 | 0.2839 |

On Switzerland (`93.50%` positive), calibration intercepts reached `+2.54` to `+2.69` and ECE reached `0.280–0.339` across all models and calibration methods, demonstrating that training-only recalibration cannot correct external target-site prevalence shift.

### 11.4 Class Imbalance Strategies (LOHO Macro-Average)

For Logistic Regression, LOHO ROC-AUC was `0.7971` (`none`), `0.7988` (`class_weight`), `0.8023` (`random_oversampling`), and `0.7855` (`smotenc`); `class_weight` and `random_oversampling` slightly raised balanced accuracy (`0.7298 → 0.7435` and `0.7409`) and F1 (`0.7855 → 0.7962` and `0.7951`). Across tree models, differences across all four strategies were small (`≤ 0.01` ROC-AUC), and `SMOTENC` offered no consistent external generalization benefit.

### 11.5 Prevalence-Shift Calibration Sensitivity & Paired Statistical Tests

To decompose external miscalibration into prevalence shift versus concept shift, we performed an oracle sensitivity analysis applying Bayes prior-odds adjustment (`logit(p_adj) = logit(p) + logit(π_target) - logit(π_train)`). Across all four LOHO hospitals, macro-average ECE dropped from `0.172–0.203` to `0.055–0.073`. On Switzerland (`π_target = 0.935`), Logistic Regression Brier Score dropped from `0.1965` to `0.0522` and ECE dropped from `0.3211` to `0.0282` (`cal_intercept: +2.691 → +0.493`), confirming that external miscalibration was predominantly driven by prevalence shift.

Paired bootstrap comparisons (`1,000` resamples on pooled LOHO predictions, `N = 920`) showed that `LogisticRegression` significantly outperformed `XGBoost` on ROC-AUC (`Δ = +0.0205`, 95% CI `[0.0041, 0.0355]`, `p = 0.012`), PR-AUC (`Δ = +0.0393`, `p < 0.001`), and Brier Score (`Δ = -0.0089`, `p = 0.020`), and outperformed `RandomForest` on PR-AUC (`Δ = +0.0238`, `p = 0.016`) and Brier Score (`Δ = -0.0061`, `p = 0.028`).

---

## 12. Explainability Findings

For Logistic Regression (`LinearExplainer`) across LOHO experiments, the highest-ranked clinical features by mean `|SHAP|` were `cp` (`0.618`, mean rank `1.00`), `oldpeak` (`0.401`, rank `2.50`), `exang` (`0.366`, rank `3.50`), `thalach` (`0.317`, rank `4.75`), `sex` (`0.314`, rank `4.25`), and `thal` (`0.255`, rank `5.50`). Pairwise Spearman rank correlations across the four LOHO experiments were `ρ = 0.654–0.885` (`p ≤ 0.015`) for Logistic Regression and `ρ = 0.654–0.863` (`p ≤ 0.015`) for Random Forest. However, within-hospital Cleveland rankings correlated poorly with `LOHO_cleveland` (`ρ = 0.176, p = 0.566` for LR; `ρ = 0.297, p = 0.325` for RF) because `ca` and `thal` are nearly complete in Cleveland (`>98.6%`) but missing in `83%–99%` of Hungarian and VA records. These attributions reflect predictive associations under imputation, not causal effects.

---

## 13. Subgroup Analysis

Exploratory evaluation of pooled LOHO Logistic Regression predictions (`N = 920`) showed:
- **Age `<50`** (`n=292`, 111 pos): ROC-AUC `0.829`, F1 `0.706`, Brier `0.164`
- **Age `50–59`** (`n=375`, 213 pos): ROC-AUC `0.801`, F1 `0.775`, Brier `0.183`
- **Age `>=60`** (`n=253`, 185 pos): ROC-AUC `0.742`, F1 `0.848`, Brier `0.173`
- **Male (`sex=1`)** (`n=726`, 459 pos): ROC-AUC `0.795`, F1 `0.810`, Brier `0.175`
- **Female (`sex=0`)** (`n=194`, 50 pos): ROC-AUC `0.786`, F1 `0.595`, Brier `0.171`

Site-stratified subgroups (e.g., VA females `n = 6`, Switzerland negatives `n = 8`) are too small for reliable inference and are flagged as statistically unstable in `results/tables/subgroup_results.csv`.

---

## 14. Discussion

Three central lessons emerge: (1) **Single-site CV overestimates external performance** by ~10–11 ROC-AUC points on average and up to ~18 points on sites with severe missingness and prevalence shift (VA Long Beach); (2) **Model simplicity helps under small-sample domain shift**—regularized Logistic Regression matched or outperformed all tree/boosting ensembles; and (3) **Probability calibration is site-dependent**—without target-site prevalence information or local recalibration, predicted risk probabilities cannot be assumed reliable across hospitals.

---

## 15. Limitations

See [LIMITATIONS.md](LIMITATIONS.md) for a full discussion of historical data bias, small sample sizes, extreme cross-site missingness (`ca`, `thal`), referral bias, and why this study does not establish clinical validity.

---

## 16. Conclusion

Cross-hospital validation on the UCI Heart Disease dataset demonstrates substantial drops in discrimination, severe calibration drift under prevalence shift, and missingness-driven divergence in feature importance rankings compared with within-hospital validation. Rigorous external multi-site evaluation and calibration auditing are essential prerequisites for trustworthy clinical ML.

---

## 17. References

1. Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). *Heart Disease*. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
2. Detrano, R., et al. (1989). International application of a new probability algorithm for the diagnosis of coronary artery disease. *Am J Cardiol*, 64(5), 304–310.
3. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
4. Van Calster, B., et al. (2019). Calibration: the Achilles heel of predictive analytics. *BMC Medicine*, 17, 230.
5. Chawla, N. V., et al. (2002). SMOTE: Synthetic Minority Over-sampling Technique. *JAIR*, 16, 321–357.
