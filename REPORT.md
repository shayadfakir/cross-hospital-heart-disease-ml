# Investigating Cross-Hospital Generalization, Calibration, and Explainability of Machine Learning Models for Heart Disease Prediction

**Subtitle:** *A multi-site, multi-dataset evaluation across seven cardiovascular cohorts (`N = 1,984`)*  
**Repository:** `cross-hospital-heart-disease-ml`

---

## 1. Abstract

Clinical machine learning models frequently exhibit optimistic performance under single-site internal cross-validation while degrading across external hospitals, eras, and healthcare populations. We constructed a reproducible, leakage-audited experimental framework spanning **four official cardiovascular datasets across seven cohorts (`N = 1,984` patients)** in North America, Europe, West Asia, South Asia, and Africa: UCI Heart Disease (`ID 45`, 4 historical hospitals, `N = 920`), UCI Z-Alizadeh Sani (`ID 412`, Tehran, 2013, `N = 303`), UCI Heart Failure Clinical Records (`ID 519`, Faisalabad, 2020, `N = 299`), and Stanford ESL South African Coronary Heart Disease (`SAHeart`, Western Cape, 1983, `N = 462`). We evaluated `LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`, and `XGBClassifier` across within-hospital 5×5 repeated stratified cross-validation, 4-site and 5-site Leave-One-Hospital-Out (LOHO) validation, 25-year cross-era transfer (`1988 US/EU ↔ 2013 Iran`), class-imbalance strategies (`none`, `class_weight`, `RandomOverSampler`, `SMOTENC`), probability calibration (`uncalibrated`, `sigmoid`, `isotonic`, plus Bayes prior-odds sensitivity), SHAP feature-ranking stability, follow-up `time` leakage ablation, and exploratory subgroup evaluation.

On UCI-45, within-hospital Cleveland CV ROC-AUC (`0.891–0.916`) dropped to `0.782–0.807` under 4-site LOHO, with Logistic Regression significantly outperforming XGBoost on pooled LOHO (`ΔROC-AUC = +0.0205, p = 0.012`; `ΔBrier = -0.0089, p = 0.020`). On a 6-feature harmonized CAD schema (`N = 1,223`), models trained on 1988 US/EU cohorts transferred to 2013 Tehran with `ROC-AUC = 0.764` (LR), whereas single-hospital reverse transfer (`Tehran → UCI-45`) generalized weaker (`0.591–0.725`). Extreme prevalence shifts (`36.05%` Hungarian to `93.50%` Switzerland) caused severe external miscalibration (`ECE = 0.321–0.363` on Tehran and `0.321–0.339` on Switzerland) that training-only Platt/isotonic calibration could not resolve, whereas Bayes prior-odds adjustment lowered Switzerland ECE to `0.013–0.028`. Finally, on UCI-519 Heart Failure, including follow-up `time` artificially inflated 5×5 CV ROC-AUC by `+0.12` to `+0.16` (`0.785 → 0.906` RF) relative to strict baseline predictors (`11` features without `time`). These results underscore the necessity of multi-site external validation, strict temporal leakage auditing, and target-site prevalence recalibration before clinical translation.

---

## 2. Introduction

Predictive models in biomedical informatics are routinely benchmarked using internal *k*-fold cross-validation within a single center. Internal validation implicitly assumes stationary covariates, missingness patterns, and outcome prevalence—assumptions consistently violated across real-world hospitals. We built an end-to-end research pipeline to systematically quantify how hospital boundaries, temporal/geographic domain shift, feature harmonization trade-offs, missingness mechanisms, and target leakage alter both discrimination and probability calibration.

---

## 3. Research Motivation

Benchmark studies on the UCI Heart Disease dataset frequently evaluate only the 303-patient Cleveland cohort or pool all 920 records before random splitting, masking site-level distribution shift. Conversely, studies using Heart Failure Clinical Records (`N = 299`) often retain the post-baseline follow-up `time` variable, producing artificially high mortality prediction accuracy. Combining four distinct public cardiovascular datasets across incompatible vs. harmonizable clinical endpoints allows us to rigorously study: (1) multi-site LOHO generalization, (2) 25-year cross-era harmonization (`UCI-45 ↔ UCI-412`), and (3) dataset-specific leakage hazards (`UCI-519`).

---

## 4. Research Questions

1. **RQ1 (Cross-Hospital & Cross-Era Generalization):** How well do models trained on three hospitals generalize to an unseen fourth hospital (`UCI-45`), and how well do 1988 US/European cohorts generalize to a 2013 Iranian cohort (`UCI-412`) under a 6-feature harmonized schema (`N = 1,223`)?
2. **RQ2 (Calibration & Prevalence Shift):** Do predicted probabilities remain calibrated across hospitals and eras, and how much external miscalibration is explained by prevalence shift versus concept shift?
3. **RQ3 (Class Imbalance):** How do `class_weight`, `RandomOverSampler`, and `SMOTENC` affect discrimination and F1 across both `UCI-45` and external datasets (`UCI-412`, `UCI-519`, `SAHeart`)?
4. **RQ4 (Explainability & Feature Stability):** Are SHAP feature importance rankings consistent across LOHO splits (`Spearman ρ`) and aligned with clinical expectations across datasets?
5. **RQ5 (Subgroups & Leakage Audits):** How does performance vary by age and sex, and how severely does follow-up `time` leakage distort prognostic Heart Failure models?

---

## 5. Multi-Dataset Description (`N = 1,984`)

All raw archives were downloaded from official repositories with SHA-256 checksums recorded in `data/raw/dataset_metadata.json`:

| Dataset | Cohort | Era & Region | Endpoint | Features | N | Positives | Prevalence (%) |
|---|---|---|---|---:|---:|---:|---:|
| UCI-45 Heart Disease | Cleveland | 1988 (USA) | Angiographic CAD (`num>0`) | 13 | 303 | 139 | 45.87% |
| UCI-45 Heart Disease | Hungarian | 1988 (Hungary) | Angiographic CAD (`num>0`) | 13 | 294 | 106 | 36.05% |
| UCI-45 Heart Disease | Switzerland | 1988 (Switzerland) | Angiographic CAD (`num>0`) | 13 | 123 | 115 | 93.50% |
| UCI-45 Heart Disease | VA Long Beach | 1988 (USA VA) | Angiographic CAD (`num>0`) | 13 | 200 | 149 | 74.50% |
| UCI-412 Z-Alizadeh Sani | Tehran (`tehran_2013`) | 2013 (Iran) | Angiographic CAD (`Cath=Cad`) | 55 | 303 | 216 | 71.29% |
| UCI-519 Heart Failure | Faisalabad (`faisalabad_2020`) | 2020 (Pakistan) | Mortality (`DEATH_EVENT`) | 11 | 299 | 96 | 32.11% |
| Stanford ESL SAHeart | Western Cape (`western_cape_sa`) | 1983 (South Africa) | CHD (`chd`) | 9 | 462 | 160 | 34.63% |

In UCI-45, duplicate auditing confirmed `0` cross-hospital feature duplicates (`4` within-hospital duplicates: `2` Hungarian, `2` VA). Missingness (`?`) was strongly site-dependent: `ca` was missing in `1.32%` of Cleveland vs. `98.98%` (Hungarian), `95.93%` (Switzerland), and `99.00%` (VA); `thal` was missing in `0.66%` of Cleveland vs. `90.48%` (Hungarian), `42.28%` (Switzerland), and `83.00%` (VA). By contrast, `UCI-412`, `UCI-519`, and `SAHeart` had `0` missing values.

---

## 6. Data Preprocessing & Cross-Dataset Harmonization

- **UCI-45 (`13` features):** Split into `5` continuous (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`) and `8` categorical (`sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`, `thal`) features. Physiologically impossible zeros (`chol == 0`: `100%` Switzerland, `24.5%` VA; `trestbps == 0`: `0.5%` VA) were converted to `NaN` inside `ZeroToNanTransformer`, preserving valid zeros (`oldpeak`, `fbs`, `exang`, `ca`). Continuous features used median imputation (plus `StandardScaler` for LR); categorical features used most-frequent imputation and `OneHotEncoder(handle_unknown="ignore")`.
- **UCI-45 ↔ UCI-412 Harmonization (`6` shared features, `N = 1,223`):** Normalized `Sex` (`'Fmale'`→`Female`), mapped `FBS > 120` to `fbs`, mapped mutually exclusive chest pain flags (`Typical Chest Pain`, `Atypical`, `Nonanginal`) to UCI `cp ∈ {1,2,3,4}`, and mapped `LVH` / `St Elevation` / `St Depression` / `Tinversion` to UCI `restecg ∈ {0,1,2}`.
- **UCI-519 Heart Failure:** Strictly excluded `time` (follow-up days) from the `11`-feature baseline model, reserving `time` solely for the explicit leakage ablation.

---

## 7. Experimental Methodology & Validation Strategy

All experiments used seed `42` and centralized settings in `config.yaml`:
- **Exp A (Within-Hospital UCI-45):** 5×5 repeated stratified CV on Cleveland (`25` outer folds, inner 3-fold `GridSearchCV`).
- **Exp B (LOHO UCI-45):** 4-site LOHO with inner `LeaveOneGroupOut` hyperparameter tuning and `1,000`-bootstrap 95% CIs.
- **Exp C (Imbalance):** `none`, `class_weight`, `RandomOverSampler`, and `SMOTENC` (applied on imputed mixed features prior to one-hot encoding).
- **Exp D (Calibration):** `uncalibrated`, `sigmoid`, and `isotonic` fitted on training splits only, plus Bayes prior-odds sensitivity analysis.
- **Exp E (SHAP & Subgroups):** Training-only SHAP backgrounds, aggregated original-feature rankings, Spearman correlations, and exploratory age/sex analyses.
- **Exp F1–F2 (Cross-Era & Tehran):** 5-site harmonized LOHO (`N = 1,223`), 1988→2013 & 2013→1988 transfer, and 55-feature Tehran native 5×5 CV (`N = 303`).
- **Exp G–H (Heart Failure & SAHeart):** 5×5 CV benchmarks (`N = 299` with/without `time`; `N = 462` SAHeart) and minimal 2-feature (`age`, `SBP`) sensitivity (`N = 1,685`).

---

## 8. Data Leakage Audit

Automated tests (`tests/test_leakage.py`, `tests/test_multi_dataset.py`, 20/20 passing) enforce: rejection of `num`, `target`, `hospital`, `time`, and `row.names` from baseline features; train-only scaler/imputer fitting; integer-only categories under `SMOTENC`; and exact UCI-45 harmonization codings.

---

## 9. Models & Evaluation Metrics

Evaluated `LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`, and `XGBClassifier` across Accuracy, Precision, Recall, Specificity, F1, Balanced Accuracy, ROC-AUC, PR-AUC, Brier Score, ECE (10 uniform bins), calibration intercept/slope, and paired bootstrap difference tests (`1,000` resamples).

---

## 10. Results

### 10.1 UCI-45 Within-Hospital (Cleveland 5×5 CV) vs. 4-Site LOHO (13 Features)

| Model | Within-Site ROC-AUC | LOHO Macro ROC-AUC | Cleveland LOHO | Hungarian LOHO | Switzerland LOHO | VA LOHO | LOHO Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | **0.916 ± 0.033** | **0.807 ± 0.075** | 0.846 | **0.892** | 0.754 | **0.734** | **0.178** |
| **Random Forest** | 0.915 ± 0.037 | 0.803 ± 0.077 | 0.846 | 0.886 | **0.764** | 0.717 | 0.182 |
| **HistGradientBoosting** | 0.897 ± 0.037 | 0.794 ± 0.079 | **0.850** | 0.867 | 0.757 | 0.701 | 0.180 |
| **XGBoost** | 0.891 ± 0.041 | 0.782 ± 0.088 | 0.837 | 0.866 | 0.755 | 0.670 | 0.188 |

Paired bootstrap tests on pooled LOHO (`N = 920`) confirmed Logistic Regression significantly outperformed XGBoost on ROC-AUC (`Δ = +0.0205`, 95% CI `[0.0041, 0.0355]`, `p = 0.012`), PR-AUC (`Δ = +0.0393, p < 0.001`), and Brier (`Δ = -0.0089, p = 0.020`), and outperformed Random Forest on PR-AUC (`p = 0.016`) and Brier (`p = 0.028`).

### 10.2 Calibration & Prevalence-Shift Sensitivity (UCI-45)

Training-only Platt (`sigmoid`) and `isotonic` calibration slightly improved Random Forest (`Brier: 0.1821 → 0.1761`, `ECE: 0.2030 → 0.1847`) but left Switzerland severely miscalibrated (`ECE = 0.280–0.339`, intercept `+2.54` to `+2.69`). Applying Bayes prior-odds adjustment (oracle sensitivity bound) reduced macro-average ECE from `0.172–0.203` to `0.055–0.073`, and dropped Switzerland Logistic Regression ECE from `0.3211` to `0.0282` (`Brier: 0.1965 → 0.0522`), demonstrating that prevalence shift accounted for most external miscalibration.

### 10.3 Cross-Era & Cross-Country Transfer (1988 UCI-45 ↔ 2013 Tehran, `N = 1,223`, 6 Harmonized Features)

- **5-Site Harmonized LOHO (LR):** Cleveland `0.783` (vs. `0.846` with 13 features), Hungarian `0.835` (vs. `0.892`), Switzerland `0.779` (vs. `0.754`), VA `0.673` (vs. `0.734`), and **2013 Tehran `0.764` (95% CI `0.695–0.831`, PR-AUC `0.837`)**.
- **Tehran External Calibration:** Uncalibrated 1988→2013 Tehran LR had `ECE = 0.3414` (`Brier = 0.2851`); sigmoid calibration lowered ECE to `0.3205` (`Brier = 0.2679`), isotonic RF achieved `ROC-AUC = 0.7675` (`Brier = 0.2260, ECE = 0.2599`), and Bayes prior-odds adjustment lowered LR ECE to `0.2197` (`Brier = 0.2073`).
- **Reverse Transfer (`2013 Tehran → 1988 UCI-45`):** Achieved lower ROC-AUC (`0.725` Cleveland, `0.695` Hungarian, `0.602` VA, `0.591` Switzerland for LR; `0.739` Cleveland for XGBoost), showing multi-site training yields better cross-era robustness than single-site training.
- **Minimal 2-Feature Sensitivity (`age + SBP`, `N = 1,685`):** Dropping symptoms/ECG reduced LOHO ROC-AUC to `0.564–0.733` (LR) and `0.458–0.655` (RF).

### 10.4 Multi-Dataset Native Benchmarks & Follow-Up Time Leakage Ablation (5×5 CV)

| Cohort | Best Model | ROC-AUC (Mean ± SD) | PR-AUC | F1 | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|
| **UCI-412 Tehran (`55` feat, `n=303`)** | Random Forest / LR | **0.920 ± 0.039** / 0.918 | 0.961 / 0.966 | 0.913 | 0.106 | 0.129 |
| **UCI-519 Heart Failure (No `time`, `11` feat)** | Random Forest / XGB | **0.785 ± 0.064** / 0.781 | 0.643 / 0.660 | 0.520 / 0.567 | 0.172 | 0.116 |
| **UCI-519 Heart Failure (With `time` LEAK)** | Random Forest | *0.906 ± 0.033* | *0.824* | — | *0.118* | *0.105* |
| **ESL SAHeart (`9` feat, `n=462`)** | Logistic Regression | **0.776 ± 0.042** | 0.657 | 0.558 | 0.180 | 0.093 |

Including follow-up `time` in UCI-519 Heart Failure artificially inflated 5×5 CV ROC-AUC by `+0.122` (RF), `+0.123` (XGB), `+0.109` (LR), and `+0.164` (HGB). Across imbalance strategies (`none`, `class_weight`, `random_oversampling`, `smotenc`), ROC-AUC remained largely stable while `class_weight` and `random_oversampling` modestly improved F1 and balanced accuracy on imbalanced cohorts (`UCI-519`, `SAHeart`).

---

## 11. Explainability & Subgroup Findings

- **UCI-45 SHAP Stability:** Top LOHO predictors (LR) were `cp` (`0.618`), `oldpeak` (`0.401`), `exang` (`0.366`), `thalach` (`0.317`), and `sex` (`0.314`). LOHO rankings correlated consistently across sites (`Spearman ρ = 0.654–0.885`), whereas within-hospital Cleveland diverged from `LOHO_cleveland` (`ρ = 0.176, p = 0.566`) due to `83%–99%` missingness of `ca` and `thal` outside Cleveland.
- **External Cohort SHAP (LR):** Top features were `Typical Chest Pain`, `Age`, `DM`, `Tinversion`, `TG` on **Tehran CAD**; `ejection_fraction`, `age`, `serum_creatinine`, `anaemia`, `serum_sodium` on **Heart Failure**; and `age`, `famhist`, `typea`, `ldl`, `tobacco` on **SAHeart**.
- **Exploratory Subgroups (`UCI-45` Pooled LOHO LR):** Age `<50` (`n=292`, AUC `0.829`), `50–59` (`n=375`, AUC `0.801`), `>=60` (`n=253`, AUC `0.742`); Male (`n=726`, AUC `0.795`, F1 `0.810`) vs. Female (`n=194`, AUC `0.786`, F1 `0.595`). Site-stratified cells with `n < 20` or `< 5` events are flagged as statistically unstable.

---

## 12. Discussion, Limitations & Conclusion

Three overarching conclusions emerge across `1,984` patients and `7` cohorts:
1. **Internal CV substantially overestimates external generalization**—across hospitals (`0.916 → 0.807` UCI-45), across eras/countries (`0.920` native Tehran vs. `0.764` harmonized 1988→2013 transfer), and especially when temporal leakage (`time` in Heart Failure, `+0.12–0.16` AUC) is present.
2. **Simpler regularized linear models (`LogisticRegression`) compete with or outperform tree ensembles** under small-sample domain shift (`UCI-45` LOHO and `SAHeart`).
3. **External probability calibration fails under prevalence shift** unless target-site base rates are accounted for.

See [LIMITATIONS.md](LIMITATIONS.md) for detailed clinical and methodological constraints.

---

## 13. References

1. Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). *Heart Disease*. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
2. Alizadeh Sani, Z., et al. (2013). *Z-Alizadeh Sani Dataset*. UCI Machine Learning Repository. https://doi.org/10.24432/C5Q31T
3. Chicco, D., & Jurman, G. (2020). Machine learning can predict survival of patients with heart failure from serum creatinine and ejection fraction alone. *BMC Medical Informatics and Decision Making*, 20, 16.
4. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (SAHeart dataset; Rossouw et al., 1983, *S Afr Med J*).
5. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
6. Van Calster, B., et al. (2019). Calibration: the Achilles heel of predictive analytics. *BMC Medicine*, 17, 230.
7. Chawla, N. V., et al. (2002). SMOTE: Synthetic Minority Over-sampling Technique. *JAIR*, 16, 321–357.
