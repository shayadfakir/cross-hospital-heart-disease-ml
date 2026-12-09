# Investigating Cross-Hospital Generalization, Calibration, and Explainability of Machine Learning Models for Heart Disease Prediction

**Subtitle:** *A multi-site, multi-dataset evaluation across seven cardiovascular cohorts (`N = 1,984`)*  
**Repository:** `cross-hospital-heart-disease-ml`

---

## 1. Abstract

Clinical machine learning models frequently exhibit optimistic performance under single-site internal cross-validation while degrading across external hospitals, eras, and healthcare populations. We constructed a reproducible, leakage-audited experimental framework spanning **four public cardiovascular datasets across seven cohorts (`N = 1,984` records)** in North America, Europe, West Asia, South Asia, and Africa, organized into three analytical tiers:
- **Primary Study (Cross-Hospital Generalization):** UCI Heart Disease (`ID 45`, 4 historical hospitals, `N = 920`, angiographic coronary artery disease [CAD]).
- **Secondary Study (Cross-Era & Cross-Country Transfer):** Harmonized transfer between 1988 US/European cohorts (`UCI-45`) and a 2013 Iranian cohort (`UCI-412` Z-Alizadeh Sani, Tehran, `N = 303`; 5-site harmonized `N = 1,223`), including an explicit clinical harmonization audit and `restecg` ablation.
- **Exploratory Investigations:** All-cause mortality prediction (`DEATH_EVENT`) on UCI Heart Failure Clinical Records (`ID 519`, Faisalabad, 2020, `N = 299`) with follow-up `time` leakage ablation, epidemiological CHD on Stanford ESL `SAHeart` (Western Cape, 1983, `N = 462`), SHAP ranking stability, and age/sex subgroup analyses.

In the **Primary Study**, within-hospital Cleveland 5×5 CV ROC-AUC (`0.891–0.916`) dropped to `0.782–0.807` macro-average under 4-site Leave-One-Hospital-Out (LOHO) validation (vs. `0.500` for trivial `DummyClassifier` baselines). In exploratory patient-level paired bootstrap comparisons (`N = 920` across `K = 4` hospitals, unclustered and unadjusted for multiplicity), `LogisticRegression` achieved higher ROC-AUC than `XGBoost` (`Δ = +0.0205`, 95% CI `[0.0041, 0.0355]`), though `K = 4` hospital clusters are insufficient to claim universal algorithmic superiority. Extreme cross-site prevalence shifts (`36.05%` Hungarian to `93.50%` Switzerland) caused substantial miscalibration (`ECE = 0.321 [0.271–0.373]` on Switzerland for LR, though Switzerland estimates are unstable with only `n_neg = 8`) that training-only Platt/isotonic calibration could not resolve; an analytical **oracle** prior-odds sensitivity bound (requiring known target prevalence unavailable prior to deployment) reduced Switzerland LR ECE to `0.0282`. In the **Secondary Study**, 1988 US/EU models transferred to 2013 Tehran with `ROC-AUC = 0.764` (6 features), while removing potentially non-equivalent `restecg` *improved* 5-site LOHO macro ROC-AUC across all four ML models (`0.767 → 0.769` LR; `0.717 → 0.732` RF). Finally, in the **Exploratory Study**, including follow-up `time` in `UCI-519` Heart Failure artificially inflated 5×5 CV ROC-AUC by `+0.11 to +0.16` (`0.785 → 0.906` RF).

---

## 2. Introduction & Research Motivation

Predictive models in biomedical informatics are routinely evaluated using internal *k*-fold cross-validation within a single medical center, implicitly assuming stationary patient mix, measurement protocols, missingness patterns, and disease prevalence. Benchmark studies on the UCI Heart Disease dataset frequently evaluate only the 303-patient Cleveland cohort or pool all 920 records before random splitting, while Heart Failure benchmark studies often retain the post-baseline follow-up `time` variable. Combining four distinct public datasets across compatible diagnostic CAD cohorts and incompatible prognostic/epidemiological endpoints—without ever pooling incompatible targets—allows us to separate true cross-hospital transfer from endpoint shift, harmonization loss, calibration drift, and temporal leakage.

---

## 3. Research Questions

1. **RQ1 (Primary — Cross-Hospital Generalization):** How well do models trained on three hospitals generalize to an unseen fourth hospital (`UCI-45`, 4-site LOHO) compared with within-hospital CV and trivial `DummyClassifier` baselines, and how do classification metrics shift across decision thresholds (`0.30–0.70` and training-only thresholds)?
2. **RQ2 (Primary — Calibration & Prevalence Shift):** Do predicted probabilities remain calibrated across hospitals under training-only `sigmoid` and `isotonic` calibration, and what fraction of external calibration error is explained by target-site prevalence shift (via an oracle prior-odds sensitivity analysis)?
3. **RQ3 (Primary — Class Imbalance):** How do `class_weight`, `RandomOverSampler`, and `SMOTENC` affect performance when applied strictly inside training folds?
4. **RQ4 (Secondary — Cross-Era Harmonization & Transfer):** Under a clinical harmonization audit (`1988 US/EU ↔ 2013 Tehran`, `N = 1,223`), how well do harmonized models transfer across 25 years and geography, and how sensitive is transfer to potentially non-equivalent `restecg` harmonization?
5. **RQ5 (Exploratory — External Endpoints, Leakage, Explainability & Subgroups):** How severely does follow-up `time` leakage distort `UCI-519` all-cause mortality prediction, how do models behave on `SAHeart`, how stable are SHAP feature rankings (`Spearman ρ`), and how does LOHO performance vary across exploratory age/sex subgroups?

---

## 4. Multi-Dataset Inventory (`N = 1,984`)

All raw files were downloaded from official repositories with SHA-256 checksums recorded in `data/raw/dataset_metadata.json`:

| Tier | Dataset | Cohort | Era & Region | Clinical Endpoint | Features | N | Positives | Prevalence (%) |
|---|---|---|---|---|---:|---:|---:|---:|
| Primary | UCI-45 Heart Disease | Cleveland | 1988 (USA) | Angiographic CAD (`num>0`) | 13 | 303 | 139 | 45.87% |
| Primary | UCI-45 Heart Disease | Hungarian | 1988 (Hungary) | Angiographic CAD (`num>0`) | 13 | 294 | 106 | 36.05% |
| Primary | UCI-45 Heart Disease | Switzerland | 1988 (Switzerland) | Angiographic CAD (`num>0`) | 13 | 123 | 115 | 93.50% |
| Primary | UCI-45 Heart Disease | VA Long Beach | 1988 (USA VA) | Angiographic CAD (`num>0`) | 13 | 200 | 149 | 74.50% |
| Secondary | UCI-412 Z-Alizadeh Sani | Tehran (`tehran_2013`) | 2013 (Iran) | Angiographic CAD (`Cath=Cad`) | 55 | 303 | 216 | 71.29% |
| Exploratory | UCI-519 Heart Failure | Faisalabad (`faisalabad_2020`) | 2020 (Pakistan) | All-cause mortality (`DEATH_EVENT`) | 11 | 299 | 96 | 32.11% |
| Exploratory | Stanford ESL SAHeart | Western Cape (`western_cape_sa`) | 1983 (South Africa) | CHD (`chd`) | 9 | 462 | 160 | 34.63% |

**Important Cohort Distinction:** Although the repository spans 7 cohorts (`N = 1,984`), **Primary LOHO uses 4 hospitals (`UCI-45`, `N = 920`)** and **Secondary Harmonized LOHO uses 5 hospitals (`UCI-45 + Tehran`, `N = 1,223`)**. `UCI-519` (all-cause mortality) and `SAHeart` (epidemiological CHD) have distinct endpoints and are evaluated separately.

In `UCI-45`, duplicate auditing confirmed `0` cross-hospital feature duplicates (`4` within-hospital duplicates: `2` Hungarian, `2` VA). Missingness (`?`) was strongly site-dependent: `ca` was missing in `1.32%` of Cleveland vs. `98.98%` (Hungarian), `95.93%` (Switzerland), and `99.00%` (VA); `thal` was missing in `0.66%` of Cleveland vs. `90.48%` (Hungarian), `42.28%` (Switzerland), and `83.00%` (VA). `UCI-412`, `UCI-519`, and `SAHeart` had `0` missing values.

---

## 5. Preprocessing & Clinical Feature-Harmonisation Audit

### 5.1 Preprocessing Within Cohorts
- **UCI-45 (`13` features):** `5` continuous (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`) and `8` categorical (`sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`, `thal`) features. Only physiologically impossible zeros (`chol == 0`: `100%` Switzerland, `24.5%` VA; `trestbps == 0`: `0.5%` VA) were converted to `NaN` inside `ZeroToNanTransformer`, preserving valid zeros (`oldpeak`, `fbs`, `exang`, `ca`). Continuous features used median imputation (plus `StandardScaler` for LR); categorical features used most-frequent imputation and `OneHotEncoder(handle_unknown="ignore")`.
- **UCI-519 Heart Failure:** Strictly excluded follow-up `time` from the `11`-feature baseline cohort; `time` was retained only in the explicit leakage ablation.

### 5.2 Clinical Harmonisation Audit (`UCI-45` ↔ `UCI-412` Tehran, `N = 1,223`)

| Mapped Variable | UCI-45 Definition (Units) | UCI-412 Definition (Units) | Transformation Rule | Information Loss & Clinical Caveats | Equivalence |
|---|---|---|---|---|---|
| `age` | Age in **years** (`28–77`) | `Age` in **years** (`30–86`) | Direct float cast | None | **Exact** |
| `sex` | Binary (`1`=male, `0`=female) | `Sex` (`Male` / `Fmale` typo) | `Male -> 1.0`, `Fmale/Female -> 0.0` | None | **Exact** |
| `trestbps` | Resting BP on hospital admission (**mm Hg**; 59 missing, 1 zero) | `BP` resting systolic BP (**mm Hg**, `90–190`, 0 missing) | Direct float cast + `ZeroToNan` | Admission vs. clinic measurement context may differ | **Approximate** |
| `fbs` | Binary (`1` if `> 120 mg/dl`, else `0`; 90 missing) | `FBS` continuous (**mg/dl**, `62–400`, 0 missing) | `(FBS > 120).astype(float)` | Continuous glycemic severity discarded | **Approximate** |
| `cp` | Single 4-class rating (`1` typical, `2` atypical, `3` non-anginal, `4` asymptomatic) | Binary flags: `Typical Chest Pain`, `Atypical`, `Nonanginal` (mutually exclusive) | `Typical->1`, `Atypical->2`, `Nonanginal->3`, none->`4` | **Severe referral-spectrum shift:** `cp=1` is `3.3%–7.6%` in UCI-45 vs. **`54.1%`** in Tehran; `cp=4` (`41.8%–79.7%` vs. **`9.9%`**) is inferred from absence of pain flags | **Approximate (spectrum shift)** |
| `restecg` | `0`: normal; `1`: ST-T abnormality (**>0.05 mV**); `2`: LVH (**Estes' criteria**) | Indicators: `LVH`, `St Elevation`, `St Depression`, `Tinversion` | `LVH->2`; else `(StElev \| StDep \| Tinv)->1`; else `0` | **Potentially non-equivalent:** UCI-412 lacks `>0.05 mV` threshold and Estes' criteria documentation; overwrites 1 dual-finding case; `restecg=2` varies starkly (`48.8%` Cleveland vs. `2.0%–13.5%` elsewhere) | **Approximate / Potentially Non-Equivalent** |

Because `restecg` equivalence is uncertain, Section 8.2 evaluates an explicit **5-feature ablation without `restecg`**.

---

## 6. Experimental Design, Hyperparameter Strategy & Leakage Safeguards

All experiments used `seed = 42` (`config.yaml`):
- **Models Evaluated:** `DummyClassifier` (`most_frequent`, `prior`), `LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`, and `XGBClassifier`.
- **Hyperparameter Protocol:** Primary UCI-45 within-hospital CV (`5×5` folds) and 4-site LOHO used inner 3-fold `StratifiedKFold` or group-aware `LeaveOneGroupOut` `GridSearchCV` on training data only. Secondary/Exploratory benchmarks (`run_imbalance_experiments`, `run_all_multi_dataset_experiments`) used fixed default configurations (`C=1.0`, `n_estimators=100`, `max_iter=100`) to keep cross-cohort comparisons uniform without inner grid search.
- **Note on Repeated-CV Variance:** Standard deviations reported across `25` folds (`5×5` CV) quantify split resampling variability across overlapping folds rather than independent test-set standard errors.
- **Leakage Safeguards:** Automated tests (`tests/`, 22/22 passing) verify exclusion of `num`, `target`, `hospital`, `record_id`, `time`, and `row.names`; train-only fitting of imputers/scalers; integer-only categories under `SMOTENC`; and zero cross-hospital duplicates in `UCI-45`.

---

## 7. Primary Study Results: UCI-45 Cross-Hospital Generalization (`N = 920`)

### 7.1 Within-Hospital CV vs. 4-Site LOHO & Trivial Baselines (13 Features)

| Model | Cleveland 5×5 CV ROC-AUC | LOHO Macro ROC-AUC | Cleveland LOHO | Hungarian LOHO | Switzerland LOHO | VA LOHO | LOHO Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| `DummyClassifier` (`most_frequent` / `prior`) | `0.500` | `0.500` | `0.500` | `0.500` | `0.500` | `0.500` | `0.541–0.935` / `0.250–0.311` |
| **Logistic Regression** | **0.916 ± 0.033** | **0.807 ± 0.075** | 0.846 | **0.892** | 0.754 | **0.734** | **0.178** |
| **Random Forest** | 0.915 ± 0.037 | 0.803 ± 0.077 | 0.846 | 0.886 | **0.764** | 0.717 | 0.182 |
| **HistGradientBoosting** | 0.897 ± 0.037 | 0.794 ± 0.079 | **0.850** | 0.867 | 0.757 | 0.701 | 0.180 |
| **XGBoost** | 0.891 ± 0.041 | 0.782 ± 0.088 | 0.837 | 0.866 | 0.755 | 0.670 | 0.188 |

- **Why Trivial Baselines Matter:** On Switzerland (`93.5%` positive), the 3 training hospitals are `50.6%` negative, causing `dummy_most_frequent` to predict all `0` (`6.5%` accuracy); in contrast, when Tehran is included (5-site LOHO), training majority flips to `1`, giving `dummy_most_frequent` `93.5%` accuracy (`0.966` F1) at `0.500` ROC-AUC. Thresholded accuracy alone is therefore misleading under prevalence shift.
- **Why Logistic Regression Matched or Exceeded Tree Ensembles:** Regularized linear modeling (`C=0.1` selected by inner `LeaveOneGroupOut` across all 4 LOHO splits!) resists overfitting to Cleveland-only features (`ca`, `thal`) that are `83%–99%` missing in external hospitals, whereas flexible tree splits overfit small training cohorts (`n = 617–797`).
- **Exploratory Patient-Level Paired Bootstrap (`N = 920` across `K = 4` hospitals):** Unclustered patient-level paired bootstrap (unadjusted for intra-hospital correlation or 9 pairwise tests) showed higher ROC-AUC for LR vs. XGBoost (`Δ = +0.0205`, 95% CI `[0.0041, 0.0355]`, `p = 0.012`), PR-AUC (`Δ = +0.0393`, `p < 0.001`), and Brier (`Δ = -0.0089`, `p = 0.020`), and higher PR-AUC (`Δ = +0.0238, p = 0.016`) and lower Brier (`Δ = -0.0061, p = 0.028`) vs. RF. Because observations are clustered within only `K = 4` hospitals, these `p`-values are strictly exploratory descriptors and do **not** establish universal algorithmic superiority.

### 7.2 Calibration & Oracle Prevalence-Shift Sensitivity

| Held-Out Site (`N`, `n_neg`) | LR Uncal Brier (95% CI) | LR Uncal ECE (95% CI) | LR Sigmoid Brier / ECE | LR Cal Intercept / Slope | Note |
|---|---:|---:|---:|---:|---|
| Cleveland (`303`, `164`) | `0.185 (0.161–0.208)` | `0.142 (0.107–0.192)` | `0.190` / `0.162` | `-0.932` / `1.157` | Moderate over-prediction |
| Hungarian (`294`, `188`) | `0.154 (0.132–0.177)` | `0.159 (0.127–0.202)` | `0.179` / `0.211` | `-1.183` / `1.348` | Training prevalence > site |
| Switzerland (`123`, **`8`**) | `0.197 (0.158–0.233)` | **`0.321 (0.271–0.373)`** | `0.183` / `0.298` | **`+2.691`** / `0.818` | **Unstable (`n_neg = 8 < 20`)** |
| VA Long Beach (`200`, `51`) | `0.176 (0.147–0.207)` | `0.118 (0.085–0.179)` | `0.171` / `0.100` | `+0.639` / `0.682` | Sigmoid slightly helps |

Training-only Platt (`sigmoid`) and `isotonic` calibration slightly improved Random Forest (`macro Brier: 0.1821 → 0.1761`, `macro ECE: 0.2030 → 0.1847`) but could not resolve external prevalence shift (`Switzerland ECE: 0.280–0.339`). As an **analytical oracle sensitivity diagnostic** (using held-out target prevalence `π_target`, which is **unavailable before deployment**), Bayes prior-odds adjustment lowered macro ECE from `0.172–0.203` to `0.055–0.073`, and reduced Switzerland LR ECE from `0.3211` to `0.0282` (`Brier: 0.1965 → 0.0522`), confirming prevalence shift as the dominant source of miscalibration.

### 7.3 Threshold Sensitivity Analysis (LR Macro-Average Across 4 Held-Out Hospitals)

| Threshold Rule | Avg Threshold | Accuracy | Precision | Recall | Specificity | F1 | Balanced Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fixed_0.30` | 0.300 | 0.716 | 0.702 | **0.925** | 0.407 | 0.779 | 0.666 |
| `fixed_0.40` | 0.400 | 0.729 | 0.734 | 0.880 | 0.493 | 0.784 | 0.687 |
| `fixed_0.50` | 0.500 | 0.745 | 0.770 | 0.838 | 0.631 | 0.789 | 0.735 |
| `fixed_0.60` | 0.600 | 0.728 | 0.810 | 0.749 | 0.721 | 0.766 | **0.735** |
| `fixed_0.70` | 0.700 | 0.671 | **0.849** | 0.615 | **0.799** | 0.701 | 0.707 |
| `train_oof_f1` (train only) | 0.328 | 0.722 | 0.709 | 0.916 | 0.429 | 0.782 | 0.673 |
| `train_oof_youden` (train only) | 0.486 | **0.749** | 0.784 | 0.828 | 0.592 | **0.790** | 0.710 |

Training-only Youden thresholding (`0.486`) achieved the highest macro F1 (`0.790`) and accuracy (`0.749`), but site-level shifts remained: on Cleveland (`45.9%` positive), training hospitals pushed `train_oof_f1` down to `0.350` (lowering accuracy to `0.630`), whereas `fixed_0.60` achieved `0.769` accuracy.

### 7.4 Class Imbalance Strategies (`none`, `class_weight`, `RandomOverSampler`, `SMOTENC`)
Across all four strategies in `UCI-45` LOHO, discrimination changed modestly (LR ROC-AUC: `0.7971` `none`, `0.7988` `class_weight`, `0.8023` `random_oversampling`, `0.7855` `smotenc`). `class_weight` and `random_oversampling` slightly raised LR balanced accuracy (`0.730 → 0.744` / `0.741`), while `SMOTENC` offered no consistent external generalization benefit.

---

## 8. Secondary Study Results: Cross-Era & Cross-Country Transfer (`N = 1,223`)

### 8.1 5-Site Harmonized LOHO & Bidirectional Transfer (`1988 US/EU ↔ 2013 Tehran`)
- **1988 US/EU (`N = 920`) → 2013 Tehran (`N = 303`, 6 features):** LR achieved **`ROC-AUC = 0.764` (95% CI `0.695–0.831`)**, `PR-AUC = 0.837`, `Brier = 0.285`, `ECE = 0.341`. Training-only sigmoid calibration reduced Tehran ECE slightly (`0.321`), isotonic RF achieved `ROC-AUC = 0.768` (`Brier = 0.226`, `ECE = 0.260`), and oracle prior-odds adjustment lowered LR ECE to `0.220` (`Brier = 0.207`).
- **Reverse Single-Site Transfer (`2013 Tehran → 1988 UCI-45`):** Achieved lower discrimination (`0.725` Cleveland, `0.695` Hungarian, `0.602` VA, `0.591` Switzerland for LR; `0.739` Cleveland for XGBoost), showing multi-site training generalizes better than single-site training.
- **Minimal 2-Feature Sensitivity (`age + SBP`, `N = 1,685`):** Drops LOHO ROC-AUC to `0.564–0.733` (LR) and `0.458–0.655` (RF).

### 8.2 Sensitivity Ablation Without `restecg` (5-Feature vs. 6-Feature Schema)

| Model | 5-Site Macro AUC (6-Feat w/ `restecg`) | 5-Site Macro AUC (5-Feat No `restecg`) | Tehran Transfer AUC (6-Feat → 5-Feat) | Cleveland LOHO AUC (6-Feat → 5-Feat) |
|---|---:|---:|---:|---:|
| **Logistic Regression** | 0.7666 | **0.7686** | `0.7638 → 0.7561` | `0.7825 → 0.7869` |
| **Random Forest** | 0.7166 | **0.7321** | `0.7425 → 0.6987` | `0.7135 → 0.7596` |
| **HistGradientBoosting** | 0.7373 | **0.7585** | `0.7226 → 0.7093` | `0.7410 → 0.7453` |
| **XGBoost** | 0.7608 | **0.7641** | `0.7456 → 0.7366` | `0.7684 → 0.7836` |

Removing `restecg` **improved 5-site macro ROC-AUC across all four models** (notably `+0.021` for HGB and `+0.016` for RF, driven by Cleveland and Switzerland where `restecg` coding diverged sharply), confirming our harmonization audit concern. On Tehran transfer specifically, `restecg` added slight positive signal (`+0.008` LR).

---

## 9. Exploratory Study Results: External Benchmarks, Leakage, SHAP & Subgroups

### 9.1 Native Benchmarks & `UCI-519` Follow-Up `time` Leakage Ablation (5×5 CV)

| Cohort (Endpoint) | Model(s) | ROC-AUC (Mean ± SD) | PR-AUC | F1 | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|
| **UCI-412 Tehran (`55` feat, Angiographic CAD)** | **RF** / LR | **0.920 ± 0.039** / `0.918 ± 0.035` | `0.961` / `0.966` | `0.913` / `0.894` | `0.106` / `0.109` | `0.129` / `0.098` |
| **UCI-519 Heart Failure (No `time`, `11` feat, All-cause mortality)** | **RF** / XGB | **0.785 ± 0.064** / `0.781 ± 0.062` | `0.643` / `0.660` | `0.520` / `0.567` | `0.172` / `0.172` | `0.116` / `0.123` |
| **UCI-519 Heart Failure (With `time` LEAK, `12` feat)** | **RF** / XGB | *0.906 ± 0.033* / *0.904 ± 0.030* | *0.824* / *0.824* | *0.750* / *0.746* | *0.118* / *0.116* | *0.105* / *0.107* |
| **ESL SAHeart (`9` feat, Epidemiological CHD)** | **LR** / XGB | **0.776 ± 0.042** / `0.738 ± 0.045` | `0.657` / `0.609` | `0.558` / `0.518` | `0.180` / `0.193` | `0.093` / `0.107` |

Including follow-up `time` in `UCI-519` artificially inflated 5×5 CV ROC-AUC by **`+0.11 to +0.16`** (`+0.109` LR, `+0.122` RF, `+0.123` XGB, `+0.164` HGB).

### 9.2 Explainability & Exploratory Subgroup Findings
- **UCI-45 SHAP Stability:** Top LOHO predictors (LR) were `cp` (`0.618`), `oldpeak` (`0.401`), `exang` (`0.366`), `thalach` (`0.317`), and `sex` (`0.314`). Cross-hospital LOHO Spearman rank correlations were `ρ = 0.654–0.885` for Logistic Regression (`0.549–0.879` across tree/boosting models), whereas within-hospital Cleveland diverged from `LOHO_cleveland` (`ρ = 0.176, p = 0.566` LR) due to `83%–99%` missingness of `ca` and `thal` outside Cleveland.
- **External Cohort SHAP (LR):** Top features were `Typical Chest Pain`, `Age`, `DM`, `Tinversion`, `TG` (`UCI-412` Tehran); `ejection_fraction`, `age`, `serum_creatinine`, `anaemia`, `serum_sodium` (`UCI-519` Heart Failure); and `age`, `famhist`, `typea`, `ldl`, `tobacco` (`SAHeart`).
- **Exploratory Subgroups (`UCI-45` Pooled LOHO LR):** Age `<50` (`n=292`, AUC `0.829`), `50–59` (`n=375`, AUC `0.801`), `>=60` (`n=253`, AUC `0.742`); Male (`n=726`, AUC `0.795`, F1 `0.810`) vs. Female (`n=194`, AUC `0.786`, F1 `0.595`). Site-stratified cells with `n < 20` or `< 5` events are flagged as statistically unstable in `results/tables/subgroup_results.csv`.

---

## 10. Discussion, Limitations & Conclusion

1. **Internal validation overestimates external generalization** across hospitals (`0.916 → 0.807`), eras/countries (`0.920 → 0.764`), and especially under temporal leakage (`+0.11–0.16` AUC in `UCI-519`).
2. **Feature harmonization requires clinical auditing, not just matching names:** Removing potentially non-equivalent `restecg` improved 5-site macro AUC across all four models.
3. **Regularized Logistic Regression provides competitive cross-hospital robustness** in small-sample multi-site settings where tree ensembles overfit site-specific missingness.
4. **Probability calibration and fixed thresholds fail under prevalence shift** unless target-site base rates or local recalibration are available.

See [LIMITATIONS.md](LIMITATIONS.md) for all methodological and clinical limitations.

---

## 11. References

1. Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). *Heart Disease*. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
2. Alizadeh Sani, Z., et al. (2013). *Z-Alizadeh Sani Dataset*. UCI Machine Learning Repository. https://doi.org/10.24432/C5Q31T
3. Chicco, D., & Jurman, G. (2020). Machine learning can predict survival of patients with heart failure from serum creatinine and ejection fraction alone. *BMC Medical Informatics and Decision Making*, 20, 16.
4. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (SAHeart dataset; Rossouw et al., 1983, *S Afr Med J*).
5. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
6. Van Calster, B., et al. (2019). Calibration: the Achilles heel of predictive analytics. *BMC Medicine*, 17, 230.
7. Chawla, N. V., et al. (2002). SMOTE: Synthetic Minority Over-sampling Technique. *JAIR*, 16, 321–357.
