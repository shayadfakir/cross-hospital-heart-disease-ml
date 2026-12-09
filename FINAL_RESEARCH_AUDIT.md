# Independent Academic & Methodological Research Audit

**Project:** `cross-hospital-heart-disease-ml`  
**Scope Audited:** Complete codebase (`src/`, `scripts/`, `tests/`, `notebooks/`, `run_all.py`, `config.yaml`), provenance metadata (`data/raw/dataset_metadata.json`, `results/logs/`), all 28 saved tables (`results/tables/`), and research documentation (`REPORT.md`, `LIMITATIONS.md`, `README.md`).  
**Audit Policy:** Read-only inspection; **no source files, experiments, or reports were modified** during this audit.

---

## Executive Summary

The repository demonstrates strong engineering hygiene, genuine leakage isolation within cross-validation and Leave-One-Hospital-Out (LOHO) pipelines, verifiable SHA-256 dataset provenance across 4 official datasets (7 cohorts, `N = 1,984`), and transparent reporting of negative findings (domain-shift AUC drops, calibration failure, and follow-up time leakage).

However, **6 critical/major methodological issues** must be addressed before presenting this work for an ETH Zurich Bio/Medical Informatics research application:
1. **Potentially non-equivalent `restecg` harmonization** and severe spectrum shift in `cp` between 1988 UCI-45 and 2013 Z-Alizadeh Sani (`UCI-412`).
2. **Overstated statistical significance claims** from an unclustered patient-level paired bootstrap (`N = 920`) across only `K = 4` hospitals without multiplicity correction.
3. **Absence of trivial baselines** (`DummyClassifier` majority-class and prior-probability baselines) to anchor accuracy and F1 under severe class-prevalence shift (e.g., 93.5% positive in Switzerland).
4. **Inaccurate Heart Failure endpoint terminology** (`"all-cause/cardiovascular mortality"` in `LIMITATIONS.md` instead of strictly `"all-cause mortality"`).
5. **Absence of threshold sensitivity analysis** (`0.30`–`0.70` and training-only threshold selection).
6. **Small-sample instability in calibration estimates** (Switzerland has only `n_neg = 8` negative observations) and minor inconsistencies/omissions in `REPORT.md` tables and `config.yaml`.

---

## 1. Critical Issues

### C1. Cross-Dataset Feature Harmonisation Risks (`UCI-45` ↔ `UCI-412` Tehran)
Audited [src/multi_dataset_loader.py](src/multi_dataset_loader.py#L205-L260) against the official `heart-disease.names` specification and raw `Z-Alizadeh sani dataset.xlsx` distributions:

| Harmonized Feature | UCI-45 Definition & Units | Z-Alizadeh Sani (UCI-412) Definition & Units | Transformation Rule | Information Loss & Clinical Caveats | Equivalence Classification | Recommendation |
|---|---|---|---|---|---|---|
| `age` | Patient age in **years** (`28–77`) | `Age` in **years** (`30–86`) | Identity cast to `float` | None | **Exact** | **Retain** |
| `sex` | Binary (`1` = male, `0` = female) | `Sex` (`Male` / `Fmale` typo) | Map `Male -> 1.0`, `Fmale/Female -> 0.0` | None | **Exact** | **Retain** |
| `trestbps` | Resting BP on hospital admission (**mm Hg**; `0` invalid in 1 VA record; 59 missing) | `BP` resting BP (**mm Hg**, `90–190`, 0 missing) | Identity cast to `float`; `ZeroToNanTransformer` handles `0 -> NaN` | Admission context vs. outpatient/ward measurement protocol may differ slightly | **Approximate** | **Retain** (document protocol difference) |
| `fbs` | Binary (`1` if fasting blood sugar `> 120 mg/dl`, else `0`; 90 missing) | `FBS` continuous fasting blood sugar (**mg/dl**, `62–400`, 0 missing) | `(FBS > 120).astype(float)` | Continuous glycemic severity (`121` vs. `400 mg/dl`) discarded by binarization | **Approximate (lossy binarization)** | **Retain** (matches UCI-45 definition exactly) |
| `cp` | Single 4-class clinician field: `1` typical angina, `2` atypical, `3` non-anginal, `4` asymptomatic | Separate fields: `Typical Chest Pain` (`0/1`), `Atypical` (`Y/N`), `Nonanginal` (`Y/N`) | Mutually exclusive (`164+93+16+30=303`); `1 -> 1`, `Atypical -> 2`, `Nonanginal -> 3`, none -> `4` | **Severe referral-spectrum shift:** `cp=1` is `3.3%–7.6%` in UCI-45 vs. **`54.1%`** in Tehran; `cp=4` is `41.8%–79.7%` in UCI-45 vs. **`9.9%`** in Tehran (`4` is inferred from absence of symptom flags, not explicitly coded asymptomatic) | **Approximate (spectrum & coding asymmetry)** | **Retain with explicit sensitivity note** |
| `restecg` | `0`: normal; `1`: ST-T wave abnormality (**> 0.05 mV**); `2`: probable/definite LVH **by Estes' criteria** | Binary indicators: `LVH` (`Y/N`), `St Elevation` (`0/1`), `St Depression` (`0/1`), `Tinversion` (`0/1`) | `LVH=='Y' -> 2.0`; else `(StElev \| StDep \| Tinv)==1 -> 1.0`; else `0.0` | **Potentially non-equivalent:** UCI-412 does not document the `> 0.05 mV` threshold or whether `LVH` used **Estes' criteria** (vs. Sokolow-Lyon/echo). Hierarchical rule also overwrites 1 Tehran patient who had both `LVH='Y'` and `St Depression/Tinversion=1`. Site coding is starkly asymmetric: `restecg=2` is `48.8%` in Cleveland vs. `2.0%–13.5%` elsewhere | **Approximate / Potentially Non-Equivalent** | **Run ablation sensitivity experiment without `restecg` (5-feature vs. 6-feature transfer)**; weaken equivalence claim |

### C2. Overstated Paired-Bootstrap Statistical Significance Claims
- **Location:** [REPORT.md](REPORT.md#L12) (Abstract), [REPORT.md](REPORT.md#L100), [README.md](README.md#L54), [src/evaluation.py](src/evaluation.py#L199-L243).
- **Issue:** `paired_bootstrap_diff` pools all `N = 920` LOHO predictions and resamples patients assuming i.i.d. independence, ignoring **within-hospital clustering** across only **`K = 4` hospitals**. Reporting `p = 0.012` / `p < 0.001` as confirmation that Logistic Regression "significantly outperformed" XGBoost overstates statistical evidence for hospital-level generalization (which has only 4 hospital clusters) and makes 9 pairwise comparisons (`3 models × 3 metrics`) without multiplicity correction (e.g., Holm-Bonferroni).
- **Required Fix:** Reframe paired patient-level bootstrap comparisons strictly as **exploratory patient-level comparisons** conditioned on these 4 specific cohorts, explicitly note within-hospital clustering and lack of multiplicity adjustment, and avoid claiming universal algorithmic superiority.

### C3. Absence of Trivial Baseline Comparisons (`DummyClassifier`)
- **Location:** [src/models.py](src/models.py), [src/training.py](src/training.py), [src/multi_dataset_experiments.py](src/multi_dataset_experiments.py).
- **Issue:** Neither `DummyClassifier(strategy="most_frequent")` nor `DummyClassifier(strategy="prior")` is evaluated. Without these baselines, thresholded accuracy and F1 on heavily skewed sites are misleading (e.g., on Switzerland with `93.50%` positive prevalence, predicting all positives yields `93.50%` accuracy and `0.966` F1, higher than Logistic Regression's `72.36%` accuracy and `0.830` F1 at threshold `0.5`, even though Logistic Regression achieves `0.754` ROC-AUC vs. `0.500` chance).
- **Required Fix:** Add leakage-safe `dummy_most_frequent` and `dummy_prior` baselines to primary (`UCI-45` within-site + LOHO) and secondary (`1988→2013` harmonized) benchmarks.

### C4. Inaccurate Heart Failure (`UCI-519`) Endpoint Description
- **Location:** [LIMITATIONS.md](LIMITATIONS.md#L12) (`"all-cause/cardiovascular mortality (DEATH_EVENT)"`); [REPORT.md](REPORT.md#L49) and [README.md](README.md#L33) (`"Mortality (DEATH_EVENT)"`).
- **Issue:** Chicco & Jurman (2020) record `DEATH_EVENT` as death during the follow-up period without adjudicating cause of death as cardiovascular vs. non-cardiovascular. Calling it "cardiovascular mortality" is factually unsupported.
- **Required Fix:** Standardize terminology across all files to **"All-cause mortality prediction using the `DEATH_EVENT` outcome"**.

---

## 2. Major Issues

### M1. Lack of Threshold Sensitivity & Training-Only Threshold Selection
- **Location:** [config.yaml](config.yaml#L103), [src/training.py](src/training.py), [src/multi_dataset_experiments.py](src/multi_dataset_experiments.py).
- **Issue:** All classification metrics (`accuracy`, `precision`, `recall`, `specificity`, `f1`, `balanced_accuracy`) are evaluated solely at fixed threshold `0.50`. Under severe cross-site prevalence shifts (`36.05%` to `93.50%`), a fixed `0.50` cutoff produces skewed sensitivity/specificity trade-offs (e.g., VA Long Beach LOHO LR specificity drops to `0.490` while sensitivity is `0.852`).
- **Required Fix:** Add a leakage-safe **threshold sensitivity analysis** across `{0.30, 0.40, 0.50, 0.60, 0.70}` plus a training-only Youden's J / F1 threshold evaluated once on each held-out hospital without touching held-out labels.

### M2. Calibration Small-Sample Instability & Oracle Framing
- **Location:** [src/training.py](src/training.py#L483-L573), [src/evaluation.py](src/evaluation.py#L21-L68), [scripts/run_advanced_analysis.py](scripts/run_advanced_analysis.py#L31-L64), [REPORT.md](REPORT.md#L104).
- **Audit Result (Leakage):** **PASS.** Held-out hospital labels are never used to fit `sigmoid` or `isotonic` `CalibratedClassifierCV` or select calibration methods.
- **Issues Found:**
  1. **Small-sample instability:** Switzerland has `n = 123` with only `n_neg = 8` negative cases; 10-bin `ECE` and logistic recalibration intercept/slope (`+2.54` to `+2.69`) are highly unstable with 8 negative events and currently lack bootstrap confidence intervals in `calibration_results.csv`.
  2. **Pooled vs. group-aware calibration CV:** `CalibratedClassifierCV(..., cv=5)` uses stratified 5-fold CV over the 3 pooled training hospitals rather than group-aware `LeaveOneGroupOut`.
  3. **Oracle sensitivity clarity:** `prior_shift_recalibrate` uses true held-out hospital prevalence (`pi_target = n_pos_test / n_test`). While labeled `prior_shift_oracle_bound` in code and "oracle sensitivity bound" in text, the Abstract of `REPORT.md` (line 12) and `README.md` (line 68) must explicitly state that target prevalence is unknown before deployment and that this is strictly an **analytical upper bound**, not a deployable calibration fix.

### M3. Flat Research Hierarchy in `REPORT.md`
- **Location:** [REPORT.md](REPORT.md#L89-L132).
- **Issue:** Primary (`UCI-45` cross-hospital LOHO), Secondary (`UCI-45 ↔ UCI-412` cross-era transfer), and Exploratory (`UCI-519` Heart Failure, `SAHeart`, SHAP, subgroups) experiments are grouped sequentially under Section 10 without clear hierarchy.
- **Required Fix:** Reorganize `REPORT.md` explicitly into:
  - **Primary Study:** UCI-45 Cross-Hospital Generalization (4 hospitals, LOHO, missingness, calibration, baselines).
  - **Secondary Study:** 1988 US/EU ↔ 2013 Tehran Cross-Era Transfer (6-feature harmonization + 5-feature sensitivity without `restecg`).
  - **Exploratory Studies:** Heart Failure All-Cause Mortality (`time` leakage audit), `SAHeart`, SHAP Stability, and Subgroups.

### M4. Methodological Inconsistency in Hyperparameter Tuning Across Experiments
- **Location:** [src/training.py](src/training.py#L63-L73) vs. [src/multi_dataset_experiments.py](src/multi_dataset_experiments.py#L73-L83) & [src/multi_dataset_experiments.py](src/multi_dataset_experiments.py#L201-L210).
- **Issue:** `UCI-45` primary within-hospital CV and LOHO experiments tune hyperparameters via inner `GridSearchCV`, whereas `src/multi_dataset_experiments.py` (`F1`, `F2`, `G`, `H`) fits fixed default estimators (`C=1.0`, `max_depth=None` for RF, `max_iter=100` for HGB). Similarly, `run_imbalance_experiments` in `src/training.py` uses fixed default estimators rather than inner tuning.
- **Required Fix:** Explicitly document which experiments use inner `GridSearchCV` vs. fixed default configurations in `REPORT.md` Section 7.

---

## 3. Minor Issues & Report Traceability Audit

All 28 tables in `results/tables/` were checked against every number in `REPORT.md`. Almost all numbers match the saved CSVs exactly, with the following minor presentation/metadata discrepancies found:

1. **`REPORT.md` Abstract & Section 12 (`+0.12 to +0.16` vs. `+0.109`):** Line 12 and line 137 state follow-up `time` inflated ROC-AUC by `"+0.12 to +0.16"`, whereas Logistic Regression gained `+0.1088` (`0.7636 -> 0.8724`). Should read `"+0.11 to +0.16"`.
2. **`REPORT.md` Table 10.4 ambiguity (lines 117–119):**
   - Line 117 (`UCI-412 Tehran`): Lists `Random Forest / LR` in the Model column, then puts only RF's `F1 (0.913)`, `Brier (0.106)`, and `ECE (0.129)` without indicating those belong to RF (LR had `F1=0.894, Brier=0.109, ECE=0.098`).
   - Line 118 (`UCI-519 Heart Failure`): Lists `Random Forest / XGB`, shows `0.520 / 0.567` for F1, and lists only RF's `Brier (0.172)` and `ECE (0.116)`.
   - Line 119 (`With time LEAK`): Shows `F1 = —`, even though `heart_failure_time_leakage_ablation.csv` records `f1_mean = 0.750` (`0.7496`).
3. **`REPORT.md` Section 11 SHAP range (line 128):** `"LOHO rankings correlated consistently across sites (Spearman ρ = 0.654–0.885)"` applies specifically to **Logistic Regression**; across tree/boosting models, `feature_ranking_spearman.csv` spans `0.549–0.879` (`XGBoost` Hungarian vs. Switzerland `ρ = 0.549, p = 0.052`). Clarify model scope.
4. **Stale subtitle in `config.yaml` (line 4):** Still reads `"A multi-site evaluation using the UCI Heart Disease dataset"` instead of reflecting the 4-dataset evaluation.
5. **Incomplete count in `results/logs/run_summary.json` (line 62):** `"n_rows": 920` records only UCI-45 row count rather than `1,984` total records across all 4 datasets.
6. **Missing `openpyxl` in `results/logs/environment.json`:** `src/utils.py` (`get_environment_info`) omits `openpyxl` (even though `requirements.txt` pins `openpyxl==3.1.5` and `load_z_alizadeh_sani` depends on it).
7. **Repeated CV variance note:** `within_hospital_summary.csv` and `multi_dataset_benchmark.csv` report `std` over 25 non-independent `5×5` CV folds without noting that repeated CV fold SDs reflect resampling split variability rather than independent test-set standard error.

---

## 4. Verified Strengths

1. **Leakage-Safe Pipelines:** Verified in [src/preprocessing.py](src/preprocessing.py), [src/models.py](src/models.py), [src/training.py](src/training.py), and [tests/test_leakage.py](tests/test_leakage.py):
   - `num`, `target`, `hospital`, `record_id`, `time`, and `row.names` are excluded from baseline predictors.
   - `ZeroToNanTransformer` converts only `chol == 0` and `trestbps == 0` while preserving valid clinical zeros (`oldpeak`, `fbs`, `exang`, `ca`).
   - Imputation, scaling, `SMOTENC` (operating on imputed mixed columns before one-hot encoding to prevent fractional categories), inner `GridSearchCV`, and calibration are all strictly isolated inside training splits.
   - Zero cross-hospital identical feature vectors exist in `UCI-45` (`results/tables/duplicate_audit.json`).
2. **Dataset Provenance & Reproducibility:** Official download URLs, UTC timestamps, file sizes, and SHA-256 hashes for all 4 datasets (`N = 1,984`) are recorded in `data/raw/dataset_metadata.json`; random seed `42` and library versions are captured.
3. **Automated Testing:** All **20/20 `pytest` tests** pass (`tests/test_data_loader.py`, `test_preprocessing.py`, `test_validation.py`, `test_metrics.py`, `test_leakage.py`, `test_reproducibility.py`, `test_multi_dataset.py`), with clean skipping when raw files are absent in CI.
4. **Scientific Integrity on Negative & Leakage Findings:** Transparently exposes the `0.916 -> 0.807` within-to-LOHO drop, calibration failure under prevalence shift, and the `+0.11 to +0.16` AUC inflation from follow-up `time` leakage in `UCI-519`.

---

## 5. Recommended Corrections & Exact Files Requiring Modification

| Action | Files to Modify | Reruns Needed |
|---|---|---|
| **1. Add `DummyClassifier` baselines** (`most_frequent`, `prior`) to UCI-45 CV/LOHO and 5-site harmonized LOHO | `src/models.py`, `src/training.py`, `src/multi_dataset_experiments.py`, `tests/test_metrics.py` or `tests/test_validation.py` | Re-run baseline rows & tables (`within_hospital_*`, `loho_*`, `harmonized_5site_loho.csv`) |
| **2. Add `restecg`-free 5-feature sensitivity experiment** (`age`, `sex`, `trestbps`, `fbs`, `cp`) alongside 6-feature harmonized transfer + document full 6-feature harmonization table | `src/multi_dataset_loader.py`, `src/multi_dataset_experiments.py`, `REPORT.md` | Run 5-feature sensitivity check (`~15s`) -> new table `harmonized_5feat_vs_6feat_sensitivity.csv` |
| **3. Add training-only threshold sensitivity analysis** (`0.30, 0.40, 0.50, 0.60, 0.70` + training-OOF Youden/F1 threshold evaluated on held-out hospitals) | `src/evaluation.py` or `scripts/run_advanced_analysis.py`, `run_all.py` | Run post-hoc on saved `loho_predictions.csv` + training OOF (`~10s`, no test leakage) -> `loho_threshold_sensitivity.csv` |
| **4. Fix Heart Failure endpoint wording** to `"All-cause mortality (DEATH_EVENT)"` | `LIMITATIONS.md`, `REPORT.md`, `README.md`, `src/multi_dataset_loader.py` | None |
| **5. Reframe statistical & calibration claims** (exploratory patient-level bootstrap caveat, `K=4` cluster limit, Switzerland `n_neg=8` instability, oracle sensitivity framing in Abstract/README, Brier/ECE bootstrap CIs in calibration) | `REPORT.md`, `README.md`, `LIMITATIONS.md`, `scripts/run_advanced_analysis.py` | Quick calibration CI addition (`~5s`) |
| **6. Restructure `REPORT.md` into Primary / Secondary / Exploratory tiers** & fix Table 10.4 + rounding/SHAP wording + `config.yaml`/`environment.json`/`run_summary.json` | `REPORT.md`, `config.yaml`, `src/utils.py`, `run_all.py`, `scripts/generate_report.py` | Re-run `run_all.py` (or targeted stages) + `pytest -v` + notebooks `03`/`05` |

---

## 6. Claims That Should Be Removed or Weakened

1. **Remove:** `"all-cause/cardiovascular mortality"` in `LIMITATIONS.md` -> replace with `"all-cause mortality (DEATH_EVENT)"`.
2. **Weaken:** `"confirmed Logistic Regression significantly outperformed XGBoost..."` -> replace with `"in exploratory patient-level paired bootstrap comparisons across pooled LOHO predictions (N = 920 across K = 4 hospitals, unadjusted for intra-hospital clustering or multiple comparisons), Logistic Regression achieved higher ROC-AUC than XGBoost..."` and state explicitly that **`K = 4` hospitals cannot establish universal algorithmic superiority**.
3. **Weaken / Clarify:** `"LOHO rankings correlated consistently across sites (Spearman ρ = 0.654–0.885)"` -> restrict explicitly to Logistic Regression (`0.549–0.879` across all models).
4. **Clarify:** Every mention of Bayes prior-odds adjustment must explicitly state that it uses known test-site prevalence (`oracle sensitivity analysis`) and is **not** a deployable pre-deployment calibration method.
5. **Clarify:** `restecg` harmonization must be described as an **approximate mapping with potential criterion mismatch** rather than an exact measurement equivalence, pending the 5-feature vs. 6-feature sensitivity comparison.

---

**Audit Status:** **RESOLVED.** All critical, major, and minor issues identified above have been implemented, re-tested (`22/22` tests passing), and verified against `results/tables/`.

### Resolution Log
- **C1 (Feature Harmonisation):** Documented full 6-feature audit table in `REPORT.md` Section 5.2 and added 5-feature (no `restecg`) vs. 6-feature sensitivity ablation (`results/tables/harmonized_restecg_sensitivity.csv`).
- **C2 (Statistical Claims):** Reframed paired bootstrap tests in `REPORT.md` and `README.md` as exploratory patient-level comparisons (`K = 4` hospital clusters limit; no universal superiority claim) and added repeated-CV SD clarification.
- **C3 (Trivial Baselines):** Added `DummyClassifier` (`most_frequent`, `prior`) baselines in `src/models.py` and `scripts/run_audit_extensions.py` (`results/tables/baseline_comparisons.csv`).
- **C4 (Endpoint Terminology):** Standardized UCI-519 endpoint wording to `"All-cause mortality (DEATH_EVENT)"` across `REPORT.md`, `LIMITATIONS.md`, `README.md`, and `src/multi_dataset_loader.py`.
- **M1 (Threshold Sensitivity):** Added fixed `{0.30, 0.40, 0.50, 0.60, 0.70}` and training-only Youden/F1 threshold sensitivity analysis (`results/tables/loho_threshold_sensitivity.csv`).
- **M2 (Calibration Uncertainty & Oracle Clarity):** Added 1,000-bootstrap Brier/ECE 95% CIs (`results/tables/calibration_loho_with_cis.csv`), flagged Switzerland `n_neg = 8` instability, and explicitly framed Bayes prior-odds adjustment as an analytical oracle sensitivity diagnostic.
- **M3–M4 & Minor Fixes:** Reorganized `REPORT.md` into Primary / Secondary / Exploratory tiers, documented hyperparameter tuning vs. fixed defaults, fixed Table 10.4 / rounding / SHAP ranges, updated `config.yaml` subtitle, added `openpyxl` to `src/utils.py`, and recorded total `1,984` patients in `run_all.py`.
