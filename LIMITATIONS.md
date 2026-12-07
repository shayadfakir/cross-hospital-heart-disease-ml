# Limitations & Threats to Validity

This document details the methodological, data, and clinical limitations of `cross-hospital-heart-disease-ml`. **This project is an academic/methodological investigation and does not establish clinical validity or readiness for clinical deployment.**

---

## 1. Historical Nature of the Dataset
The UCI Heart Disease dataset (ID 45) was collected in the late 1980s across four institutions (Cleveland Clinic Foundation, Hungarian Institute of Cardiology, University Hospital Zurich/Basel, and V.A. Medical Center Long Beach). Diagnostic criteria, electrocardiographic equipment, laboratory assays, and patient demographics have changed substantially since then. Models trained on this historical cohort cannot be assumed to generalize to contemporary clinical populations.

## 2. Small Sample Size
The combined dataset contains only **920** records (`303` Cleveland, `294` Hungarian, `123` Switzerland, `200` VA Long Beach). In Leave-One-Hospital-Out (LOHO) validation, training sets range from `617` to `797` patients, and held-out test sets are small—especially Switzerland (`n = 123`, with only `8` negative cases). Small sample sizes increase variance in performance estimates, widen bootstrap confidence intervals (e.g., Switzerland Logistic Regression ROC-AUC 95% CI: `0.552–0.949`), and limit the complexity of models that can be trained reliably.

## 3. Hospital-Level Distribution & Prevalence Shift
Target prevalence varies dramatically across sites:
- Hungarian: `36.05%` (`106/294`)
- Cleveland: `45.87%` (`139/303`)
- VA Long Beach: `74.50%` (`149/200`)
- Switzerland: `93.50%` (`115/123`)

This extreme prevalence shift directly degrades probability calibration (positive calibration intercepts up to `+2.69` on Switzerland and negative intercepts down to `-1.64` on Hungarian) and alters precision/recall trade-offs at a fixed `0.5` decision threshold.

## 4. Severe Cross-Hospital Missingness & Zero-Encoding Artifacts
Missingness is strongly site-dependent rather than Missing Completely at Random (MCAR):
- `ca` (major vessels colored by fluoroscopy) is missing in `1.32%` of Cleveland records vs. `98.98%` (Hungarian), `95.93%` (Switzerland), and `99.00%` (VA).
- `thal` is missing in `0.66%` of Cleveland vs. `90.48%` (Hungarian), `42.28%` (Switzerland), and `83.00%` (VA).
- `chol = 0` appears in `100.0%` (`123/123`) of Switzerland and `24.5%` (`49/200`) of VA records, representing unrecorded cholesterol rather than true zero serum cholesterol.

Simple median/most-frequent imputation inside the pipeline cannot recover site-wide missing diagnostic modalities (`ca`, `thal`) and may attenuate or distort learned feature weights when transferring across sites.

## 5. Potential Selection Bias
Patients in the UCI cohorts were referred for coronary angiography—an invasive procedure typically reserved for symptomatic or high-suspicion patients. The dataset therefore reflects a selected referral population rather than a general primary-care or screening population. Notably, VA Long Beach is `97.0%` male (`6` female records), and Switzerland is `91.9%` male (`10` female records).

## 6. Limited External Validity
Even though LOHO validation tests out-of-site generalization across four historical cohorts, all four datasets share the same 13-feature retrospective schema and 1980s clinical context. Performance on modern electronic health record (EHR) data, contemporary imaging/biomarkers, or non-angiographic endpoints is unknown.

## 7. Lack of Contemporary Clinical Validation
No prospective evaluation, clinical workflow integration, decision-curve net-benefit analysis against modern clinical risk scores (e.g., ASCVD, SCORE2), or regulatory review was performed.

## 8. Limitations of Subgroup Analysis
Subgroup analyses by age (`<50`, `50–59`, `>=60`), sex, and hospital site are strictly **exploratory**. Several site-stratified subgroups have very small sample sizes or fewer than 5 positive/negative events (e.g., females in VA Long Beach: `n = 6`; negative cases in Switzerland: `n = 8`), making subgroup ROC-AUC, calibration, and F1 estimates statistically unstable. No strong fairness or equity claims can be made from these sample sizes.

## 9. Limitations of Calibration Estimates
Expected Calibration Error (ECE) with 10 uniform bins and logistic calibration intercept/slope estimates are noisy on small test sets (`n = 123–303`). Furthermore, Platt scaling (`sigmoid`) and `isotonic` calibration fitted on 3 training hospitals cannot correct for an unknown target-hospital prevalence shift without local recalibration data from the target site.

## 10. Explainability Is Not Causality
SHAP values measure each feature's predictive contribution to a specific model's output given the training distribution and imputation scheme. They do **not** establish causal biological relationships, and ranking differences between within-hospital Cleveland and LOHO models partly reflect cross-site missingness (`ca`, `thal`) rather than physiological differences.
