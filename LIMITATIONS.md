# Limitations & Threats to Validity

This document details the methodological, data, and clinical limitations of `cross-hospital-heart-disease-ml`. **This project is an academic/methodological investigation and does not establish clinical validity or readiness for clinical deployment.**

---

## 1. Historical & Heterogeneous Nature of the Cohorts
The four primary cardiovascular datasets span nearly four decades and four geographic regions:
- **UCI Heart Disease (ID 45, `N=920`, 1988):** Collected at four US/European referral hospitals (Cleveland, Hungarian, Switzerland, VA Long Beach).
- **ESL South African Heart Disease (`N=462`, 1983):** Epidemiological cohort from Western Cape, South Africa (retrospective case-control study of men).
- **UCI Z-Alizadeh Sani (`N=303`, 2013):** Contemporary Iranian hospital angiography cohort (Tehran).
- **UCI Heart Failure Clinical Records (`N=299`, 2020):** Pakistani heart failure cohort (Faisalabad) predicting **all-cause mortality (`DEATH_EVENT`)** rather than angiographic CAD diagnosis. The dataset does not distinguish cardiovascular from non-cardiovascular causes of death.

Diagnostic standards, imaging sensitivity, biomarkers, and medication regimens differ markedly across eras and health systems.

## 2. Small Per-Cohort Sample Sizes
Individual cohorts contain between `123` (Switzerland) and `462` (SAHeart) patients (`1,984` total across all 7 cohorts). Small test sets widen confidence intervals (e.g., Switzerland harmonized LOHO Logistic Regression 95% CI: `0.532–0.942`) and constrain the capacity of nonlinear tree ensembles.

## 3. Hospital-Level Distribution, Endpoint & Prevalence Shift
Target prevalence varies from `32.11%` (Faisalabad Heart Failure) and `34.63%` (SAHeart) to `71.29%` (Tehran CAD), `74.50%` (VA Long Beach), and `93.50%` (Switzerland). Furthermore, **UCI-45 and UCI-412 share an angiographic CAD diagnosis endpoint**, whereas **UCI-519 (`DEATH_EVENT`) measures prognosis/mortality** and **SAHeart (`chd`) measures epidemiological coronary heart disease incidence**. Cross-dataset transfer was therefore restricted strictly to compatible diagnostic CAD cohorts (UCI-45 ↔ UCI-412, plus the exploratory `age + SBP` sensitivity check across CAD/CHD cohorts) and never pooled blindly across incompatible endpoints.

## 4. Severe Cross-Hospital Missingness & Zero-Encoding Artifacts
In UCI-45, missingness is strongly site-dependent (`ca` missing in `1.32%` of Cleveland vs. `98.98%` of Hungarian and `99.00%` of VA; `chol=0` in `100%` of Switzerland and `24.5%` of VA). By contrast, Z-Alizadeh Sani (`N=303`), Heart Failure (`N=299`), and SAHeart (`N=462`) contain `0` missing values, though Z-Alizadeh Sani contains minor raw quirks (`Sex='Fmale'`, constant `Exertional CP='N'`).

## 5. Harmonization Information Loss
Cross-era transfer between UCI-45 (1988) and Z-Alizadeh Sani (2013) is constrained to **6 shared clinical variables** (`age`, `sex`, `trestbps`, `fbs`, `cp`, `restecg`). Dropping 7 UCI-45 variables (`ca`, `thal`, `slope`, `oldpeak`, `thalach`, `exang`, `chol`) reduces LOHO ROC-AUC by `~4–6` points relative to the 13-feature schema, while omitting Z-Alizadeh Sani's 49 additional laboratory/echocardiographic variables (`EF-TTE`, `Region RWMA`, `TG`, etc.) lowers Tehran ROC-AUC from `0.920` (55-feature native CV) to `0.764` (6-feature external transfer).

## 6. Selection & Demographic Bias
Angiography cohorts (UCI-45, UCI-412) reflect symptomatic referral populations rather than general screening populations. VA Long Beach is `97.0%` male, Switzerland is `91.9%` male, and SAHeart is a male-only epidemiological cohort.

## 7. Follow-Up Time Leakage in Prognostic Datasets
In UCI-519 Heart Failure, the `time` feature records follow-up duration until death or censoring. Including `time` artificially inflates 5×5 CV ROC-AUC from `0.731–0.785` to `0.872–0.906` (`+0.12` to `+0.16` AUC). Baseline prognostic deployment must exclude `time`.

## 8. Limitations of Calibration, Subgroups & Explanations
- Oracle Bayes prior-odds adjustment demonstrates the upper-bound effect of knowing target prevalence (`π_target`), which is unavailable prior to local site deployment without a calibration sample.
- Site-stratified subgroup analyses (e.g., VA females `n=6`, Switzerland negatives `n=8`) are statistically unstable and strictly exploratory.
- SHAP feature attributions quantify predictive importance under the model's imputation and harmonization assumptions—not causal physiological effects.

## 9. Lack of Contemporary Clinical Validation
No prospective evaluation, decision-curve clinical utility assessment, or regulatory testing has been performed. This work is strictly methodological and educational.
