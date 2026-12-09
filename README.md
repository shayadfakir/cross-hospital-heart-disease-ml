# Investigating Cross-Hospital Generalization, Calibration, and Explainability of Machine Learning Models for Heart Disease Prediction

*A multi-site, multi-dataset evaluation across 7 clinical cohorts (`N = 1,984`) in North America, Europe, West Asia, South Asia, and Africa.*

[![CI](https://github.com/shayadfakir/cross-hospital-heart-disease-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/shayadfakir/cross-hospital-heart-disease-ml/actions/workflows/ci.yml)

---

## Research Overview

Clinical machine learning models frequently achieve high accuracy under random within-hospital cross-validation, yet fail silently when deployed across hospitals, eras, or geographic populations due to **domain shift**, **prevalence shift**, **site-dependent missingness**, and **target leakage**.

This repository implements a **fully reproducible, leakage-audited experimental framework** evaluating **four official cardiovascular datasets (`7` cohorts, `N = 1,984` patients)** across **four model families** (`Logistic Regression`, `Random Forest`, `HistGradientBoosting`, and `XGBoost`):

1. **RQ1 — Cross-Hospital & Cross-Era Generalization:** How well do models generalize across hospitals in Leave-One-Hospital-Out (LOHO) validation (`UCI-45`, 4 sites) and across a 25-year cross-country gap (`1988 US/EU` ↔ `2013 Tehran` on a 6-feature harmonized CAD schema, `N = 1,223`)?
2. **RQ2 — Probability Calibration & Prevalence-Shift Sensitivity:** Do predicted probabilities remain calibrated across sites, and how much miscalibration is explained by target-site prevalence shift (via training-only Platt/isotonic calibration vs. Bayes prior-odds sensitivity analysis)?
3. **RQ3 — Class Imbalance:** How do `class_weight`, `RandomOverSampler`, and `SMOTENC` (applied on imputed mixed features before one-hot encoding) affect performance across cohorts?
4. **RQ4 — Explainability & Feature Stability:** Are SHAP feature rankings consistent across hospitals and external datasets (`Spearman ρ`), and how does site-specific missingness shift feature attribution?
5. **RQ5 — Exploratory Subgroups & Leakage Audits:** How does performance vary by age and sex, and how severely does follow-up `time` leakage inflate prognostic mortality predictions (`UCI-519 Heart Failure`)?

> **Disclaimer:** This is a methodological research project on public academic benchmarks. It does **not** establish clinical validity or readiness for clinical deployment.

---

## Multi-Dataset Architecture & Provenance (`N = 1,984`)

All datasets are downloaded automatically from official repositories with SHA-256 verification ([download_data.py](scripts/download_data.py)):

| Dataset | Cohort(s) | Region / Era | Clinical Endpoint | Features | Observations | Prevalence |
|---|---|---|---|---:|---:|---:|
| **UCI Heart Disease (ID 45)** | Cleveland, Hungarian, Switzerland, VA | USA / Europe (1988) | Angiographic CAD (`num > 0`) | 13 | 920 | 55.33% |
| **UCI Z-Alizadeh Sani (ID 412)** | Shaheed Rajaei Hospital, Tehran | Iran (2013) | Angiographic CAD (`Cath=Cad`) | 55 | 303 | 71.29% |
| **UCI Heart Failure (ID 519)** | Faisalabad Inst. of Cardiology | Pakistan (2020) | All-cause mortality (`DEATH_EVENT`) | 11 (+`time` audit) | 299 | 32.11% |
| **Stanford ESL SAHeart** | Western Cape Cohort | South Africa (1983) | CHD (`chd`) | 9 | 462 | 34.63% |
| **Total** | **7 Cohorts** | **4 Continents** | **3 CV Outcomes** | — | **1,984** | — |

```mermaid
flowchart LR
    A["4 Official Datasets<br/>(7 Cohorts, N=1,984)"] --> B["SHA-256, Schema,<br/>Missingness & Zero Audit"]
    B --> C["UCI-45 Study (N=920):<br/>Within-Site CV + 4-Site LOHO"]
    B --> D["Cross-Era CAD Study (N=1,223):<br/>6-Feature Harmonized 5-Site LOHO"]
    B --> E["External Benchmarks:<br/>Tehran (55 feat), HF (Time Leak), SAHeart"]
    C --> F["Leakage-Safe Pipelines +<br/>Imbalance (SMOTENC) + Calibration"]
    D --> F
    E --> F
    F --> G["SHAP Stability, Paired Bootstrap,<br/>20 PNG/PDF Figures & REPORT.md"]
```

---

## Key Empirical Findings

### 1. Primary Study: Cross-Hospital Generalization (`UCI-45`, `N = 920`)
- **Within-Hospital vs. 4-Site LOHO:** ROC-AUC drops from `0.916 ± 0.033` (within Cleveland 5×5 CV) to `0.807 ± 0.075` macro-average LOHO for Logistic Regression (`0.803` RF, `0.794` HGB, `0.782` XGBoost), vs. `0.500` for `DummyClassifier` baselines. In exploratory patient-level paired bootstrap comparisons (`N = 920` across `K = 4` hospitals, unadjusted for clustering), LR achieved higher ROC-AUC than XGBoost (`Δ = +0.021`), though `K = 4` hospitals cannot establish universal model superiority.
- **Calibration & Threshold Sensitivity:** Extreme prevalence shifts (`36.1%` Hungarian → `93.5%` Switzerland) produce severe external miscalibration (`Switzerland ECE = 0.321 [0.271–0.373]`, unstable with `n_neg = 8`) that training-only Platt/isotonic calibration cannot resolve; an **oracle** prior-odds sensitivity bound (assuming known test prevalence unavailable before deployment) lowers Switzerland LR ECE to `0.028`. Across fixed thresholds (`0.30–0.70`), recall shifts from `0.925` to `0.615` and specificity from `0.407` to `0.799` for LR.

### 2. Secondary Study: Cross-Era Transfer & Feature Harmonization (`N = 1,223`)
- **1988 US/EU → 2013 Tehran:** Models trained on 1980s US/European cohorts transfer to 2013 Tehran with `ROC-AUC = 0.764` (`95% CI 0.695–0.831`, LR) on 6 harmonized features, whereas single-hospital reverse transfer (`Tehran → UCI-45`) is weaker (`0.591–0.725`).
- **`restecg` Harmonization Ablation:** Dropping potentially non-equivalent `restecg` **improved 5-site macro ROC-AUC across all 4 models** (`0.767 → 0.769` LR, `0.717 → 0.732` RF, `0.737 → 0.759` HGB, `0.761 → 0.764` XGB).

### 3. Exploratory Benchmarks: Multi-Dataset CV & Follow-Up `time` Leakage
| Dataset | Best Model | ROC-AUC (Mean ± SD) | PR-AUC | Brier Score |
|---|---|---:|---:|---:|
| **UCI-45 Cleveland (`n=303`, 13 feat)** | Logistic Regression | **0.916 ± 0.033** | 0.915 | 0.116 |
| **UCI-412 Tehran (`n=303`, 55 feat)** | Random Forest / LR | **0.920 ± 0.039** / 0.918 | 0.961 / 0.966 | 0.106 / 0.109 |
| **UCI-519 Heart Failure (No `time`, `11` feat, All-cause mortality)** | Random Forest / XGB | **0.785 ± 0.064** / 0.781 | 0.643 / 0.660 | 0.172 |
| **UCI-519 Heart Failure (With `time` LEAK)** | Random Forest | *0.906 ± 0.033 (Inflated)* | *0.824* | *0.118* |
| **ESL SAHeart (`n=462`, 9 feat)** | Logistic Regression | **0.776 ± 0.042** | 0.657 | 0.180 |

- **Follow-Up Time Leakage:** Including follow-up `time` in `UCI-519` Heart Failure artificially inflates 5×5 CV ROC-AUC by **+0.11 to +0.16** (`0.785 → 0.906` RF; `0.731 → 0.895` HGB).

---

## Key Visualizations

![Multi-Dataset Cohort Overview](results/figures/fig15_multi_dataset_overview.png)
![Cross-Era Transfer and Calibration](results/figures/fig16_cross_era_tehran_transfer.png)
![Heart Failure Follow-Up Time Leakage Ablation](results/figures/fig17_heart_failure_leakage_ablation.png)
![Multi-Dataset Benchmark Comparison](results/figures/fig18_multi_dataset_benchmark_comparison.png)

---

## Installation & Reproducibility

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_all.py
.\.venv\Scripts\python.exe -m pytest -v
```
*(Pass `--force` to `run_all.py` to bypass cached tables and re-run all experiments from scratch.)*

---

## Project Structure

```text
cross-hospital-heart-disease-ml/
├── config.yaml                          # Centralized seeds, URLs, features & CV settings
├── run_all.py                           # Single-command end-to-end pipeline
├── requirements.txt                     # Pinned Python 3.13.6 dependencies
├── REPORT.md                            # Complete multi-dataset research report
├── LIMITATIONS.md                       # Methodological & clinical limitations
├── scripts/
│   ├── download_data.py                 # Official downloads + SHA-256 verification
│   ├── validate_data.py                 # UCI-45 schema, missingness, zero & duplicate audits
│   ├── run_advanced_analysis.py         # Prevalence-shift & paired bootstrap statistical tests
│   ├── run_audit_extensions.py          # Dummy baselines, restecg ablation, thresholds & calibration CIs
│   └── generate_report.py               # Verifies all 32 output tables & cohort counts
├── src/
│   ├── data_loader.py                   # UCI-45 hospital loader & audits
│   ├── multi_dataset_loader.py          # UCI-412, UCI-519, ESL SAHeart & CAD harmonization
│   ├── multi_dataset_experiments.py     # Cross-era 5-site LOHO, HF leakage ablation & benchmarks
│   ├── multi_dataset_visualization.py   # Figures 15-19 (PNG + PDF)
│   ├── preprocessing.py                 # ZeroToNanTransformer, imputation & OHE
│   ├── validation.py                    # RepeatedStratifiedKFold & LOHO splitters
│   ├── models.py                        # Dummy, LR, RF, HGB, XGBoost + SMOTENC ImbPipeline
│   ├── training.py                      # UCI-45 within-site, LOHO, imbalance & calibration
│   ├── evaluation.py                    # Metrics, ECE, calibration slope/intercept, bootstrap CIs
│   ├── calibration.py                   # Uncalibrated, sigmoid, isotonic & prior-shift adjustment
│   ├── explainability.py                # SHAP + Spearman rank correlation stability
│   ├── subgroup_analysis.py             # Exploratory age/sex/site evaluation
│   ├── visualization.py                 # Figures 1-14 (PNG + PDF)
│   └── utils.py                         # Logging, seeds & environment capture
├── tests/                               # 22 automated unit, harmonization & leakage tests
├── notebooks/                           # 5 executed Jupyter notebooks (01 to 05)
└── results/                             # 32 CSV/JSON tables, 20 PNG+PDF figure sets & logs
```

---

## References

1. Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). *Heart Disease*. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
2. Alizadeh Sani, Z., et al. (2013). *Z-Alizadeh Sani Dataset*. UCI Machine Learning Repository. https://doi.org/10.24432/C5Q31T
3. Chicco, D., & Jurman, G. (2020). Machine learning can predict survival of patients with heart failure from serum creatinine and ejection fraction alone. *BMC Medical Informatics and Decision Making*, 20, 16.
4. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (SAHeart dataset; Rossouw et al., 1983, *S Afr Med J*).
5. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
6. Van Calster, B., et al. (2019). Calibration: the Achilles heel of predictive analytics. *BMC Medicine*, 17, 230.
