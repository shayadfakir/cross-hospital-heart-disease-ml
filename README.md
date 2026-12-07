# Investigating Cross-Hospital Generalization, Calibration, and Explainability of Machine Learning Models for Heart Disease Prediction

*A multi-site evaluation using the UCI Heart Disease dataset.*

---

## Research Overview

Machine learning models for clinical risk prediction often achieve strong accuracy under random cross-validation within a single hospital, yet degrade when deployed to external hospitals with different patient populations, disease prevalence, and measurement practices.

This repository implements a **reproducible, leakage-audited experimental framework** using the official [UCI Heart Disease dataset (ID 45)](https://archive.ics.uci.edu/dataset/45/heart+disease) across its four historical hospital cohorts (**Cleveland**, **Hungarian**, **Switzerland**, and **VA Long Beach**; total `N = 920`) to investigate:

1. **RQ1 — Cross-Hospital Generalization:** How well do models trained on three hospitals generalize to an unseen fourth hospital under Leave-One-Hospital-Out (LOHO) validation compared with within-hospital 5×5 repeated stratified CV?
2. **RQ2 — Probability Calibration:** Do predicted probabilities remain calibrated across hospitals, and do Platt scaling (`sigmoid`) or `isotonic` calibration fitted on training hospitals improve external calibration?
3. **RQ3 — Class Imbalance:** How do `class_weight`, `RandomOverSampler`, and `SMOTENC` (applied leakage-free inside training pipelines) affect within-hospital and cross-hospital performance?
4. **RQ4 — Explainability & Feature Stability:** Are SHAP feature importance rankings consistent across LOHO experiments and within-hospital validation?
5. **RQ5 — Exploratory Subgroup Analysis:** How does LOHO performance vary across age groups (`<50`, `50–59`, `>=60`), sex, and hospital sites?

> **Disclaimer:** This is a methodological research project on a historical 1980s dataset. It does **not** establish clinical validity or readiness for clinical use.

---

## Methodology Overview

```mermaid
flowchart LR
    A["Official UCI Archive<br/>(4 Hospitals, N=920)"] --> B["Schema, Missingness &<br/>Zero-Value Audit"]
    B --> C["Within-Hospital CV<br/>(Cleveland 5x5 Stratified)"]
    B --> D["Leave-One-Hospital-Out<br/>(4 Held-Out Sites)"]
    C --> E["Leakage-Safe Pipeline:<br/>ZeroToNan -> Impute -> Encode/Scale"]
    D --> E
    E --> F["Models: LR, RF, HGB, XGBoost<br/>(Inner CV Tuning on Train Only)"]
    F --> G["Imbalance & Calibration<br/>(Sigmoid / Isotonic on Train Only)"]
    F --> H["SHAP Explainability &<br/>Subgroup Analysis"]
    G --> I["Tables, Figures & REPORT.md"]
    H --> I
```

---

## Dataset Summary (Verified)

| Hospital | Observations | Positive (`num > 0`) | Negative (`num = 0`) | Prevalence |
|---|---:|---:|---:|---:|
| Cleveland | 303 | 139 | 164 | 45.87% |
| Hungarian | 294 | 106 | 188 | 36.05% |
| Switzerland | 123 | 115 | 8 | 93.50% |
| VA Long Beach | 200 | 149 | 51 | 74.50% |
| **Total** | **920** | **509** | **411** | **55.33%** |

- **Missingness & Zero-Value Findings:** `ca` is missing in `1.32%` of Cleveland vs. `95.9%–99.0%` in the other three sites; `thal` is missing in `0.66%` of Cleveland vs. `42.3%–90.5%` elsewhere. `chol = 0` occurs in `100%` of Switzerland (`123/123`) and `24.5%` of VA (`49/200`), and `trestbps = 0` occurs once in VA (`0.5%`); only these physiologically invalid zeros are converted to `NaN` inside the pipeline, preserving legitimate zeros (`oldpeak`, `fbs`, `exang`, `ca`).

---

## Key Results Summary

### Within-Hospital (Cleveland 5×5 CV) vs. Cross-Hospital (LOHO Macro-Average)

| Model | Within-Hospital ROC-AUC (Mean ± SD) | LOHO Macro ROC-AUC (Mean ± SD) | LOHO Macro Brier (Mean ± SD) | LOHO Macro ECE (Mean ± SD) |
|---|---:|---:|---:|---:|
| **Logistic Regression** | **0.916 ± 0.033** | **0.807 ± 0.075** | **0.178 ± 0.018** | 0.185 ± 0.092 |
| **Random Forest** | 0.915 ± 0.037 | 0.803 ± 0.077 | 0.182 ± 0.008 | 0.203 ± 0.093 |
| **HistGradientBoosting** | 0.897 ± 0.037 | 0.794 ± 0.079 | 0.180 ± 0.019 | **0.172 ± 0.106** |
| **XGBoost** | 0.891 ± 0.041 | 0.782 ± 0.088 | 0.188 ± 0.027 | 0.185 ± 0.103 |

- **Generalization gap:** All models drop ~10–11 ROC-AUC points from within-hospital Cleveland CV (`0.891–0.916`) to LOHO (`0.782–0.807`), with steepest drops on VA Long Beach (`0.670–0.734`) and Switzerland (`0.754–0.764`). On pooled LOHO (`N = 920`), Logistic Regression significantly outperforms XGBoost (`ΔROC-AUC = +0.021, p = 0.012`; `ΔBrier = -0.009, p = 0.020`).
- **Calibration & Prevalence Shift:** Extreme prevalence shift (`36.1%` in Hungarian vs. `93.5%` in Switzerland) causes persistent miscalibration across sites (`ECE = 0.280–0.339` on Switzerland) that training-only Platt/isotonic calibration cannot resolve; Bayes prior-odds adjustment (oracle sensitivity bound) reduces Switzerland ECE to `0.013–0.028`.
- **Explainability:** `cp`, `oldpeak`, `exang`, `thalach`, and `sex` are the top SHAP predictors across LOHO (`Spearman ρ = 0.65–0.88` across LOHO sites for LR), while within-hospital Cleveland rankings diverge (`ρ = 0.18` vs. `LOHO_cleveland`) due to `ca`/`thal` missingness in external hospitals.

---

## Key Visualizations

![LOHO Performance Comparison](results/figures/fig06_loho_performance.png)
![Cross-Hospital Variability vs Within-Hospital Benchmark](results/figures/fig14_hospital_variability.png)
![Calibration Curves](results/figures/fig09_calibration_curves_loho.png)

---

## Installation & Reproducibility

### 1. Create Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Run the Complete Pipeline
```powershell
.\.venv\Scripts\python.exe run_all.py
```
*(Pass `--force` to ignore cached stages and rerun all experiments from scratch.)*

### 3. Run Automated Tests & Leakage Audits
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Project Structure

```text
cross-hospital-heart-disease-ml/
├── config.yaml                  # Centralized seeds, features, validation & model config
├── run_all.py                   # Single-command end-to-end pipeline
├── requirements.txt             # Pinned Python 3.13.6 dependencies
├── REPORT.md                    # Full academic research report
├── LIMITATIONS.md               # Detailed threats to validity
├── scripts/
│   ├── download_data.py         # Official UCI download + SHA-256 verification
│   ├── validate_data.py         # Schema, missingness, zero, and duplicate audits
│   └── generate_report.py       # Result table verification
├── src/
│   ├── data_loader.py           # Hospital loading & audit summaries
│   ├── preprocessing.py         # ZeroToNanTransformer, imputation, encoding
│   ├── validation.py            # RepeatedStratifiedKFold & LOHO splitters
│   ├── models.py                # LR, RF, HGB, XGBoost + ImbPipeline (SMOTENC)
│   ├── training.py              # Within-hospital, LOHO, imbalance & calibration runners
│   ├── evaluation.py            # Metrics, ECE, slope/intercept, bootstrap CIs
│   ├── calibration.py           # Uncalibrated, sigmoid, isotonic wrappers
│   ├── explainability.py        # SHAP + Spearman rank stability
│   ├── subgroup_analysis.py     # Exploratory age/sex/site analysis
│   ├── visualization.py         # 15 publication-quality PNG & PDF figures
│   └── utils.py                 # Logging, seeds, environment tracking
├── tests/                       # 15 pytest unit & data-leakage audit tests
├── notebooks/                   # 4 exploratory & analysis notebooks
└── results/                     # Saved tables, figures, predictions, models & logs
```

---

## References

1. Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). *Heart Disease*. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
2. Detrano, R., et al. (1989). International application of a new probability algorithm for the diagnosis of coronary artery disease. *The American Journal of Cardiology*, 64(5), 304–310.
3. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
4. Chawla, N. V., et al. (2002). SMOTE: Synthetic Minority Over-sampling Technique. *JAIR*, 16, 321–357.
5. Van Calster, B., et al. (2019). Calibration: the Achilles heel of predictive analytics. *BMC Medicine*, 17, 230.
