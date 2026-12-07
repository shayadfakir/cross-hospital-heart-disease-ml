# Changelog

All notable changes to this research project will be documented in this file.

## [1.0.0] - 2026-12-07
### Added
- Completed end-to-end reproducible pipeline (`run_all.py`) across all 4 UCI Heart Disease hospital cohorts (`N=920`).
- Executed Within-Hospital 5×5 CV (Cleveland), Leave-One-Hospital-Out (LOHO), Class Imbalance (`none`, `class_weight`, `random_oversampling`, `smotenc`), Calibration (`uncalibrated`, `sigmoid`, `isotonic`), SHAP Explainability + Spearman stability, and Exploratory Subgroup Analysis.
- Generated 15 publication-quality figure sets (PNG + PDF), 17 result tables, `REPORT.md`, `LIMITATIONS.md`, `README.md`, and 4 Jupyter notebooks.
- Verified 15/15 automated unit and data-leakage audit tests with `pytest`.

## [0.1.0] - 2026-12-06
### Added
- Initialized `cross-hospital-heart-disease-ml` Git repository and project structure.
- Added `.gitignore`, `LICENSE`, `config.yaml`, `scripts/download_data.py`, and `scripts/validate_data.py`.
