# Changelog

All notable changes to this research project will be documented in this file.

## [2.1.0] - 2026-12-09
### Fixed & Added (Post-Audit Remediation)
- Resolved all critical, major, and minor findings documented in `FINAL_RESEARCH_AUDIT.md`:
  - Added `DummyClassifier` (`most_frequent`, `prior`) baselines (`results/tables/baseline_comparisons.csv`).
  - Added 5-feature (without `restecg`) vs. 6-feature CAD harmonization sensitivity analysis (`results/tables/harmonized_restecg_sensitivity.csv`) and clinical harmonization audit table in `REPORT.md`.
  - Added training-only threshold sensitivity analysis (`0.30–0.70` + OOF Youden/F1, `results/tables/loho_threshold_sensitivity.csv`) and 1,000-bootstrap Brier/ECE 95% CIs (`results/tables/calibration_loho_with_cis.csv`).
  - Standardized UCI-519 endpoint wording to `"All-cause mortality (DEATH_EVENT)"`, reframed patient-level paired bootstrap claims as exploratory across `K = 4` hospitals, restructured `REPORT.md` into Primary / Secondary / Exploratory studies, and fixed `config.yaml`/`environment.json`/`run_summary.json` metadata.

## [2.0.0] - 2026-12-09
### Added
- Expanded project to a **4-dataset, 7-cohort (`N = 1,984`)** cardiovascular evaluation: UCI Heart Disease (`ID 45`, `N=920`), UCI Z-Alizadeh Sani (`ID 412`, Tehran, `N=303`), UCI Heart Failure Clinical Records (`ID 519`, Faisalabad, `N=299`), and Stanford ESL `SAHeart` (Western Cape, `N=462`).
- Implemented harmonized 6-feature cross-era CAD transfer (`1988 US/EU ↔ 2013 Tehran`, `N=1,223`) and 5-site LOHO (`src/multi_dataset_loader.py`, `src/multi_dataset_experiments.py`).
- Added explicit follow-up `time` leakage ablation on UCI-519 Heart Failure, minimal 2-feature sensitivity (`N=1,685`), Figures 15–19 (`src/multi_dataset_visualization.py`), `notebooks/05_multi_dataset_cross_era.ipynb`, and `tests/test_multi_dataset.py` (20/20 tests passing).
- Updated `REPORT.md`, `LIMITATIONS.md`, and `README.md` with complete multi-dataset findings.

## [1.1.0] - 2026-12-07
### Added
- Added Bayes prior-odds prevalence-shift recalibration sensitivity analysis (`prior_shift_recalibrate`) and paired bootstrap model comparison tests (`paired_bootstrap_diff`).
- Executed all notebooks in place and added GitHub Actions CI (`.github/workflows/ci.yml`).

## [1.0.0] - 2026-12-07
### Added
- Completed initial end-to-end UCI-45 cross-hospital pipeline (`run_all.py`), 15 figure sets, 17 tables, `REPORT.md`, `LIMITATIONS.md`, `README.md`, and 15 `pytest` tests.
