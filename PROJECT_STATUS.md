# Project Status

**Project:** Investigating Cross-Hospital Generalization, Calibration, and Explainability of Machine Learning Models for Heart Disease Prediction  
**Repository:** `cross-hospital-heart-disease-ml`

## Phase Checklist

- [x] Phase 0: Workspace inspection & repository initialization
- [x] Phase 1: Multi-dataset download & SHA-256 verification (UCI-45, UCI-412, UCI-519, ESL SAHeart; `N = 1,984`)
- [x] Phase 2: Exploratory data analysis, missingness & zero-value audit
- [x] Phase 3: UCI-45 within-hospital CV, 4-site LOHO, imbalance (`SMOTENC`), calibration & Bayes prior-shift sensitivity
- [x] Phase 4: Cross-era harmonized 5-site LOHO (`N=1,223`), Z-Alizadeh Sani 55-feat benchmark, Heart Failure `time`-leakage ablation & SAHeart benchmark
- [x] Phase 5: Automated tests & leakage audit (`22/22` tests passing)
- [x] Phase 6: Publication-quality figures (`20` PNG+PDF sets), `32` result tables, `5` executed notebooks, `REPORT.md`, `LIMITATIONS.md`, `README.md`, `FINAL_RESEARCH_AUDIT.md`
- [x] Phase 7: End-to-end verification, post-audit remediation, GitHub Actions CI, and GitHub push
