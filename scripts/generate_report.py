"""Verify saved experimental tables and print report-ready summary metrics."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "results" / "tables"


def verify_outputs() -> dict:
    required_tables = [
        "dataset_hospital_summary.csv",
        "missingness_by_hospital.csv",
        "zero_values_by_hospital.csv",
        "duplicate_audit.json",
        "within_hospital_summary.csv",
        "within_hospital_folds.csv",
        "loho_results.csv",
        "loho_summary.csv",
        "imbalance_loho_results.csv",
        "imbalance_within_results.csv",
        "imbalance_distributions.csv",
        "calibration_results.csv",
        "calibration_curves.csv",
        "feature_importance_loho.csv",
        "feature_importance_within.csv",
        "feature_ranking_spearman.csv",
        "subgroup_results.csv",
        "prevalence_shift_calibration_analysis.csv",
        "model_paired_comparisons.csv",
        "multi_cohort_summary.csv",
        "harmonized_5site_loho.csv",
        "cross_era_tehran_calibration.csv",
        "cross_era_reverse_tehran_to_uci45.csv",
        "heart_failure_time_leakage_ablation.csv",
        "multi_dataset_benchmark.csv",
        "multi_dataset_imbalance.csv",
        "multi_dataset_shap.csv",
        "minimal_age_bp_transfer.csv",
        "baseline_comparisons.csv",
        "harmonized_restecg_sensitivity.csv",
        "loho_threshold_sensitivity.csv",
        "calibration_loho_with_cis.csv",
    ]
    missing = [t for t in required_tables if not (TABLES / t).exists()]
    if missing:
        raise FileNotFoundError(f"Missing required result tables: {missing}")

    within = pd.read_csv(TABLES / "within_hospital_summary.csv")
    loho = pd.read_csv(TABLES / "loho_summary.csv")
    cohorts = pd.read_csv(TABLES / "multi_cohort_summary.csv")
    return {
        "tables_verified": len(required_tables),
        "total_cohorts": int(len(cohorts)),
        "total_patients": int(cohorts["n_observations"].sum()),
        "within_best_model": within.sort_values("roc_auc_mean", ascending=False).iloc[0]["model"],
        "loho_best_model": loho.sort_values("roc_auc_mean", ascending=False).iloc[0]["model"],
    }


if __name__ == "__main__":
    summary = verify_outputs()
    print(json.dumps(summary, indent=2))
