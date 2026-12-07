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
    ]
    missing = [t for t in required_tables if not (TABLES / t).exists()]
    if missing:
        raise FileNotFoundError(f"Missing required result tables: {missing}")

    within = pd.read_csv(TABLES / "within_hospital_summary.csv")
    loho = pd.read_csv(TABLES / "loho_summary.csv")
    return {
        "tables_verified": len(required_tables),
        "within_best_model": within.sort_values("roc_auc_mean", ascending=False).iloc[0]["model"],
        "loho_best_model": loho.sort_values("roc_auc_mean", ascending=False).iloc[0]["model"],
    }


if __name__ == "__main__":
    summary = verify_outputs()
    print(json.dumps(summary, indent=2))
