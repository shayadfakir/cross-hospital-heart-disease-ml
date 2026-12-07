"""Validate downloaded UCI Heart Disease dataset and export audit tables."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import (
    audit_duplicates,
    compute_hospital_summary,
    compute_missingness_summary,
    compute_zero_value_summary,
    load_all_hospitals,
)
from src.utils import ensure_dir, load_config, save_json


def validate_and_export(config_path: Path | None = None) -> dict:
    cfg = load_config(config_path)
    df = load_all_hospitals(cfg)
    feature_cols = cfg["data"]["continuous_features"] + cfg["data"]["categorical_features"]

    tables_dir = ensure_dir(ROOT / cfg["paths"]["tables_dir"])
    processed_dir = ensure_dir(ROOT / cfg["data"]["processed_dir"])

    hospital_summary = compute_hospital_summary(
        df, target_col=cfg["data"]["target_col"], site_col=cfg["data"]["site_col"]
    )
    missing_summary = compute_missingness_summary(
        df, feature_cols=feature_cols, site_col=cfg["data"]["site_col"]
    )
    zero_summary = compute_zero_value_summary(
        df, feature_cols=feature_cols, site_col=cfg["data"]["site_col"]
    )
    dup_audit = audit_duplicates(
        df, feature_cols=feature_cols, site_col=cfg["data"]["site_col"]
    )

    hospital_summary.to_csv(tables_dir / "dataset_hospital_summary.csv", index=False)
    missing_summary.to_csv(tables_dir / "missingness_by_hospital.csv", index=False)
    zero_summary.to_csv(tables_dir / "zero_values_by_hospital.csv", index=False)
    save_json(dup_audit, tables_dir / "duplicate_audit.json")

    # Save traceable combined dataset (with raw values + binary target + hospital + num)
    df.to_csv(processed_dir / "heart_disease_combined.csv", index=False)

    print("=== Hospital Summary ===")
    print(hospital_summary.to_string(index=False))
    print("\n=== Duplicate Audit ===")
    print(json.dumps(dup_audit, indent=2))
    return {
        "n_rows": int(len(df)),
        "hospitals": hospital_summary.to_dict(orient="records"),
        "duplicate_audit": dup_audit,
    }


if __name__ == "__main__":
    validate_and_export()
