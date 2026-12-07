"""Official UCI Heart Disease data loading, schema validation, and missingness/zero audits."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils import PROJECT_ROOT, load_config


def load_hospital_file(
    file_path: Path,
    hospital_name: str,
    columns: list[str],
) -> pd.DataFrame:
    """Load a single UCI processed.<hospital>.data file with strict schema checks."""
    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing raw hospital file: {file_path}. Run scripts/download_data.py first."
        )

    df = pd.read_csv(
        file_path,
        header=None,
        names=columns,
        na_values=["?", "NA", ""],
        skipinitialspace=True,
    )

    if df.shape[1] != len(columns):
        raise ValueError(
            f"Expected {len(columns)} columns in {file_path}, found {df.shape[1]}"
        )

    for col in columns:
        df[col] = pd.to_numeric(df[col], errors="raise")

    df["hospital"] = hospital_name
    return df


def load_all_hospitals(config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Load all four UCI Heart Disease hospital datasets into one traceable DataFrame."""
    cfg = config or load_config()
    raw_dir = PROJECT_ROOT / cfg["data"]["raw_dir"]
    columns = cfg["data"]["columns"]
    hospital_files = cfg["data"]["hospital_files"]

    frames: list[pd.DataFrame] = []
    for hospital_name, filename in hospital_files.items():
        fpath = raw_dir / filename
        hdf = load_hospital_file(fpath, hospital_name, columns)
        frames.append(hdf)

    combined = pd.concat(frames, ignore_index=True)

    # Preserve original 'num' and add binary target: 0 (no disease) vs 1 (num > 0)
    if combined["num"].isna().any():
        raise ValueError("Target column 'num' contains missing values.")
    combined["num"] = combined["num"].astype(int)
    combined[cfg["data"]["target_col"]] = (combined["num"] > 0).astype(int)
    combined["record_id"] = [
        f"{row.hospital}_{idx}" for idx, row in combined.iterrows()
    ]
    return combined


def compute_missingness_summary(
    df: pd.DataFrame,
    feature_cols: list[str],
    site_col: str = "hospital",
) -> pd.DataFrame:
    """Compute missing value counts and percentages per feature and hospital."""
    rows: list[dict[str, Any]] = []
    sites = list(df[site_col].unique()) + ["ALL"]
    for site in sites:
        sub = df if site == "ALL" else df[df[site_col] == site]
        n = len(sub)
        for col in feature_cols:
            n_miss = int(sub[col].isna().sum())
            pct_miss = (100.0 * n_miss / n) if n > 0 else 0.0
            rows.append(
                {
                    "hospital": site,
                    "feature": col,
                    "n_total": n,
                    "n_missing": n_miss,
                    "pct_missing": round(pct_miss, 2),
                }
            )
    return pd.DataFrame(rows)


def compute_zero_value_summary(
    df: pd.DataFrame,
    feature_cols: list[str],
    site_col: str = "hospital",
) -> pd.DataFrame:
    """Inspect zero-value frequencies by feature and hospital before any zero->NaN rules."""
    rows: list[dict[str, Any]] = []
    sites = list(df[site_col].unique()) + ["ALL"]
    for site in sites:
        sub = df if site == "ALL" else df[df[site_col] == site]
        n = len(sub)
        for col in feature_cols:
            valid = sub[col].dropna()
            n_zero = int((valid == 0).sum())
            pct_zero = (100.0 * n_zero / n) if n > 0 else 0.0
            rows.append(
                {
                    "hospital": site,
                    "feature": col,
                    "n_total": n,
                    "n_non_missing": int(len(valid)),
                    "n_zero": n_zero,
                    "pct_zero_of_total": round(pct_zero, 2),
                }
            )
    return pd.DataFrame(rows)


def compute_hospital_summary(
    df: pd.DataFrame,
    target_col: str = "target",
    site_col: str = "hospital",
) -> pd.DataFrame:
    """Summarize sample size, positive/negative counts, and prevalence per hospital."""
    rows: list[dict[str, Any]] = []
    for site in list(df[site_col].unique()) + ["ALL"]:
        sub = df if site == "ALL" else df[df[site_col] == site]
        n = len(sub)
        n_pos = int((sub[target_col] == 1).sum())
        n_neg = int((sub[target_col] == 0).sum())
        prev = (100.0 * n_pos / n) if n > 0 else 0.0
        rows.append(
            {
                "hospital": site,
                "n_observations": n,
                "n_positive": n_pos,
                "n_negative": n_neg,
                "prevalence_pct": round(prev, 2),
            }
        )
    return pd.DataFrame(rows)


def audit_duplicates(
    df: pd.DataFrame,
    feature_cols: list[str],
    site_col: str = "hospital",
) -> dict[str, Any]:
    """Check for exact duplicate feature rows within and across hospitals."""
    within_dups: dict[str, int] = {}
    for site, sub in df.groupby(site_col):
        within_dups[str(site)] = int(sub.duplicated(subset=feature_cols, keep=False).sum())

    # Cross-hospital duplicates: rows sharing identical feature vectors across >=2 hospitals
    grouped = df.groupby(feature_cols, dropna=False)[site_col].nunique()
    cross_hospital_groups = int((grouped > 1).sum())

    return {
        "within_hospital_duplicate_rows": within_dups,
        "cross_hospital_identical_feature_groups": cross_hospital_groups,
        "total_exact_feature_duplicates": int(
            df.duplicated(subset=feature_cols, keep=False).sum()
        ),
    }
