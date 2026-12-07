"""Tests for data loading, schema validation, target conversion, and hospital preservation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_loader import (
    audit_duplicates,
    compute_hospital_summary,
    compute_missingness_summary,
    compute_zero_value_summary,
    load_all_hospitals,
)
from src.utils import PROJECT_ROOT, load_config


def test_config_features_no_overlap_with_forbidden() -> None:
    cfg = load_config()
    feats = set(cfg["data"]["continuous_features"]) | set(cfg["data"]["categorical_features"])
    assert "num" not in feats
    assert "target" not in feats
    assert "hospital" not in feats
    assert len(feats) == 13


def test_load_all_hospitals_when_present() -> None:
    cfg = load_config()
    raw_dir = PROJECT_ROOT / cfg["data"]["raw_dir"]
    if not all((raw_dir / f).exists() for f in cfg["data"]["hospital_files"].values()):
        pytest.skip("Raw UCI files not downloaded yet.")

    df = load_all_hospitals(cfg)
    assert set(df["hospital"].unique()) == {"cleveland", "hungarian", "switzerland", "va"}
    assert "num" in df.columns
    assert "target" in df.columns
    assert set(df["target"].unique()).issubset({0, 1})
    assert ((df["num"] > 0).astype(int) == df["target"]).all()
    assert len(df) > 900


def test_missingness_and_zero_summaries() -> None:
    df = pd.DataFrame(
        {
            "age": [50.0, np.nan, 60.0],
            "chol": [200.0, 0.0, 220.0],
            "fbs": [0.0, 1.0, 0.0],
            "hospital": ["cleveland", "hungarian", "hungarian"],
            "target": [0, 1, 0],
        }
    )
    miss = compute_missingness_summary(df, ["age", "chol", "fbs"])
    assert int(miss[(miss["hospital"] == "hungarian") & (miss["feature"] == "age")]["n_missing"].iloc[0]) == 1

    zeros = compute_zero_value_summary(df, ["chol", "fbs"])
    assert int(zeros[(zeros["hospital"] == "hungarian") & (zeros["feature"] == "chol")]["n_zero"].iloc[0]) == 1
    assert int(zeros[(zeros["hospital"] == "ALL") & (zeros["feature"] == "fbs")]["n_zero"].iloc[0]) == 2

    hs = compute_hospital_summary(df)
    assert int(hs[hs["hospital"] == "ALL"]["n_observations"].iloc[0]) == 3

    dups = audit_duplicates(df, ["age", "chol", "fbs"])
    assert dups["total_exact_feature_duplicates"] == 0
