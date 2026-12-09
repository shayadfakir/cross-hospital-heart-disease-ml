"""Tests for multi-dataset loading, feature harmonization, and time-leakage prevention."""

from __future__ import annotations

import pytest

from src.data_loader import load_all_hospitals
from src.multi_dataset_loader import (
    HEART_FAILURE_CAT,
    HEART_FAILURE_CONT,
    SA_HEART_CAT,
    SA_HEART_CONT,
    build_minimal_age_bp_cohort,
    harmonize_uci_and_tehran,
    load_heart_failure,
    load_sa_heart,
    load_z_alizadeh_sani,
)
from src.utils import PROJECT_ROOT, load_config


def _external_files_present() -> bool:
    cfg = load_config()
    raw_dir = PROJECT_ROOT / cfg["data"]["raw_dir"]
    return all(
        (raw_dir / v["filename"]).exists()
        for v in cfg["data"]["external_datasets"].values()
    )


def test_heart_failure_baseline_excludes_followup_time() -> None:
    assert "time" not in HEART_FAILURE_CONT
    assert "time" not in HEART_FAILURE_CAT
    assert "DEATH_EVENT" not in HEART_FAILURE_CONT + HEART_FAILURE_CAT


def test_sa_heart_excludes_id_and_target() -> None:
    assert "row.names" not in SA_HEART_CONT + SA_HEART_CAT
    assert "chd" not in SA_HEART_CONT + SA_HEART_CAT


def test_external_datasets_and_harmonization_when_present() -> None:
    if not _external_files_present():
        pytest.skip("External datasets not downloaded yet.")

    cfg = load_config()
    df45 = load_all_hospitals(cfg)
    df_teh = load_z_alizadeh_sani(cfg)
    df_hf = load_heart_failure(cfg)
    df_sa = load_sa_heart(cfg)

    assert len(df_teh) == 303
    assert set(df_teh["Sex"].unique()) == {"Male", "Female"}
    assert set(df_teh["target"].unique()) == {0, 1}

    assert len(df_hf) == 299
    assert set(df_hf["target"].unique()) == {0, 1}

    assert len(df_sa) == 462
    assert "row.names" not in df_sa.columns
    assert set(df_sa["target"].unique()) == {0, 1}

    harm = harmonize_uci_and_tehran(df45, df_teh)
    assert len(harm) == 1223
    assert set(harm["hospital"].unique()) == {
        "cleveland",
        "hungarian",
        "switzerland",
        "va",
        "tehran_2013",
    }
    assert set(harm["cp"].dropna().unique()).issubset({1.0, 2.0, 3.0, 4.0})
    assert set(harm["restecg"].dropna().unique()).issubset({0.0, 1.0, 2.0})
    assert set(harm["sex"].dropna().unique()).issubset({0.0, 1.0})
    assert set(harm["fbs"].dropna().unique()).issubset({0.0, 1.0})

    df_min = build_minimal_age_bp_cohort(df45, df_teh, df_sa)
    assert len(df_min) == 1685


def test_5feat_without_restecg_schema_valid() -> None:
    from src.multi_dataset_loader import HARMONIZED_CAD_CAT, HARMONIZED_CAD_CONT

    cats_no_ecg = [c for c in HARMONIZED_CAD_CAT if c != "restecg"]
    assert HARMONIZED_CAD_CONT == ["age", "trestbps"]
    assert cats_no_ecg == ["sex", "cp", "fbs"]
