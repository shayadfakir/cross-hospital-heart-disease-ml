"""Loaders and clinical feature harmonization across multiple cardiovascular datasets."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.utils import PROJECT_ROOT, load_config


Z_ALIZADEH_CONT = [
    "Age",
    "Weight",
    "Length",
    "BMI",
    "BP",
    "PR",
    "FBS",
    "CR",
    "TG",
    "LDL",
    "HDL",
    "BUN",
    "ESR",
    "HB",
    "K",
    "Na",
    "WBC",
    "Lymph",
    "Neut",
    "PLT",
    "EF-TTE",
]

Z_ALIZADEH_CAT = [
    "Sex",
    "DM",
    "HTN",
    "Current Smoker",
    "EX-Smoker",
    "FH",
    "Obesity",
    "CRF",
    "CVA",
    "Airway disease",
    "Thyroid Disease",
    "CHF",
    "DLP",
    "Edema",
    "Weak Peripheral Pulse",
    "Lung rales",
    "Systolic Murmur",
    "Diastolic Murmur",
    "Typical Chest Pain",
    "Dyspnea",
    "Function Class",
    "Atypical",
    "Nonanginal",
    "Exertional CP",
    "LowTH Ang",
    "Q Wave",
    "St Elevation",
    "St Depression",
    "Tinversion",
    "LVH",
    "Poor R Progression",
    "BBB",
    "Region RWMA",
    "VHD",
]

HEART_FAILURE_CONT = [
    "age",
    "creatinine_phosphokinase",
    "ejection_fraction",
    "platelets",
    "serum_creatinine",
    "serum_sodium",
]

HEART_FAILURE_CAT = [
    "anaemia",
    "diabetes",
    "high_blood_pressure",
    "sex",
    "smoking",
]

SA_HEART_CONT = [
    "sbp",
    "tobacco",
    "ldl",
    "adiposity",
    "typea",
    "obesity",
    "alcohol",
    "age",
]

SA_HEART_CAT = ["famhist"]

HARMONIZED_CAD_CONT = ["age", "trestbps"]
HARMONIZED_CAD_CAT = ["sex", "cp", "fbs", "restecg"]


def load_z_alizadeh_sani(config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Load UCI ID 412 Z-Alizadeh Sani CAD dataset (Tehran, 2013, N=303)."""
    cfg = config or load_config()
    raw_dir = PROJECT_ROOT / cfg["data"]["raw_dir"]
    fname = cfg["data"]["external_datasets"]["z_alizadeh_sani"]["filename"]
    path = raw_dir / fname
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run scripts/download_data.py first.")

    df = pd.read_excel(path)
    # Normalize known string quirks ('Fmale' -> 'Female') while keeping categorical integrity
    df["Sex"] = df["Sex"].replace({"Fmale": "Female"}).astype(str)

    # Encode string categorical columns deterministically to numeric codes for SMOTENC compatibility
    yn_cols = [
        "Obesity",
        "CRF",
        "CVA",
        "Airway disease",
        "Thyroid Disease",
        "CHF",
        "DLP",
        "Weak Peripheral Pulse",
        "Lung rales",
        "Systolic Murmur",
        "Diastolic Murmur",
        "Dyspnea",
        "Atypical",
        "Nonanginal",
        "Exertional CP",
        "LowTH Ang",
        "LVH",
        "Poor R Progression",
    ]
    for col in yn_cols:
        df[col] = df[col].map({"N": 0, "Y": 1}).astype(float)

    df["Sex_code"] = df["Sex"].map({"Female": 0.0, "Male": 1.0}).astype(float)
    df["BBB_code"] = df["BBB"].map({"N": 0.0, "LBBB": 1.0, "RBBB": 2.0}).astype(float)
    df["VHD_code"] = df["VHD"].map({"N": 0.0, "mild": 1.0, "Moderate": 2.0, "Severe": 3.0}).astype(float)

    df["target"] = (df["Cath"] == "Cad").astype(int)
    df["hospital"] = "tehran_2013"
    df["record_id"] = [f"tehran_{i}" for i in range(len(df))]
    return df


def get_z_alizadeh_model_columns() -> tuple[list[str], list[str]]:
    """Return numeric-coded continuous and categorical feature lists for Z-Alizadeh Sani."""
    cat_mapped = []
    for c in Z_ALIZADEH_CAT:
        if c == "Sex":
            cat_mapped.append("Sex_code")
        elif c == "BBB":
            cat_mapped.append("BBB_code")
        elif c == "VHD":
            cat_mapped.append("VHD_code")
        else:
            cat_mapped.append(c)
    return list(Z_ALIZADEH_CONT), cat_mapped


def load_heart_failure(config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Load UCI ID 519 Heart Failure Clinical Records (Faisalabad, Pakistan, N=299)."""
    cfg = config or load_config()
    raw_dir = PROJECT_ROOT / cfg["data"]["raw_dir"]
    fname = cfg["data"]["external_datasets"]["heart_failure"]["filename"]
    path = raw_dir / fname
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run scripts/download_data.py first.")

    df = pd.read_csv(path)
    df["target"] = df["DEATH_EVENT"].astype(int)
    df["hospital"] = "faisalabad_2020"
    df["record_id"] = [f"hf_{i}" for i in range(len(df))]
    return df


def load_sa_heart(config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Load Stanford ESL South African Coronary Heart Disease dataset (N=462)."""
    cfg = config or load_config()
    raw_dir = PROJECT_ROOT / cfg["data"]["raw_dir"]
    fname = cfg["data"]["external_datasets"]["sa_heart"]["filename"]
    path = raw_dir / fname
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run scripts/download_data.py first.")

    df = pd.read_csv(path)
    if "row.names" in df.columns:
        df = df.drop(columns=["row.names"])
    df["famhist"] = df["famhist"].map({"Absent": 0.0, "Present": 1.0}).astype(float)
    df["target"] = df["chd"].astype(int)
    df["hospital"] = "western_cape_sa"
    df["record_id"] = [f"sa_{i}" for i in range(len(df))]
    return df


def harmonize_uci_and_tehran(
    df_uci45: pd.DataFrame,
    df_tehran_raw: pd.DataFrame,
) -> pd.DataFrame:
    """Harmonize UCI ID 45 (4 hospitals, N=920) and UCI ID 412 Tehran (N=303)
    onto the shared 6-feature angiographic CAD schema:
      continuous: age, trestbps
      categorical: sex, cp, fbs, restecg
    """
    uci_sub = df_uci45[
        ["record_id", "hospital", "age", "trestbps", "sex", "cp", "fbs", "restecg", "target"]
    ].copy()
    uci_sub["era"] = "1988_us_eu"
    uci_sub["dataset_source"] = "uci_45"

    # Harmonize Z-Alizadeh Sani columns to exact UCI-45 definitions
    cp_arr = np.where(
        df_tehran_raw["Typical Chest Pain"] == 1,
        1.0,
        np.where(
            df_tehran_raw["Atypical"] == 1.0,
            2.0,
            np.where(df_tehran_raw["Nonanginal"] == 1.0, 3.0, 4.0),
        ),
    )

    ecg_arr = np.where(
        df_tehran_raw["LVH"] == 1.0,
        2.0,
        np.where(
            (df_tehran_raw["St Elevation"] == 1)
            | (df_tehran_raw["St Depression"] == 1)
            | (df_tehran_raw["Tinversion"] == 1),
            1.0,
            0.0,
        ),
    )

    teh_sub = pd.DataFrame(
        {
            "record_id": df_tehran_raw["record_id"],
            "hospital": df_tehran_raw["hospital"],
            "age": df_tehran_raw["Age"].astype(float),
            "trestbps": df_tehran_raw["BP"].astype(float),
            "sex": df_tehran_raw["Sex_code"].astype(float),
            "cp": cp_arr.astype(float),
            "fbs": (df_tehran_raw["FBS"] > 120).astype(float),
            "restecg": ecg_arr.astype(float),
            "target": df_tehran_raw["target"].astype(int),
            "era": "2013_iran",
            "dataset_source": "uci_412",
        }
    )

    return pd.concat([uci_sub, teh_sub], ignore_index=True)


def build_minimal_age_bp_cohort(
    df_uci45: pd.DataFrame,
    df_tehran_raw: pd.DataFrame,
    df_sa: pd.DataFrame,
) -> pd.DataFrame:
    """Build 3-dataset (N=1,685) cohort with minimal shared predictors (age, trestbps/sbp)."""
    u = df_uci45[["record_id", "hospital", "age", "trestbps", "target"]].copy()
    u["dataset"] = "UCI_45_HeartDisease"

    t = pd.DataFrame(
        {
            "record_id": df_tehran_raw["record_id"],
            "hospital": df_tehran_raw["hospital"],
            "age": df_tehran_raw["Age"].astype(float),
            "trestbps": df_tehran_raw["BP"].astype(float),
            "target": df_tehran_raw["target"].astype(int),
            "dataset": "UCI_412_ZAlizadehSani",
        }
    )

    s = pd.DataFrame(
        {
            "record_id": df_sa["record_id"],
            "hospital": df_sa["hospital"],
            "age": df_sa["age"].astype(float),
            "trestbps": df_sa["sbp"].astype(float),
            "target": df_sa["target"].astype(int),
            "dataset": "ESL_SAHeart",
        }
    )
    return pd.concat([u, t, s], ignore_index=True)


def summarize_all_cohorts(
    df_uci45: pd.DataFrame,
    df_tehran_raw: pd.DataFrame,
    df_hf: pd.DataFrame,
    df_sa: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize all 7 cohorts across the 4 official cardiovascular datasets."""
    cohort_specs = [
        ("UCI_45_HeartDisease", "cleveland", "1988 (USA)", "Angiographic CAD (num>0)", 13, df_uci45[df_uci45["hospital"] == "cleveland"]),
        ("UCI_45_HeartDisease", "hungarian", "1988 (Hungary)", "Angiographic CAD (num>0)", 13, df_uci45[df_uci45["hospital"] == "hungarian"]),
        ("UCI_45_HeartDisease", "switzerland", "1988 (Switzerland)", "Angiographic CAD (num>0)", 13, df_uci45[df_uci45["hospital"] == "switzerland"]),
        ("UCI_45_HeartDisease", "va", "1988 (USA VA)", "Angiographic CAD (num>0)", 13, df_uci45[df_uci45["hospital"] == "va"]),
        ("UCI_412_ZAlizadehSani", "tehran_2013", "2013 (Iran)", "Angiographic CAD (Cath=Cad)", 55, df_tehran_raw),
        ("UCI_519_HeartFailure", "faisalabad_2020", "2020 (Pakistan)", "All-cause mortality (DEATH_EVENT)", 11, df_hf),
        ("ESL_SAHeart", "western_cape_sa", "1983 (South Africa)", "Coronary Heart Disease (chd)", 9, df_sa),
    ]
    rows = []
    for ds, hosp, ctx, ep, n_feat, sub in cohort_specs:
        n = int(len(sub))
        pos = int((sub["target"] == 1).sum())
        neg = int((sub["target"] == 0).sum())
        rows.append(
            {
                "dataset": ds,
                "cohort": hosp,
                "context": ctx,
                "endpoint": ep,
                "n_features": n_feat,
                "n_observations": n,
                "n_positive": pos,
                "n_negative": neg,
                "prevalence_pct": round(100.0 * pos / n, 2),
            }
        )
    return pd.DataFrame(rows)
