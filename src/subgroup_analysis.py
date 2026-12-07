"""Exploratory subgroup analysis by age group, sex, and hospital site."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.evaluation import compute_classification_metrics


def run_subgroup_analysis(
    loho_preds: pd.DataFrame,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Compute exploratory subgroup metrics on LOHO predictions.

    Marks subgroups with sample size < min_subgroup_n or single-class outcomes as
    exploratory / statistically unstable.
    """
    threshold = float(cfg["evaluation"]["default_threshold"])
    n_bins = int(cfg["calibration"]["n_bins"])
    age_bins = cfg["subgroup"]["age_bins"]
    age_labels = cfg["subgroup"]["age_labels"]
    min_n = int(cfg["subgroup"]["min_subgroup_n"])

    df = loho_preds.copy()
    df["age_group"] = pd.cut(
        df["age"], bins=age_bins, labels=age_labels, right=False
    ).astype(str)
    df["sex_label"] = df["sex"].map({1.0: "Male (1)", 0.0: "Female (0)"}).fillna("Unknown")

    rows: list[dict[str, Any]] = []

    # 1. Pooled LOHO predictions by age_group and sex_label
    for subgroup_col in ["age_group", "sex_label"]:
        for (model_name, sg_val), grp in df.groupby(["model", subgroup_col]):
            m = compute_classification_metrics(
                grp["y_true"].to_numpy(),
                grp["y_prob"].to_numpy(),
                threshold=threshold,
                n_bins=n_bins,
            )
            stability = (
                "Exploratory (small sample)"
                if m["n_samples"] < min_n or m["n_positive"] < 5 or m["n_negative"] < 5
                else "Exploratory"
            )
            m.update(
                {
                    "scope": "pooled_loho",
                    "subgroup_type": subgroup_col,
                    "subgroup": sg_val,
                    "model": model_name,
                    "stability_flag": stability,
                }
            )
            rows.append(m)

    # 2. Site-stratified subgroup analysis (hospital x age_group, hospital x sex_label)
    for subgroup_col in ["age_group", "sex_label"]:
        for (model_name, hosp, sg_val), grp in df.groupby(
            ["model", "held_out_hospital", subgroup_col]
        ):
            m = compute_classification_metrics(
                grp["y_true"].to_numpy(),
                grp["y_prob"].to_numpy(),
                threshold=threshold,
                n_bins=n_bins,
            )
            stability = (
                "Statistically unstable (n < min_subgroup_n or <5 events)"
                if m["n_samples"] < min_n or m["n_positive"] < 5 or m["n_negative"] < 5
                else "Exploratory"
            )
            m.update(
                {
                    "scope": f"hospital_{hosp}",
                    "subgroup_type": subgroup_col,
                    "subgroup": sg_val,
                    "model": model_name,
                    "stability_flag": stability,
                }
            )
            rows.append(m)

    return pd.DataFrame(rows)
