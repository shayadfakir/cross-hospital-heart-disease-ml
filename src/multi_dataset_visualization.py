"""Publication-quality visualizations for multi-dataset & cross-era experiments."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.utils import ensure_dir
from src.visualization import MODEL_LABELS, _save_fig

sns.set_theme(style="whitegrid", context="paper", font_scale=1.08)

COHORT_LABELS = {
    "cleveland": "Cleveland\n(1988, USA)",
    "hungarian": "Hungarian\n(1988, HUN)",
    "switzerland": "Switzerland\n(1988, CHE)",
    "va": "VA Long Beach\n(1988, USA)",
    "tehran_2013": "Tehran\n(2013, IRN)",
    "faisalabad_2020": "Faisalabad\n(2020, PAK)",
    "western_cape_sa": "Western Cape\n(1983, ZAF)",
}


def generate_multi_dataset_figures(
    cohort_summary: pd.DataFrame,
    loho_13feat: pd.DataFrame,
    loho5_6feat: pd.DataFrame,
    tehran_cal: pd.DataFrame,
    hf_ablation: pd.DataFrame,
    multi_bench: pd.DataFrame,
    within_cleveland: pd.DataFrame,
    multi_shap: pd.DataFrame,
    figures_dir: Path,
) -> list[str]:
    """Generate Figures 15-19 in PNG (300 dpi) and PDF."""
    ensure_dir(figures_dir)
    created: list[str] = []

    # Figure 15: Multi-Dataset Cohort Overview (N=1,984 across 7 cohorts)
    cs = cohort_summary.copy()
    cs["label"] = cs["cohort"].map(COHORT_LABELS).fillna(cs["cohort"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    ax1.bar(cs["label"], cs["n_negative"], label="Negative (0)", color="#4c9f70")
    ax1.bar(cs["label"], cs["n_positive"], bottom=cs["n_negative"], label="Positive (1)", color="#d95f02")
    ax1.set_title("Cohort Sample Sizes (Total N = 1,984)")
    ax1.set_ylabel("Patients")
    ax1.tick_params(axis="x", rotation=25, labelsize=8.5)
    ax1.legend(fontsize=8.5)

    bars = ax2.bar(cs["label"], cs["prevalence_pct"], color="#2b5c8f", edgecolor="black")
    ax2.set_ylim(0, 108)
    ax2.set_title("Target Prevalence (%) Across 7 Cohorts")
    ax2.set_ylabel("Positive Outcome (%)")
    ax2.tick_params(axis="x", rotation=25, labelsize=8.5)
    for b in bars:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", fontsize=8)
    fig.suptitle("Figure 15: Multi-Dataset Cardiovascular Cohort Overview (4 Countries/Regions)", y=1.02, fontsize=12.5)
    _save_fig(fig, figures_dir, "fig15_multi_dataset_overview")
    created.append("fig15_multi_dataset_overview")

    # Figure 16: Cross-Era & 5-Site Harmonized LOHO vs 13-Feature LOHO + Tehran Calibration
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    h5 = loho5_6feat[loho5_6feat["model"] == "logistic_regression"].copy()
    h5["schema"] = "6-Feature Harmonized (N=1,223)"
    h13 = loho_13feat[loho_13feat["model"] == "logistic_regression"].copy()
    h13["schema"] = "13-Feature UCI-45 (N=920)"
    comp_loho = pd.concat(
        [
            h13[["held_out_hospital", "roc_auc", "schema"]],
            h5[["held_out_hospital", "roc_auc", "schema"]],
        ],
        ignore_index=True,
    )
    sns.barplot(data=comp_loho, x="held_out_hospital", y="roc_auc", hue="schema", ax=ax1, palette=["#3182bd", "#fd8d3c"])
    ax1.set_ylim(0.5, 1.0)
    ax1.set_title("5-Site Harmonized vs. 13-Feature LOHO (LR)")
    ax1.set_xlabel("Held-Out Hospital")
    ax1.set_ylabel("ROC-AUC")
    ax1.tick_params(axis="x", rotation=18)
    ax1.legend(fontsize=8)

    if not tehran_cal.empty:
        tc = tehran_cal.copy()
        tc["model_label"] = tc["model"].map(MODEL_LABELS).fillna(tc["model"])
        sns.barplot(data=tc, x="model_label", y="ece", hue="calibration_method", ax=ax2)
        ax2.set_title("1988 US/EU -> 2013 Tehran: Calibration (ECE)")
        ax2.set_xlabel("Model")
        ax2.set_ylabel("Expected Calibration Error (Lower = Better)")
        ax2.tick_params(axis="x", rotation=18)
        ax2.legend(fontsize=7.8, title="Calibration")
    fig.suptitle("Figure 16: Cross-Era Harmonization Trade-Off & Tehran External Calibration", y=1.02, fontsize=12.5)
    _save_fig(fig, figures_dir, "fig16_cross_era_tehran_transfer")
    created.append("fig16_cross_era_tehran_transfer")

    # Figure 17: Heart Failure Follow-Up Time Leakage Ablation
    hf = hf_ablation[hf_ablation["imbalance_strategy"] == "none"].copy()
    hf["model_label"] = hf["model"].map(MODEL_LABELS).fillna(hf["model"])
    hf["protocol"] = hf["dataset"].map(
        {
            "UCI_519_HeartFailure_NoTime_11feat": "Strict Clinical Baseline (No 'time')",
            "UCI_519_HeartFailure_WithTimeLeak_12feat": "With Follow-Up 'time' (Leaked)",
        }
    )
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sns.barplot(data=hf, x="model_label", y="roc_auc_mean", hue="protocol", ax=ax, palette=["#2b8cbe", "#de2d26"])
    ax.set_ylim(0.5, 1.02)
    ax.set_title("Figure 17: Follow-Up Time Leakage Audit on UCI-519 Heart Failure (5x5 CV)")
    ax.set_xlabel("Model")
    ax.set_ylabel("ROC-AUC (Mean across 25 folds)")
    ax.legend(fontsize=9)
    _save_fig(fig, figures_dir, "fig17_heart_failure_leakage_ablation")
    created.append("fig17_heart_failure_leakage_ablation")

    # Figure 18: Multi-Dataset Within-Cohort Benchmark Comparison (All 4 Official Datasets)
    wc = within_cleveland.copy()
    wc["dataset"] = "UCI_45_Cleveland_13feat"
    comb_b = pd.concat(
        [
            wc[["dataset", "model", "roc_auc_mean", "brier_score_mean"]],
            multi_bench[["dataset", "model", "roc_auc_mean", "brier_score_mean"]],
        ],
        ignore_index=True,
    )
    comb_b["model_label"] = comb_b["model"].map(MODEL_LABELS).fillna(comb_b["model"])
    ds_map = {
        "UCI_45_Cleveland_13feat": "UCI-45 Cleveland\n(n=303, 13 feat)",
        "UCI_412_ZAlizadehSani_55feat": "UCI-412 Tehran\n(n=303, 55 feat)",
        "UCI_519_HeartFailure_NoTime_11feat": "UCI-519 Heart Failure\n(n=299, 11 feat)",
        "ESL_SAHeart_9feat": "ESL SAHeart\n(n=462, 9 feat)",
    }
    comb_b["ds_label"] = comb_b["dataset"].map(ds_map).fillna(comb_b["dataset"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    sns.barplot(data=comb_b, x="ds_label", y="roc_auc_mean", hue="model_label", ax=ax1)
    ax1.set_ylim(0.5, 1.02)
    ax1.set_title("Discrimination (5x5 CV ROC-AUC)")
    ax1.set_xlabel("")
    ax1.set_ylabel("ROC-AUC (Mean)")
    ax1.tick_params(axis="x", rotation=15, labelsize=8.5)
    ax1.legend(fontsize=8, title="Model")

    sns.barplot(data=comb_b, x="ds_label", y="brier_score_mean", hue="model_label", ax=ax2)
    ax2.set_title("Probability Error (5x5 CV Brier Score)")
    ax2.set_xlabel("")
    ax2.set_ylabel("Brier Score (Lower = Better)")
    ax2.tick_params(axis="x", rotation=15, labelsize=8.5)
    ax2.legend(fontsize=8, title="Model")
    fig.suptitle("Figure 18: Multi-Dataset Benchmark Across 4 Cardiovascular Cohorts", y=1.02, fontsize=12.5)
    _save_fig(fig, figures_dir, "fig18_multi_dataset_benchmark_comparison")
    created.append("fig18_multi_dataset_benchmark_comparison")

    # Figure 19: Top SHAP Features Across External Datasets (Logistic Regression)
    ds_order = [
        ("UCI_412_ZAlizadehSani_55feat", "Tehran CAD (55 feat)"),
        ("UCI_519_HeartFailure_NoTime_11feat", "Heart Failure (11 feat)"),
        ("ESL_SAHeart_9feat", "SAHeart CHD (9 feat)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    for ax, (ds_key, title) in zip(axes, ds_order):
        sub = multi_shap[(multi_shap["dataset"] == ds_key) & (multi_shap["model"] == "logistic_regression")].head(8)
        sub = sub.sort_values("mean_abs_shap", ascending=True)
        ax.barh(sub["feature"], sub["mean_abs_shap"], color="#3b75af")
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Mean |SHAP|")
    fig.suptitle("Figure 19: Top Predictive Features (SHAP) Across External Datasets (Logistic Regression)", y=1.03, fontsize=12.5)
    _save_fig(fig, figures_dir, "fig19_multi_dataset_shap_top_features")
    created.append("fig19_multi_dataset_shap_top_features")

    return created
