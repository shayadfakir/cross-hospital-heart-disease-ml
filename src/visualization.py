"""Publication-quality figure generation from saved experimental results."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve

from src.calibration import compute_calibration_curve_points
from src.utils import ensure_dir

sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)

MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "hist_gradient_boosting": "HistGradientBoosting",
    "xgboost": "XGBoost",
}

HOSPITAL_LABELS = {
    "cleveland": "Cleveland",
    "hungarian": "Hungarian",
    "switzerland": "Switzerland",
    "va": "VA Long Beach",
}


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def generate_all_figures(
    df_raw: pd.DataFrame,
    hospital_summary: pd.DataFrame,
    missing_summary: pd.DataFrame,
    within_summary: pd.DataFrame,
    loho_df: pd.DataFrame,
    loho_preds: pd.DataFrame,
    cal_df: pd.DataFrame,
    cal_curves: pd.DataFrame,
    imbalance_dist: pd.DataFrame,
    loho_imp: pd.DataFrame,
    within_imp: pd.DataFrame,
    spearman_df: pd.DataFrame,
    subgroup_df: pd.DataFrame,
    shap_artifacts: dict[str, Any],
    figures_dir: Path,
) -> list[str]:
    """Generate all 14+ required publication-quality PNG and PDF figures."""
    ensure_dir(figures_dir)
    created: list[str] = []

    # 1. Dataset distribution by hospital
    sub_hosp = hospital_summary[hospital_summary["hospital"] != "ALL"].copy()
    sub_hosp["label"] = sub_hosp["hospital"].map(HOSPITAL_LABELS).fillna(sub_hosp["hospital"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(sub_hosp["label"], sub_hosp["n_observations"], color="#2b5c8f", edgecolor="black")
    ax.set_title("Figure 1: Dataset Observation Counts by Hospital Site")
    ax.set_xlabel("Hospital Site")
    ax.set_ylabel("Number of Observations")
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 4, f"{int(h)}", ha="center", va="bottom", fontsize=10)
    _save_fig(fig, figures_dir, "fig01_dataset_distribution_by_hospital")
    created.append("fig01_dataset_distribution_by_hospital")

    # 2. Target distribution by hospital
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    x = np.arange(len(sub_hosp))
    w = 0.36
    ax.bar(x - w / 2, sub_hosp["n_negative"], width=w, label="No Heart Disease (target=0)", color="#4c9f70")
    ax.bar(x + w / 2, sub_hosp["n_positive"], width=w, label="Heart Disease (target=1)", color="#d95f02")
    ax.set_xticks(x)
    ax.set_xticklabels(sub_hosp["label"])
    ax.set_title("Figure 2: Binary Target Distribution Across Hospital Sites")
    ax.set_xlabel("Hospital Site")
    ax.set_ylabel("Patient Count")
    ax.legend()
    _save_fig(fig, figures_dir, "fig02_target_distribution_by_hospital")
    created.append("fig02_target_distribution_by_hospital")

    # 3. Missing-value heatmap
    miss_sub = missing_summary[missing_summary["hospital"] != "ALL"].copy()
    miss_piv = miss_sub.pivot(index="feature", columns="hospital", values="pct_missing")
    miss_piv = miss_piv.rename(columns=HOSPITAL_LABELS)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(miss_piv, annot=True, fmt=".1f", cmap="YlOrRd", cbar_kws={"label": "Missing (%)"}, ax=ax)
    ax.set_title("Figure 3: Feature Missingness (%) by Hospital Site")
    ax.set_xlabel("Hospital Site")
    ax.set_ylabel("Clinical Feature")
    _save_fig(fig, figures_dir, "fig03_missing_value_heatmap")
    created.append("fig03_missing_value_heatmap")

    # 4. Class distribution (Original vs Resampled in LOHO training)
    if not imbalance_dist.empty:
        dist_sub = imbalance_dist[imbalance_dist["imbalance_strategy"].isin(["none", "random_oversampling", "smotenc"])].copy()
        dist_sub["hospital_label"] = dist_sub["held_out_hospital"].map(HOSPITAL_LABELS)
        fig, ax = plt.subplots(figsize=(9, 4.8))
        melt_df = dist_sub.melt(
            id_vars=["hospital_label", "imbalance_strategy"],
            value_vars=["resampled_neg", "resampled_pos"],
            var_name="class",
            value_name="count",
        )
        melt_df["class"] = melt_df["class"].map({"resampled_neg": "Negative (0)", "resampled_pos": "Positive (1)"})
        melt_df["label"] = melt_df["hospital_label"] + "\n(" + melt_df["imbalance_strategy"] + ")"
        sns.barplot(data=melt_df, x="label", y="count", hue="class", ax=ax, palette=["#4c9f70", "#d95f02"])
        ax.set_title("Figure 4: Training Class Distribution Before and After Resampling (LOHO)")
        ax.set_xlabel("Held-Out Hospital & Strategy")
        ax.set_ylabel("Training Sample Count")
        plt.xticks(rotation=30, ha="right", fontsize=8.5)
        _save_fig(fig, figures_dir, "fig04_class_distribution")
        created.append("fig04_class_distribution")

    # 5. Within-hospital performance comparison
    ws = within_summary.copy()
    ws["model_label"] = ws["model"].map(MODEL_LABELS).fillna(ws["model"])
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    metrics_to_plot = ["roc_auc", "pr_auc", "balanced_accuracy", "f1"]
    x = np.arange(len(ws))
    w = 0.19
    for i, m in enumerate(metrics_to_plot):
        ax.bar(
            x + (i - 1.5) * w,
            ws[f"{m}_mean"],
            yerr=ws[f"{m}_std"],
            width=w,
            capsize=3,
            label=m.upper().replace("_", " "),
        )
    ax.set_xticks(x)
    ax.set_xticklabels(ws["model_label"], rotation=15)
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Figure 5: Within-Hospital (Cleveland 5x5 CV) Performance Comparison")
    ax.set_ylabel("Score (Mean ± SD)")
    ax.legend(ncol=2, fontsize=9)
    _save_fig(fig, figures_dir, "fig05_within_hospital_performance")
    created.append("fig05_within_hospital_performance")

    # 6. LOHO performance comparison
    ld = loho_df.copy()
    ld["model_label"] = ld["model"].map(MODEL_LABELS).fillna(ld["model"])
    ld["hosp_label"] = ld["held_out_hospital"].map(HOSPITAL_LABELS).fillna(ld["held_out_hospital"])
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=ld, x="hosp_label", y="roc_auc", hue="model_label", ax=ax)
    ax.set_ylim(0.0, 1.05)
    ax.axhline(0.5, ls="--", color="gray", lw=1, label="Random Chance (0.5)")
    ax.set_title("Figure 6: Leave-One-Hospital-Out (LOHO) ROC-AUC by Held-Out Hospital")
    ax.set_xlabel("Held-Out Test Hospital")
    ax.set_ylabel("ROC-AUC")
    ax.legend(title="Model", fontsize=9)
    _save_fig(fig, figures_dir, "fig06_loho_performance")
    created.append("fig06_loho_performance")

    # 7. ROC curves (LOHO per hospital)
    hospitals = list(loho_preds["held_out_hospital"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.5))
    for ax, hosp in zip(axes.ravel(), hospitals):
        sub_h = loho_preds[loho_preds["held_out_hospital"] == hosp]
        for model_name, grp in sub_h.groupby("model"):
            yt = grp["y_true"].to_numpy()
            yp = grp["y_prob"].to_numpy()
            if len(np.unique(yt)) < 2:
                continue
            fpr, tpr, _ = roc_curve(yt, yp)
            roc_a = auc(fpr, tpr)
            ax.plot(fpr, tpr, lw=1.8, label=f"{MODEL_LABELS.get(model_name, model_name)} (AUC={roc_a:.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_title(f"Held-Out: {HOSPITAL_LABELS.get(hosp, hosp)} (n={len(sub_h[sub_h['model']==sub_h['model'].iloc[0]])})")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("Figure 7: LOHO ROC Curves Across Held-Out Hospitals", y=1.01, fontsize=13)
    _save_fig(fig, figures_dir, "fig07_roc_curves_loho")
    created.append("fig07_roc_curves_loho")

    # 8. Precision-Recall curves (LOHO per hospital)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.5))
    for ax, hosp in zip(axes.ravel(), hospitals):
        sub_h = loho_preds[loho_preds["held_out_hospital"] == hosp]
        for model_name, grp in sub_h.groupby("model"):
            yt = grp["y_true"].to_numpy()
            yp = grp["y_prob"].to_numpy()
            if len(np.unique(yt)) < 2:
                continue
            prec, rec, _ = precision_recall_curve(yt, yp)
            pr_a = auc(rec, prec)
            ax.plot(rec, prec, lw=1.8, label=f"{MODEL_LABELS.get(model_name, model_name)} (PR={pr_a:.3f})")
        ax.set_title(f"Held-Out: {HOSPITAL_LABELS.get(hosp, hosp)}")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend(fontsize=8, loc="lower left")
    fig.suptitle("Figure 8: LOHO Precision-Recall Curves Across Held-Out Hospitals", y=1.01, fontsize=13)
    _save_fig(fig, figures_dir, "fig08_pr_curves_loho")
    created.append("fig08_pr_curves_loho")

    # 9. Calibration curves (LOHO pooled or per model)
    if not cal_curves.empty:
        models_avail = list(cal_curves["model"].unique())
        n_m = len(models_avail)
        fig, axes = plt.subplots(1, n_m, figsize=(4.2 * n_m, 4.2), sharey=True)
        if n_m == 1:
            axes = [axes]
        for ax, mname in zip(axes, models_avail):
            sub_m = cal_curves[cal_curves["model"] == mname]
            for method, grp in sub_m.groupby("calibration_method"):
                # Average across hospitals per bin order by sorting prob_pred
                grp_s = grp.sort_values("prob_pred")
                ax.plot(grp_s["prob_pred"], grp_s["prob_true"], marker="o", ms=3, alpha=0.8, label=method)
            ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect")
            ax.set_title(MODEL_LABELS.get(mname, mname))
            ax.set_xlabel("Mean Predicted Probability")
            ax.legend(fontsize=8)
        axes[0].set_ylabel("Observed Positive Fraction")
        fig.suptitle("Figure 9: LOHO Calibration Curves by Model and Calibration Method", y=1.03, fontsize=13)
        _save_fig(fig, figures_dir, "fig09_calibration_curves_loho")
        created.append("fig09_calibration_curves_loho")

    # 10. Confusion matrices (best average LOHO model per hospital)
    best_model = loho_df.groupby("model")["roc_auc"].mean().idxmax()
    fig, axes = plt.subplots(1, len(hospitals), figsize=(3.8 * len(hospitals), 3.6))
    for ax, hosp in zip(axes, hospitals):
        sub_hm = loho_preds[(loho_preds["held_out_hospital"] == hosp) & (loho_preds["model"] == best_model)]
        cm = confusion_matrix(sub_hm["y_true"], sub_hm["y_pred"], labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Pred 0", "Pred 1"], yticklabels=["True 0", "True 1"])
        ax.set_title(f"{HOSPITAL_LABELS.get(hosp, hosp)}")
    fig.suptitle(f"Figure 10: LOHO Confusion Matrices ({MODEL_LABELS.get(best_model, best_model)})", y=1.04, fontsize=12)
    _save_fig(fig, figures_dir, "fig10_confusion_matrices_loho")
    created.append("fig10_confusion_matrices_loho")

    # 11. SHAP summary bar plot (top features across LOHO for best_model)
    sub_imp = loho_imp[loho_imp["model"] == best_model].copy()
    if not sub_imp.empty:
        mean_imp = (
            sub_imp.groupby("feature", as_index=False)["mean_abs_shap"]
            .mean()
            .sort_values("mean_abs_shap", ascending=True)
        )
        fig, ax = plt.subplots(figsize=(7.5, 5.2))
        ax.barh(mean_imp["feature"], mean_imp["mean_abs_shap"], color="#3b75af")
        ax.set_title(f"Figure 11: Mean |SHAP| Feature Importance Across LOHO ({MODEL_LABELS.get(best_model, best_model)})")
        ax.set_xlabel("Mean |SHAP value| (log-odds / probability impact)")
        ax.set_ylabel("Clinical Feature")
        _save_fig(fig, figures_dir, "fig11_shap_summary")
        created.append("fig11_shap_summary")

    # 12. Feature importance stability plot + Spearman correlation heatmap
    if not loho_imp.empty and not within_imp.empty:
        comb_imp = pd.concat([loho_imp, within_imp], ignore_index=True)
        sub_c = comb_imp[comb_imp["model"] == best_model].copy()
        piv_rank = sub_c.pivot(index="feature", columns="setting", values="rank")
        fig, ax = plt.subplots(figsize=(9, 5.5))
        sns.heatmap(piv_rank, annot=True, fmt=".0f", cmap="viridis_r", ax=ax, cbar_kws={"label": "Feature Rank (1 = Most Important)"})
        ax.set_title(f"Figure 12: Feature Importance Rank Stability ({MODEL_LABELS.get(best_model, best_model)})")
        ax.set_xlabel("Validation Setting")
        ax.set_ylabel("Clinical Feature")
        _save_fig(fig, figures_dir, "fig12_feature_importance_stability")
        created.append("fig12_feature_importance_stability")

    if not spearman_df.empty:
        sp_sub = spearman_df[spearman_df["model"] == best_model]
        sp_piv = sp_sub.pivot(index="setting_1", columns="setting_2", values="spearman_rho")
        fig, ax = plt.subplots(figsize=(7, 5.5))
        sns.heatmap(sp_piv, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
        ax.set_title(f"Figure 12b: Spearman Rank Correlation of Feature Importance ({MODEL_LABELS.get(best_model, best_model)})")
        _save_fig(fig, figures_dir, "fig12b_spearman_correlation_matrix")
        created.append("fig12b_spearman_correlation_matrix")

    # 13. Subgroup performance comparison (pooled LOHO)
    sg_pooled = subgroup_df[(subgroup_df["scope"] == "pooled_loho") & (subgroup_df["model"] == best_model)].copy()
    if not sg_pooled.empty:
        sg_pooled["label"] = sg_pooled["subgroup_type"] + ": " + sg_pooled["subgroup"] + "\n(n=" + sg_pooled["n_samples"].astype(str) + ")"
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        ax.bar(sg_pooled["label"], sg_pooled["roc_auc"], color="#6baed6", edgecolor="black")
        ax.set_ylim(0, 1.05)
        ax.set_title(f"Figure 13: Exploratory Subgroup ROC-AUC on Pooled LOHO ({MODEL_LABELS.get(best_model, best_model)})")
        ax.set_ylabel("ROC-AUC")
        plt.xticks(rotation=15, ha="right")
        _save_fig(fig, figures_dir, "fig13_subgroup_performance")
        created.append("fig13_subgroup_performance")

    # 14. Model performance variability across hospitals (Within vs LOHO)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    sns.boxplot(data=ld, x="model_label", y="roc_auc", color="#bdd7e7", ax=ax, width=0.45)
    sns.stripplot(data=ld, x="model_label", y="roc_auc", hue="hosp_label", size=8, ax=ax)
    # Overlay within-hospital means as diamond markers
    for idx_m, m_key in enumerate(ws["model"]):
        val = ws.loc[ws["model"] == m_key, "roc_auc_mean"].values[0]
        ax.scatter(idx_m, val, marker="D", s=90, color="black", zorder=5,
                   label="Within-Hospital (Cleveland 5x5 CV Mean)" if idx_m == 0 else "")
    ax.set_ylim(0.3, 1.02)
    ax.set_title("Figure 14: Cross-Hospital ROC-AUC Variability vs. Within-Hospital Benchmark")
    ax.set_xlabel("Model")
    ax.set_ylabel("ROC-AUC")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.5)
    _save_fig(fig, figures_dir, "fig14_hospital_variability")
    created.append("fig14_hospital_variability")

    return created
