"""Advanced post-hoc sensitivity & statistical comparison analyses.

1. Prevalence-shift recalibration sensitivity analysis (Bayes prior-odds adjustment
   as an oracle upper bound vs. uncalibrated LOHO predictions).
2. Paired bootstrap statistical significance tests comparing Logistic Regression
   against tree/boosting models on pooled LOHO predictions.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration import prior_shift_recalibrate
from src.evaluation import compute_classification_metrics, paired_bootstrap_diff
from src.utils import load_config


def run_advanced_analyses() -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = load_config()
    tables = ROOT / cfg["paths"]["tables_dir"]
    preds_dir = ROOT / cfg["paths"]["predictions_dir"]

    loho_preds = pd.read_csv(preds_dir / "loho_predictions.csv")
    hosp_summary = pd.read_csv(tables / "dataset_hospital_summary.csv")
    hosp_summary = hosp_summary[hosp_summary["hospital"] != "ALL"]

    total_pos = hosp_summary["n_positive"].sum()
    total_n = hosp_summary["n_observations"].sum()

    # 1. Prevalence-shift recalibration sensitivity analysis
    shift_rows = []
    for (hosp, model_name), grp in loho_preds.groupby(["held_out_hospital", "model"]):
        h_row = hosp_summary[hosp_summary["hospital"] == hosp].iloc[0]
        pi_target = float(h_row["n_positive"] / h_row["n_observations"])
        pi_train = float((total_pos - h_row["n_positive"]) / (total_n - h_row["n_observations"]))

        yt = grp["y_true"].to_numpy()
        yp_raw = grp["y_prob"].to_numpy()
        yp_adj = prior_shift_recalibrate(yp_raw, pi_train=pi_train, pi_target=pi_target)

        m_raw = compute_classification_metrics(yt, yp_raw)
        m_adj = compute_classification_metrics(yt, yp_adj)
        shift_rows.append(
            {
                "held_out_hospital": hosp,
                "model": model_name,
                "pi_train": round(pi_train, 4),
                "pi_target": round(pi_target, 4),
                "brier_uncalibrated": round(m_raw["brier_score"], 4),
                "brier_prior_adjusted": round(m_adj["brier_score"], 4),
                "ece_uncalibrated": round(m_raw["ece"], 4),
                "ece_prior_adjusted": round(m_adj["ece"], 4),
                "cal_intercept_uncalibrated": round(m_raw["cal_intercept"], 4),
                "cal_intercept_prior_adjusted": round(m_adj["cal_intercept"], 4),
            }
        )
    shift_df = pd.DataFrame(shift_rows)
    shift_df.to_csv(tables / "prevalence_shift_calibration_analysis.csv", index=False)

    # 2. Paired bootstrap model comparisons (Logistic Regression vs. others on pooled LOHO)
    ref_model = "logistic_regression"
    piv = loho_preds.pivot(index="record_id", columns="model", values="y_prob")
    y_true_aligned = (
        loho_preds[loho_preds["model"] == ref_model]
        .set_index("record_id")
        .loc[piv.index, "y_true"]
        .to_numpy()
    )

    comp_rows = []
    for other in [c for c in piv.columns if c != ref_model]:
        for metric in ["roc_auc", "pr_auc", "brier_score"]:
            res = paired_bootstrap_diff(
                y_true_aligned,
                piv[ref_model].to_numpy(),
                piv[other].to_numpy(),
                metric_name=metric,
                n_boot=1000,
                seed=int(cfg["project"]["random_seed"]),
            )
            comp_rows.append(
                {
                    "model_a": ref_model,
                    "model_b": other,
                    "metric": metric,
                    "diff_a_minus_b": round(res["diff"], 4),
                    "ci_low": round(res["ci_low"], 4),
                    "ci_high": round(res["ci_high"], 4),
                    "p_value": round(res["p_value"], 4),
                }
            )
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(tables / "model_paired_comparisons.csv", index=False)
    return shift_df, comp_df


if __name__ == "__main__":
    s_df, c_df = run_advanced_analyses()
    print("=== Prevalence-Shift Recalibration Sensitivity (Oracle Target Prevalence) ===")
    print(s_df.groupby("model")[["brier_uncalibrated", "brier_prior_adjusted", "ece_uncalibrated", "ece_prior_adjusted"]].mean().round(4))
    print("\n=== Switzerland Specifically ===")
    print(s_df[s_df["held_out_hospital"] == "switzerland"][["model", "brier_uncalibrated", "brier_prior_adjusted", "ece_uncalibrated", "ece_prior_adjusted", "cal_intercept_uncalibrated", "cal_intercept_prior_adjusted"]].to_string(index=False))
    print("\n=== Paired Bootstrap Comparisons (Pooled LOHO) ===")
    print(c_df.to_string(index=False))
