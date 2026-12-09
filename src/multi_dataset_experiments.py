"""Multi-dataset experiments: Cross-era CAD transfer, Heart Failure leakage ablation, and SAheart."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.calibration import fit_calibrated_model, prior_shift_recalibrate
from src.evaluation import bootstrap_multi_metric_ci, compute_classification_metrics
from src.explainability import aggregate_shap_by_original_feature, compute_shap_for_pipeline
from src.models import build_model_pipeline, get_available_models
from src.multi_dataset_loader import (
    HARMONIZED_CAD_CAT,
    HARMONIZED_CAD_CONT,
    HEART_FAILURE_CAT,
    HEART_FAILURE_CONT,
    SA_HEART_CAT,
    SA_HEART_CONT,
    build_minimal_age_bp_cohort,
    get_z_alizadeh_model_columns,
    harmonize_uci_and_tehran,
    load_heart_failure,
    load_sa_heart,
    load_z_alizadeh_sani,
    summarize_all_cohorts,
)
from src.preprocessing import extract_features_and_target
from src.validation import iter_loho_splits, iter_within_hospital_splits

logger = logging.getLogger("cross_hospital_ml")


def _run_repeated_cv_benchmark(
    df: pd.DataFrame,
    dataset_label: str,
    cont_cols: list[str],
    cat_cols: list[str],
    zero_to_nan_cols: list[str],
    cfg: dict[str, Any],
    imbalance_strategies: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run 5x5 repeated stratified CV benchmark + imbalance + SHAP on a cohort."""
    seed = int(cfg["project"]["random_seed"])
    n_splits = int(cfg["validation"]["n_splits"])
    n_repeats = int(cfg["validation"]["n_repeats"])
    threshold = float(cfg["evaluation"]["default_threshold"])
    n_bins = int(cfg["calibration"]["n_bins"])
    max_bg = int(cfg["explainability"]["max_background_samples"])
    strategies = imbalance_strategies or ["none"]

    X, y = extract_features_and_target(df, cont_cols, cat_cols, target_col="target")
    models = get_available_models()

    fold_rows: list[dict[str, Any]] = []
    for strat in strategies:
        # Use full 5x5 repeated CV for baseline ('none'), and 1x5 CV for secondary imbalance comparisons
        strat_repeats = n_repeats if strat == "none" else 1
        for model_name in models:
            for rep, fld, tr_idx, te_idx in iter_within_hospital_splits(
                df, target_col="target", n_splits=n_splits, n_repeats=strat_repeats, seed=seed
            ):
                X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
                X_te, y_te = X.iloc[te_idx], y[te_idx]
                n_pos = int(np.sum(y_tr == 1))
                n_neg = int(np.sum(y_tr == 0))
                spw = float(n_neg / n_pos) if n_pos > 0 else 1.0
                min_c = min(n_pos, n_neg)

                pipe = build_model_pipeline(
                    model_name=model_name,
                    continuous_features=cont_cols,
                    categorical_features=cat_cols,
                    zero_to_nan_features=zero_to_nan_cols,
                    imbalance_strategy=strat,
                    seed=seed,
                    scale_pos_weight=spw,
                    smotenc_k_neighbors=min(5, max(1, min_c - 1)),
                )
                pipe.fit(X_tr, y_tr)
                y_prob = pipe.predict_proba(X_te)[:, 1]
                m = compute_classification_metrics(
                    y_te, y_prob, threshold=threshold, n_bins=n_bins
                )
                m.update(
                    {
                        "dataset": dataset_label,
                        "model": model_name,
                        "imbalance_strategy": strat,
                        "repeat": rep,
                        "fold": fld,
                    }
                )
                fold_rows.append(m)

    folds_df = pd.DataFrame(fold_rows)
    metric_cols = [
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "balanced_accuracy",
        "roc_auc",
        "pr_auc",
        "brier_score",
        "ece",
    ]
    summary_rows = []
    for (mname, strat), grp in folds_df.groupby(["model", "imbalance_strategy"]):
        row: dict[str, Any] = {
            "dataset": dataset_label,
            "model": mname,
            "imbalance_strategy": strat,
            "n_samples": int(len(df)),
            "n_positive": int(np.sum(y == 1)),
            "n_folds_total": int(len(grp)),
        }
        for mc in metric_cols:
            row[f"{mc}_mean"] = float(grp[mc].mean())
            row[f"{mc}_std"] = float(grp[mc].std(ddof=1))
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows)

    # 5-fold out-of-fold SHAP for baseline strategy='none'
    shap_rows: list[dict[str, Any]] = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for model_name in models:
        fold_aggs = []
        method_last = ""
        for tr_idx, te_idx in skf.split(X, y):
            pipe = build_model_pipeline(
                model_name=model_name,
                continuous_features=cont_cols,
                categorical_features=cat_cols,
                zero_to_nan_features=zero_to_nan_cols,
                imbalance_strategy="none",
                seed=seed,
            )
            pipe.fit(X.iloc[tr_idx], y[tr_idx])
            s2d, enc, fmap, method_last = compute_shap_for_pipeline(
                pipe,
                model_name,
                X.iloc[tr_idx],
                X.iloc[te_idx],
                cont_cols,
                cat_cols,
                max_bg=max_bg,
                seed=seed,
            )
            fold_aggs.append(aggregate_shap_by_original_feature(s2d, enc, fmap))
        comb = (
            pd.concat(fold_aggs, ignore_index=True)
            .groupby("feature", as_index=False)["mean_abs_shap"]
            .mean()
            .sort_values("mean_abs_shap", ascending=False)
            .reset_index(drop=True)
        )
        comb["rank"] = np.arange(1, len(comb) + 1)
        comb["dataset"] = dataset_label
        comb["model"] = model_name
        comb["explainer_method"] = method_last
        shap_rows.extend(comb.to_dict(orient="records"))

    return folds_df, summary_df, pd.DataFrame(shap_rows)


def run_cross_era_harmonized_experiments(
    df_harmonized: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Experiment F1: 5-site harmonized LOHO (N=1,223) + 1980s->2013 Tehran transfer."""
    seed = int(cfg["project"]["random_seed"])
    threshold = float(cfg["evaluation"]["default_threshold"])
    n_bins = int(cfg["calibration"]["n_bins"])
    n_boot = int(cfg["evaluation"]["bootstrap_iterations"])
    conf = float(cfg["evaluation"]["confidence_level"])
    models = get_available_models()

    X_all, y_all = extract_features_and_target(
        df_harmonized, HARMONIZED_CAD_CONT, HARMONIZED_CAD_CAT, target_col="target"
    )

    # 1. 5-Site Harmonized LOHO (cleveland, hungarian, switzerland, va, tehran_2013)
    sites_5 = ["cleveland", "hungarian", "switzerland", "va", "tehran_2013"]
    loho5_rows: list[dict[str, Any]] = []
    cal_transfer_rows: list[dict[str, Any]] = []

    for held_out, tr_idx, te_idx in iter_loho_splits(
        df_harmonized, site_col="hospital", sites=sites_5
    ):
        X_tr, y_tr = X_all.iloc[tr_idx], y_all[tr_idx]
        X_te, y_te = X_all.iloc[te_idx], y_all[te_idx]
        pi_tr = float(np.mean(y_tr))
        pi_te = float(np.mean(y_te))

        for model_name in models:
            pipe = build_model_pipeline(
                model_name=model_name,
                continuous_features=HARMONIZED_CAD_CONT,
                categorical_features=HARMONIZED_CAD_CAT,
                zero_to_nan_features=["trestbps"],
                imbalance_strategy="none",
                seed=seed,
            )
            pipe.fit(X_tr, y_tr)
            y_prob = pipe.predict_proba(X_te)[:, 1]
            m = compute_classification_metrics(y_te, y_prob, threshold=threshold, n_bins=n_bins)
            cis = bootstrap_multi_metric_ci(
                y_te,
                y_prob,
                metric_names=["roc_auc", "pr_auc", "brier_score"],
                n_boot=n_boot,
                confidence=conf,
                seed=seed,
                threshold=threshold,
            )
            for k, (lo, hi) in cis.items():
                m[f"{k}_ci_low"] = lo
                m[f"{k}_ci_high"] = hi
            m.update(
                {
                    "experiment": "harmonized_5site_loho",
                    "held_out_hospital": held_out,
                    "n_train": int(len(tr_idx)),
                    "model": model_name,
                }
            )
            loho5_rows.append(m)

            # Calibration & Prior-Shift Sensitivity on the 1980s -> 2013 Tehran transfer split
            if held_out == "tehran_2013":
                for cal_m in ["uncalibrated", "sigmoid", "isotonic"]:
                    cal_est, status = fit_calibrated_model(
                        pipe, X_tr, y_tr, method=cal_m, cv_folds=5, min_samples_isotonic=200
                    )
                    if cal_est is None:
                        continue
                    yp_cal = cal_est.predict_proba(X_te)[:, 1]
                    mc = compute_classification_metrics(
                        y_te, yp_cal, threshold=threshold, n_bins=n_bins
                    )
                    mc.update(
                        {
                            "transfer": "1988_US_EU_to_2013_Tehran",
                            "model": model_name,
                            "calibration_method": cal_m,
                            "status": status,
                        }
                    )
                    cal_transfer_rows.append(mc)

                yp_prior = prior_shift_recalibrate(y_prob, pi_train=pi_tr, pi_target=pi_te)
                mp = compute_classification_metrics(
                    y_te, yp_prior, threshold=threshold, n_bins=n_bins
                )
                mp.update(
                    {
                        "transfer": "1988_US_EU_to_2013_Tehran",
                        "model": model_name,
                        "calibration_method": "prior_shift_oracle_bound",
                        "status": "sensitivity_bound",
                    }
                )
                cal_transfer_rows.append(mp)

    # 2. Reverse Cross-Era Transfer: Train on 2013 Tehran (N=303) -> Test on each 1988 UCI-45 hospital
    reverse_rows: list[dict[str, Any]] = []
    teh_mask = df_harmonized["hospital"] == "tehran_2013"
    X_teh, y_teh = X_all[teh_mask], y_all[teh_mask.to_numpy()]

    for model_name in models:
        pipe = build_model_pipeline(
            model_name=model_name,
            continuous_features=HARMONIZED_CAD_CONT,
            categorical_features=HARMONIZED_CAD_CAT,
            zero_to_nan_features=["trestbps"],
            imbalance_strategy="none",
            seed=seed,
        )
        pipe.fit(X_teh, y_teh)
        for target_hosp in ["cleveland", "hungarian", "switzerland", "va"]:
            h_mask = (df_harmonized["hospital"] == target_hosp).to_numpy()
            yp = pipe.predict_proba(X_all[h_mask])[:, 1]
            m = compute_classification_metrics(
                y_all[h_mask], yp, threshold=threshold, n_bins=n_bins
            )
            m.update(
                {
                    "train_cohort": "tehran_2013",
                    "test_hospital": target_hosp,
                    "model": model_name,
                }
            )
            reverse_rows.append(m)

    return pd.DataFrame(loho5_rows), pd.DataFrame(cal_transfer_rows), pd.DataFrame(reverse_rows)


def run_minimal_age_bp_transfer(
    df_min: pd.DataFrame,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Test minimal 2-feature (age, resting SBP) transfer across all 6 cohorts (N=1,685)."""
    seed = int(cfg["project"]["random_seed"])
    threshold = float(cfg["evaluation"]["default_threshold"])
    n_bins = int(cfg["calibration"]["n_bins"])
    sites = list(df_min["hospital"].unique())
    X_all, y_all = extract_features_and_target(df_min, ["age", "trestbps"], [], target_col="target")

    rows = []
    for held_out, tr_idx, te_idx in iter_loho_splits(df_min, site_col="hospital", sites=sites):
        for model_name in ["logistic_regression", "random_forest"]:
            pipe = build_model_pipeline(
                model_name=model_name,
                continuous_features=["age", "trestbps"],
                categorical_features=[],
                zero_to_nan_features=["trestbps"],
                imbalance_strategy="none",
                seed=seed,
            )
            pipe.fit(X_all.iloc[tr_idx], y_all[tr_idx])
            yp = pipe.predict_proba(X_all.iloc[te_idx])[:, 1]
            m = compute_classification_metrics(
                y_all[te_idx], yp, threshold=threshold, n_bins=n_bins
            )
            m.update({"held_out_cohort": held_out, "model": model_name})
            rows.append(m)
    return pd.DataFrame(rows)


def run_all_multi_dataset_experiments(
    df_uci45: pd.DataFrame,
    cfg: dict[str, Any],
) -> dict[str, pd.DataFrame]:
    """Execute Experiments F1, F2, G (including leakage ablation), and H."""
    logger.info("Loading external datasets: UCI-412 Tehran, UCI-519 Heart Failure, ESL SAheart")
    df_tehran = load_z_alizadeh_sani(cfg)
    df_hf = load_heart_failure(cfg)
    df_sa = load_sa_heart(cfg)

    cohort_summary = summarize_all_cohorts(df_uci45, df_tehran, df_hf, df_sa)

    # Experiment F1: Cross-era harmonized 5-site LOHO + 1988->2013 & 2013->1988 transfer
    logger.info("Experiment F1: Harmonized 5-Site LOHO & Cross-Era Transfer (N=1,223)")
    df_harm = harmonize_uci_and_tehran(df_uci45, df_tehran)
    loho5_df, tehran_cal_df, reverse_df = run_cross_era_harmonized_experiments(df_harm, cfg)

    # Experiment F2: Z-Alizadeh Sani Native Rich-Feature Benchmark (55 features, N=303)
    logger.info("Experiment F2: Z-Alizadeh Sani Native 55-Feature Benchmark (N=303)")
    teh_cont, teh_cat = get_z_alizadeh_model_columns()
    _, teh_summary, teh_shap = _run_repeated_cv_benchmark(
        df_tehran,
        dataset_label="UCI_412_ZAlizadehSani_55feat",
        cont_cols=teh_cont,
        cat_cols=teh_cat,
        zero_to_nan_cols=["BP"],
        cfg=cfg,
        imbalance_strategies=cfg["imbalance"]["strategies"],
    )

    # Experiment G: Heart Failure Clinical Records (N=299) + Follow-Up Time Leakage Ablation
    logger.info("Experiment G: Heart Failure Baseline (11 feat) vs Follow-Up Time Leakage Ablation (N=299)")
    _, hf_base_summary, hf_shap = _run_repeated_cv_benchmark(
        df_hf,
        dataset_label="UCI_519_HeartFailure_NoTime_11feat",
        cont_cols=HEART_FAILURE_CONT,
        cat_cols=HEART_FAILURE_CAT,
        zero_to_nan_cols=[],
        cfg=cfg,
        imbalance_strategies=cfg["imbalance"]["strategies"],
    )
    _, hf_leak_summary, _ = _run_repeated_cv_benchmark(
        df_hf,
        dataset_label="UCI_519_HeartFailure_WithTimeLeak_12feat",
        cont_cols=HEART_FAILURE_CONT + ["time"],
        cat_cols=HEART_FAILURE_CAT,
        zero_to_nan_cols=[],
        cfg=cfg,
        imbalance_strategies=["none"],
    )
    hf_ablation = pd.concat([hf_base_summary, hf_leak_summary], ignore_index=True)

    # Experiment H: South African Coronary Heart Disease (N=462)
    logger.info("Experiment H: South African Heart Disease Benchmark (N=462)")
    _, sa_summary, sa_shap = _run_repeated_cv_benchmark(
        df_sa,
        dataset_label="ESL_SAHeart_9feat",
        cont_cols=SA_HEART_CONT,
        cat_cols=SA_HEART_CAT,
        zero_to_nan_cols=["sbp"],
        cfg=cfg,
        imbalance_strategies=cfg["imbalance"]["strategies"],
    )

    # Minimal 2-feature (age + BP) transfer across all 6 CAD/CHD cohorts (N=1,685)
    logger.info("Running Minimal 2-Feature (Age + BP) Cross-Cohort Sensitivity (N=1,685)")
    df_min = build_minimal_age_bp_cohort(df_uci45, df_tehran, df_sa)
    min_transfer_df = run_minimal_age_bp_transfer(df_min, cfg)

    multi_benchmark = pd.concat(
        [
            teh_summary[teh_summary["imbalance_strategy"] == "none"],
            hf_base_summary[hf_base_summary["imbalance_strategy"] == "none"],
            sa_summary[sa_summary["imbalance_strategy"] == "none"],
        ],
        ignore_index=True,
    )
    multi_imbalance = pd.concat([teh_summary, hf_base_summary, sa_summary], ignore_index=True)
    multi_shap = pd.concat([teh_shap, hf_shap, sa_shap], ignore_index=True)

    return {
        "multi_cohort_summary": cohort_summary,
        "harmonized_5site_loho": loho5_df,
        "cross_era_tehran_calibration": tehran_cal_df,
        "cross_era_reverse_tehran_to_uci45": reverse_df,
        "heart_failure_time_leakage_ablation": hf_ablation,
        "multi_dataset_benchmark": multi_benchmark,
        "multi_dataset_imbalance": multi_imbalance,
        "multi_dataset_shap": multi_shap,
        "minimal_age_bp_transfer": min_transfer_df,
    }
