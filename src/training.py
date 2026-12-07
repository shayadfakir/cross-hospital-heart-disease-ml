"""Experiment execution for Within-Hospital CV, LOHO, Class Imbalance, and Calibration."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut, StratifiedKFold

from src.calibration import compute_calibration_curve_points, fit_calibrated_model
from src.evaluation import bootstrap_multi_metric_ci, compute_classification_metrics
from src.models import (
    build_model_pipeline,
    get_available_models,
    get_param_grid,
)
from src.preprocessing import extract_features_and_target
from src.utils import PROJECT_ROOT, ensure_dir, save_json
from src.validation import iter_loho_splits, iter_within_hospital_splits

logger = logging.getLogger("cross_hospital_ml")


def _fit_with_inner_cv(
    pipeline: Any,
    param_grid: dict[str, list[Any]],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: np.ndarray | None = None,
    inner_cv_splits: int = 3,
    seed: int = 42,
) -> tuple[Any, dict[str, Any], str]:
    """Fit pipeline using leakage-safe inner CV for hyperparameter selection."""
    if groups_train is not None and len(np.unique(groups_train)) >= 2:
        # Verify each group fold has both classes in its validation split
        logo = LeaveOneGroupOut()
        valid_group_cv = all(
            len(np.unique(y_train[val_idx])) == 2
            for _, val_idx in logo.split(X_train, y_train, groups_train)
        )
        if valid_group_cv:
            cv_obj: Any = logo
            cv_desc = "LeaveOneGroupOut(train_hospitals)"
            groups_arg = groups_train
        else:
            cv_obj = StratifiedKFold(
                n_splits=inner_cv_splits, shuffle=True, random_state=seed
            )
            cv_desc = f"StratifiedKFold({inner_cv_splits})_fallback"
            groups_arg = None
    else:
        cv_obj = StratifiedKFold(
            n_splits=inner_cv_splits, shuffle=True, random_state=seed
        )
        cv_desc = f"StratifiedKFold({inner_cv_splits})"
        groups_arg = None

    gs = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=cv_obj,
        refit=True,
        n_jobs=1,
        error_score="raise",
    )
    gs.fit(X_train, y_train, groups=groups_arg)
    return gs.best_estimator_, gs.best_params_, cv_desc


def run_within_hospital_experiments(
    df: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Experiment A: Repeated 5x5 Stratified CV on Cleveland."""
    seed = int(cfg["project"]["random_seed"])
    site = cfg["validation"]["within_hospital_site"]
    n_splits = int(cfg["validation"]["n_splits"])
    n_repeats = int(cfg["validation"]["n_repeats"])
    inner_splits = int(cfg["validation"]["inner_cv_splits"])
    threshold = float(cfg["evaluation"]["default_threshold"])
    n_bins = int(cfg["calibration"]["n_bins"])

    cont_cols = cfg["data"]["continuous_features"]
    cat_cols = cfg["data"]["categorical_features"]
    zero_cols = cfg["preprocessing"]["zero_to_nan_features"]
    target_col = cfg["data"]["target_col"]
    site_col = cfg["data"]["site_col"]

    df_site = df[df[site_col] == site].reset_index(drop=True)
    X_all, y_all = extract_features_and_target(df_site, cont_cols, cat_cols, target_col)

    models = get_available_models()
    fold_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []

    for model_name in models:
        logger.info("Within-hospital (%s) 5x5 CV: %s", site, model_name)
        param_grid = get_param_grid(model_name)

        for repeat_idx, fold_idx, train_idx, test_idx in iter_within_hospital_splits(
            df_site, target_col=target_col, n_splits=n_splits, n_repeats=n_repeats, seed=seed
        ):
            X_train, y_train = X_all.iloc[train_idx], y_all[train_idx]
            X_test, y_test = X_all.iloc[test_idx], y_all[test_idx]

            pipe = build_model_pipeline(
                model_name=model_name,
                continuous_features=cont_cols,
                categorical_features=cat_cols,
                zero_to_nan_features=zero_cols,
                imbalance_strategy="none",
                seed=seed,
            )
            best_est, best_params, cv_desc = _fit_with_inner_cv(
                pipe,
                param_grid,
                X_train,
                y_train,
                groups_train=None,
                inner_cv_splits=inner_splits,
                seed=seed + repeat_idx * n_splits + fold_idx,
            )
            y_prob = best_est.predict_proba(X_test)[:, 1]
            metrics = compute_classification_metrics(
                y_test, y_prob, threshold=threshold, n_bins=n_bins
            )
            metrics.update(
                {
                    "experiment": "within_hospital",
                    "hospital": site,
                    "model": model_name,
                    "imbalance_strategy": "none",
                    "repeat": repeat_idx,
                    "fold": fold_idx,
                    "inner_cv": cv_desc,
                    "best_params": str(best_params),
                }
            )
            fold_rows.append(metrics)

            test_ids = df_site.iloc[test_idx]["record_id"].to_numpy()
            for rid, yt, yp in zip(test_ids, y_test, y_prob):
                pred_rows.append(
                    {
                        "record_id": rid,
                        "hospital": site,
                        "model": model_name,
                        "repeat": repeat_idx,
                        "fold": fold_idx,
                        "y_true": int(yt),
                        "y_prob": float(yp),
                        "y_pred": int(yp >= threshold),
                    }
                )

    folds_df = pd.DataFrame(fold_rows)
    preds_df = pd.DataFrame(pred_rows)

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
    summary_rows: list[dict[str, Any]] = []
    for model_name, grp in folds_df.groupby("model"):
        row: dict[str, Any] = {
            "experiment": "within_hospital",
            "hospital": site,
            "model": model_name,
            "n_folds_total": int(len(grp)),
        }
        for m in metric_cols:
            row[f"{m}_mean"] = float(grp[m].mean())
            row[f"{m}_std"] = float(grp[m].std(ddof=1))
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows)
    return folds_df, summary_df, preds_df


def run_loho_experiments(
    df: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[tuple[str, str], Any]]:
    """Experiment B: Leave-One-Hospital-Out validation across all 4 hospitals."""
    seed = int(cfg["project"]["random_seed"])
    inner_splits = int(cfg["validation"]["inner_cv_splits"])
    threshold = float(cfg["evaluation"]["default_threshold"])
    n_bins = int(cfg["calibration"]["n_bins"])
    n_boot = int(cfg["evaluation"]["bootstrap_iterations"])
    conf = float(cfg["evaluation"]["confidence_level"])

    cont_cols = cfg["data"]["continuous_features"]
    cat_cols = cfg["data"]["categorical_features"]
    zero_cols = cfg["preprocessing"]["zero_to_nan_features"]
    target_col = cfg["data"]["target_col"]
    site_col = cfg["data"]["site_col"]
    sites = cfg["validation"]["loho_sites"]

    X_all, y_all = extract_features_and_target(df, cont_cols, cat_cols, target_col)
    groups_all = df[site_col].to_numpy()
    models = get_available_models()

    loho_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []
    fitted_models: dict[tuple[str, str], Any] = {}
    models_dir = ensure_dir(PROJECT_ROOT / cfg["paths"]["models_dir"])

    for held_out, train_idx, test_idx in iter_loho_splits(df, site_col=site_col, sites=sites):
        X_train, y_train = X_all.iloc[train_idx], y_all[train_idx]
        X_test, y_test = X_all.iloc[test_idx], y_all[test_idx]
        groups_train = groups_all[train_idx]
        test_df = df.iloc[test_idx]

        for model_name in models:
            logger.info("LOHO (held-out=%s): %s", held_out, model_name)
            param_grid = get_param_grid(model_name)
            pipe = build_model_pipeline(
                model_name=model_name,
                continuous_features=cont_cols,
                categorical_features=cat_cols,
                zero_to_nan_features=zero_cols,
                imbalance_strategy="none",
                seed=seed,
            )
            best_est, best_params, cv_desc = _fit_with_inner_cv(
                pipe,
                param_grid,
                X_train,
                y_train,
                groups_train=groups_train,
                inner_cv_splits=inner_splits,
                seed=seed,
            )

            fitted_models[(held_out, model_name)] = best_est
            joblib.dump(best_est, models_dir / f"loho_{held_out}_{model_name}.joblib")

            y_prob = best_est.predict_proba(X_test)[:, 1]
            metrics = compute_classification_metrics(
                y_test, y_prob, threshold=threshold, n_bins=n_bins
            )
            cis = bootstrap_multi_metric_ci(
                y_test,
                y_prob,
                metric_names=["roc_auc", "pr_auc", "brier_score", "accuracy", "f1"],
                n_boot=n_boot,
                confidence=conf,
                seed=seed,
                threshold=threshold,
            )
            for m_ci, (lo, hi) in cis.items():
                metrics[f"{m_ci}_ci_low"] = lo
                metrics[f"{m_ci}_ci_high"] = hi

            metrics.update(
                {
                    "experiment": "loho",
                    "held_out_hospital": held_out,
                    "n_train": int(len(train_idx)),
                    "n_train_pos": int(np.sum(y_train == 1)),
                    "n_train_neg": int(np.sum(y_train == 0)),
                    "model": model_name,
                    "imbalance_strategy": "none",
                    "inner_cv": cv_desc,
                    "best_params": str(best_params),
                }
            )
            loho_rows.append(metrics)

            for row_i, (_, orig_row) in enumerate(test_df.iterrows()):
                pred_rows.append(
                    {
                        "record_id": orig_row["record_id"],
                        "held_out_hospital": held_out,
                        "model": model_name,
                        "age": orig_row["age"],
                        "sex": orig_row["sex"],
                        "y_true": int(y_test[row_i]),
                        "y_prob": float(y_prob[row_i]),
                        "y_pred": int(y_prob[row_i] >= threshold),
                    }
                )

    loho_df = pd.DataFrame(loho_rows)
    preds_df = pd.DataFrame(pred_rows)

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
    summary_rows: list[dict[str, Any]] = []
    for model_name, grp in loho_df.groupby("model"):
        row: dict[str, Any] = {
            "experiment": "loho_macro_avg",
            "model": model_name,
            "n_hospitals": int(len(grp)),
        }
        for m in metric_cols:
            row[f"{m}_mean"] = float(grp[m].mean())
            row[f"{m}_std"] = float(grp[m].std(ddof=1))
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows)

    return loho_df, summary_df, preds_df, fitted_models


def run_imbalance_experiments(
    df: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Experiment C: Compare none, class_weight, random_oversampling, and smotenc."""
    seed = int(cfg["project"]["random_seed"])
    threshold = float(cfg["evaluation"]["default_threshold"])
    n_bins = int(cfg["calibration"]["n_bins"])
    strategies = cfg["imbalance"]["strategies"]
    cont_cols = cfg["data"]["continuous_features"]
    cat_cols = cfg["data"]["categorical_features"]
    zero_cols = cfg["preprocessing"]["zero_to_nan_features"]
    target_col = cfg["data"]["target_col"]
    site_col = cfg["data"]["site_col"]
    sites = cfg["validation"]["loho_sites"]
    models = get_available_models()

    X_all, y_all = extract_features_and_target(df, cont_cols, cat_cols, target_col)

    loho_rows: list[dict[str, Any]] = []
    dist_rows: list[dict[str, Any]] = []

    for held_out, train_idx, test_idx in iter_loho_splits(df, site_col=site_col, sites=sites):
        X_train, y_train = X_all.iloc[train_idx], y_all[train_idx]
        X_test, y_test = X_all.iloc[test_idx], y_all[test_idx]
        n_pos = int(np.sum(y_train == 1))
        n_neg = int(np.sum(y_train == 0))
        spw = float(n_neg / n_pos) if n_pos > 0 else 1.0
        min_class = min(n_pos, n_neg)

        for strat in strategies:
            if strat == "smotenc" and min_class < 6:
                logger.warning(
                    "Skipping SMOTENC for held_out=%s: minority class size %d < 6",
                    held_out,
                    min_class,
                )
                continue

            for model_name in models:
                pipe = build_model_pipeline(
                    model_name=model_name,
                    continuous_features=cont_cols,
                    categorical_features=cat_cols,
                    zero_to_nan_features=zero_cols,
                    imbalance_strategy=strat,
                    seed=seed,
                    scale_pos_weight=spw,
                    smotenc_k_neighbors=min(5, max(1, min_class - 1)),
                )
                pipe.fit(X_train, y_train)
                y_prob = pipe.predict_proba(X_test)[:, 1]
                metrics = compute_classification_metrics(
                    y_test, y_prob, threshold=threshold, n_bins=n_bins
                )
                metrics.update(
                    {
                        "experiment": "imbalance_loho",
                        "held_out_hospital": held_out,
                        "model": model_name,
                        "imbalance_strategy": strat,
                        "n_train_pos": n_pos,
                        "n_train_neg": n_neg,
                    }
                )
                loho_rows.append(metrics)

            # Record resampled distribution once per (held_out, strategy)
            if strat in {"random_oversampling", "smotenc"}:
                # Inspect resampled y length via sampler on training fold
                sample_pipe = build_model_pipeline(
                    model_name="logistic_regression",
                    continuous_features=cont_cols,
                    categorical_features=cat_cols,
                    zero_to_nan_features=zero_cols,
                    imbalance_strategy=strat,
                    seed=seed,
                    smotenc_k_neighbors=min(5, max(1, min_class - 1)),
                )
                # Run steps up to sampler
                if strat == "random_oversampling":
                    X_t = sample_pipe.named_steps["preprocessor"].fit_transform(X_train, y_train)
                    _, y_res = sample_pipe.named_steps["sampler"].fit_resample(X_t, y_train)
                else:
                    X_t = sample_pipe.named_steps["imputer"].fit_transform(X_train, y_train)
                    _, y_res = sample_pipe.named_steps["sampler"].fit_resample(X_t, y_train)
                res_pos = int(np.sum(y_res == 1))
                res_neg = int(np.sum(y_res == 0))
            else:
                res_pos, res_neg = n_pos, n_neg

            dist_rows.append(
                {
                    "validation": "loho",
                    "held_out_hospital": held_out,
                    "imbalance_strategy": strat,
                    "orig_pos": n_pos,
                    "orig_neg": n_neg,
                    "resampled_pos": res_pos,
                    "resampled_neg": res_neg,
                }
            )

    # Also run within-hospital (Cleveland 5x5 CV) imbalance comparison
    within_site = cfg["validation"]["within_hospital_site"]
    df_site = df[df[site_col] == within_site].reset_index(drop=True)
    X_w, y_w = extract_features_and_target(df_site, cont_cols, cat_cols, target_col)
    within_rows: list[dict[str, Any]] = []

    for strat in strategies:
        for model_name in models:
            for repeat_idx, fold_idx, train_idx, test_idx in iter_within_hospital_splits(
                df_site,
                target_col=target_col,
                n_splits=int(cfg["validation"]["n_splits"]),
                n_repeats=int(cfg["validation"]["n_repeats"]),
                seed=seed,
            ):
                X_train, y_train = X_w.iloc[train_idx], y_w[train_idx]
                X_test, y_test = X_w.iloc[test_idx], y_w[test_idx]
                n_pos = int(np.sum(y_train == 1))
                n_neg = int(np.sum(y_train == 0))
                spw = float(n_neg / n_pos) if n_pos > 0 else 1.0
                min_class = min(n_pos, n_neg)

                pipe = build_model_pipeline(
                    model_name=model_name,
                    continuous_features=cont_cols,
                    categorical_features=cat_cols,
                    zero_to_nan_features=zero_cols,
                    imbalance_strategy=strat,
                    seed=seed,
                    scale_pos_weight=spw,
                    smotenc_k_neighbors=min(5, max(1, min_class - 1)),
                )
                pipe.fit(X_train, y_train)
                y_prob = pipe.predict_proba(X_test)[:, 1]
                metrics = compute_classification_metrics(
                    y_test, y_prob, threshold=threshold, n_bins=n_bins
                )
                metrics.update(
                    {
                        "experiment": "imbalance_within",
                        "hospital": within_site,
                        "model": model_name,
                        "imbalance_strategy": strat,
                        "repeat": repeat_idx,
                        "fold": fold_idx,
                    }
                )
                within_rows.append(metrics)

    return pd.DataFrame(loho_rows), pd.DataFrame(within_rows), pd.DataFrame(dist_rows)


def run_calibration_experiments(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    fitted_loho_models: dict[tuple[str, str], Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Experiment D: Compare uncalibrated, sigmoid, and isotonic calibration on LOHO."""
    seed = int(cfg["project"]["random_seed"])
    threshold = float(cfg["evaluation"]["default_threshold"])
    n_bins = int(cfg["calibration"]["n_bins"])
    cal_cv = int(cfg["calibration"]["cv_folds"])
    min_iso = int(cfg["calibration"]["min_samples_isotonic"])
    cal_methods = cfg["calibration"]["methods"]

    cont_cols = cfg["data"]["continuous_features"]
    cat_cols = cfg["data"]["categorical_features"]
    zero_cols = cfg["preprocessing"]["zero_to_nan_features"]
    target_col = cfg["data"]["target_col"]
    site_col = cfg["data"]["site_col"]
    sites = cfg["validation"]["loho_sites"]
    models = get_available_models()

    X_all, y_all = extract_features_and_target(df, cont_cols, cat_cols, target_col)

    cal_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []

    for held_out, train_idx, test_idx in iter_loho_splits(df, site_col=site_col, sites=sites):
        X_train, y_train = X_all.iloc[train_idx], y_all[train_idx]
        X_test, y_test = X_all.iloc[test_idx], y_all[test_idx]

        for model_name in models:
            base_est = fitted_loho_models.get((held_out, model_name))
            if base_est is None:
                base_est = build_model_pipeline(
                    model_name=model_name,
                    continuous_features=cont_cols,
                    categorical_features=cat_cols,
                    zero_to_nan_features=zero_cols,
                    imbalance_strategy="none",
                    seed=seed,
                )

            for method in cal_methods:
                cal_est, status = fit_calibrated_model(
                    base_pipeline=base_est,
                    X_train=X_train,
                    y_train=y_train,
                    method=method,
                    cv_folds=cal_cv,
                    min_samples_isotonic=min_iso,
                )
                if cal_est is None:
                    cal_rows.append(
                        {
                            "held_out_hospital": held_out,
                            "model": model_name,
                            "calibration_method": method,
                            "status": status,
                        }
                    )
                    continue

                y_prob = cal_est.predict_proba(X_test)[:, 1]
                metrics = compute_classification_metrics(
                    y_test, y_prob, threshold=threshold, n_bins=n_bins
                )
                metrics.update(
                    {
                        "held_out_hospital": held_out,
                        "model": model_name,
                        "calibration_method": method,
                        "status": status,
                    }
                )
                cal_rows.append(metrics)

                prob_true, prob_pred = compute_calibration_curve_points(
                    y_test, y_prob, n_bins=n_bins
                )
                for pt, pp in zip(prob_true, prob_pred):
                    curve_rows.append(
                        {
                            "held_out_hospital": held_out,
                            "model": model_name,
                            "calibration_method": method,
                            "prob_true": float(pt),
                            "prob_pred": float(pp),
                        }
                    )

    return pd.DataFrame(cal_rows), pd.DataFrame(curve_rows)
