"""SHAP explainability, feature-ranking stability, and Spearman rank correlation analysis."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold

from src.models import build_model_pipeline, get_available_models
from src.preprocessing import (
    extract_features_and_target,
    map_encoded_to_original_feature,
)
from src.validation import iter_loho_splits

logger = logging.getLogger("cross_hospital_ml")


def _extract_positive_class_shap(shap_vals: Any) -> np.ndarray:
    """Normalize SHAP output across SHAP versions to 2D array (n_samples, n_features)."""
    if isinstance(shap_vals, list):
        arr = np.asarray(shap_vals[1] if len(shap_vals) > 1 else shap_vals[0])
    else:
        arr = np.asarray(shap_vals)
        if arr.ndim == 3:
            arr = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
    return arr


def compute_shap_for_pipeline(
    fitted_pipeline: Any,
    model_name: str,
    X_train: pd.DataFrame,
    X_eval: pd.DataFrame,
    continuous_features: list[str],
    categorical_features: list[str],
    max_bg: int = 100,
    seed: int = 42,
) -> tuple[np.ndarray, list[str], dict[str, str], str]:
    """Compute SHAP values on X_eval using background derived strictly from X_train."""
    import shap

    pre = fitted_pipeline.named_steps["preprocessor"]
    est = fitted_pipeline.named_steps["model"]

    X_train_t = pre.transform(X_train)
    X_eval_t = pre.transform(X_eval)
    encoded_names = list(pre.get_feature_names_out())
    feat_map = map_encoded_to_original_feature(
        encoded_names, continuous_features, categorical_features
    )

    rng = np.random.default_rng(seed)
    if len(X_train_t) > max_bg:
        bg_idx = rng.choice(len(X_train_t), size=max_bg, replace=False)
        X_bg = X_train_t[bg_idx]
    else:
        X_bg = X_train_t

    method_used = ""
    try:
        if model_name == "logistic_regression":
            explainer = shap.LinearExplainer(est, X_bg)
            raw_shap = explainer.shap_values(X_eval_t)
            method_used = "LinearExplainer"
        elif model_name in {"random_forest", "xgboost", "hist_gradient_boosting"}:
            explainer = shap.TreeExplainer(est)
            raw_shap = explainer.shap_values(X_eval_t)
            method_used = "TreeExplainer"
        else:
            raise ValueError(f"Unsupported model for SHAP: {model_name}")
        shap_2d = _extract_positive_class_shap(raw_shap)
    except Exception as exc:
        logger.warning(
            "Primary SHAP explainer failed for %s (%s); falling back to Kernel/Permutation Explainer.",
            model_name,
            exc,
        )
        explainer = shap.Explainer(lambda z: est.predict_proba(z)[:, 1], X_bg)
        exp_out = explainer(X_eval_t)
        shap_2d = np.asarray(exp_out.values)
        method_used = f"ModelAgnosticExplainer_fallback ({type(exc).__name__})"

    return shap_2d, encoded_names, feat_map, method_used


def aggregate_shap_by_original_feature(
    shap_2d: np.ndarray,
    encoded_names: list[str],
    feat_map: dict[str, str],
) -> pd.DataFrame:
    """Aggregate SHAP values across one-hot columns back to original clinical features."""
    df_shap = pd.DataFrame(shap_2d, columns=encoded_names)
    grouped: dict[str, np.ndarray] = {}
    for enc_col in encoded_names:
        orig = feat_map[enc_col]
        if orig not in grouped:
            grouped[orig] = np.zeros(len(df_shap), dtype=float)
        grouped[orig] += df_shap[enc_col].to_numpy(dtype=float)

    rows = []
    for orig, vals in grouped.items():
        rows.append(
            {
                "feature": orig,
                "mean_abs_shap": float(np.mean(np.abs(vals))),
                "mean_shap": float(np.mean(vals)),
            }
        )
    out = pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    return out


def run_explainability_analysis(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    fitted_loho_models: dict[tuple[str, str], Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Experiment E: SHAP importance, cross-hospital ranking stability, and Spearman correlations."""
    seed = int(cfg["project"]["random_seed"])
    max_bg = int(cfg["explainability"]["max_background_samples"])
    cont_cols = cfg["data"]["continuous_features"]
    cat_cols = cfg["data"]["categorical_features"]
    zero_cols = cfg["preprocessing"]["zero_to_nan_features"]
    target_col = cfg["data"]["target_col"]
    site_col = cfg["data"]["site_col"]
    sites = cfg["validation"]["loho_sites"]
    within_site = cfg["validation"]["within_hospital_site"]
    models = get_available_models()

    X_all, y_all = extract_features_and_target(df, cont_cols, cat_cols, target_col)

    loho_imp_rows: list[dict[str, Any]] = []
    shap_artifacts: dict[str, Any] = {}

    for held_out, train_idx, test_idx in iter_loho_splits(df, site_col=site_col, sites=sites):
        X_train = X_all.iloc[train_idx]
        X_test = X_all.iloc[test_idx]

        for model_name in models:
            est = fitted_loho_models.get((held_out, model_name))
            if est is None:
                continue
            shap_2d, enc_names, feat_map, method_used = compute_shap_for_pipeline(
                fitted_pipeline=est,
                model_name=model_name,
                X_train=X_train,
                X_eval=X_test,
                continuous_features=cont_cols,
                categorical_features=cat_cols,
                max_bg=max_bg,
                seed=seed,
            )
            agg = aggregate_shap_by_original_feature(shap_2d, enc_names, feat_map)
            agg["setting"] = f"LOHO_{held_out}"
            agg["held_out_hospital"] = held_out
            agg["model"] = model_name
            agg["explainer_method"] = method_used
            loho_imp_rows.extend(agg.to_dict(orient="records"))

            # Save detailed matrix for summary plots (using first-class encoded names)
            shap_artifacts[f"loho_{held_out}_{model_name}"] = {
                "shap_values": shap_2d,
                "feature_names": enc_names,
                "X_eval_transformed": est.named_steps["preprocessor"].transform(X_test),
                "explainer_method": method_used,
            }

    # Within-hospital (Cleveland) out-of-fold SHAP for comparison with LOHO
    df_within = df[df[site_col] == within_site].reset_index(drop=True)
    X_w, y_w = extract_features_and_target(df_within, cont_cols, cat_cols, target_col)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    within_imp_rows: list[dict[str, Any]] = []

    for model_name in models:
        fold_aggs: list[pd.DataFrame] = []
        method_used_last = ""
        for train_idx, test_idx in skf.split(X_w, y_w):
            pipe = build_model_pipeline(
                model_name=model_name,
                continuous_features=cont_cols,
                categorical_features=cat_cols,
                zero_to_nan_features=zero_cols,
                imbalance_strategy="none",
                seed=seed,
            )
            pipe.fit(X_w.iloc[train_idx], y_w[train_idx])
            shap_2d, enc_names, feat_map, method_used_last = compute_shap_for_pipeline(
                fitted_pipeline=pipe,
                model_name=model_name,
                X_train=X_w.iloc[train_idx],
                X_eval=X_w.iloc[test_idx],
                continuous_features=cont_cols,
                categorical_features=cat_cols,
                max_bg=max_bg,
                seed=seed,
            )
            fold_aggs.append(aggregate_shap_by_original_feature(shap_2d, enc_names, feat_map))

        combined_w = (
            pd.concat(fold_aggs, ignore_index=True)
            .groupby("feature", as_index=False)["mean_abs_shap"]
            .mean()
            .sort_values("mean_abs_shap", ascending=False)
            .reset_index(drop=True)
        )
        combined_w["rank"] = np.arange(1, len(combined_w) + 1)
        combined_w["setting"] = f"WITHIN_{within_site}"
        combined_w["held_out_hospital"] = within_site
        combined_w["model"] = model_name
        combined_w["explainer_method"] = method_used_last
        within_imp_rows.extend(combined_w.to_dict(orient="records"))

    loho_imp_df = pd.DataFrame(loho_imp_rows)
    within_imp_df = pd.DataFrame(within_imp_rows)
    all_imp = pd.concat([loho_imp_df, within_imp_df], ignore_index=True)

    # Spearman rank correlation between settings per model
    spearman_rows: list[dict[str, Any]] = []
    for model_name, grp in all_imp.groupby("model"):
        piv = grp.pivot(index="feature", columns="setting", values="mean_abs_shap")
        settings = list(piv.columns)
        for s1 in settings:
            for s2 in settings:
                rho, pval = spearmanr(piv[s1], piv[s2])
                spearman_rows.append(
                    {
                        "model": model_name,
                        "setting_1": s1,
                        "setting_2": s2,
                        "spearman_rho": float(rho),
                        "p_value": float(pval),
                    }
                )
    spearman_df = pd.DataFrame(spearman_rows)
    return loho_imp_df, within_imp_df, spearman_df, shap_artifacts
