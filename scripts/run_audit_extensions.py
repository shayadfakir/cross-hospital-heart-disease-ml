"""Targeted audit extensions resolving FINAL_RESEARCH_AUDIT.md items:
1. Trivial baseline comparisons (DummyClassifier most_frequent & prior).
2. 5-feature (without restecg) vs. 6-feature CAD harmonization sensitivity.
3. Leakage-safe threshold sensitivity (0.30..0.70 + training-only Youden/F1).
4. Bootstrap 95% CIs for LOHO Brier Score and ECE.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration import fit_calibrated_model
from src.data_loader import load_all_hospitals
from src.evaluation import bootstrap_multi_metric_ci, compute_classification_metrics
from src.models import (
    build_model_pipeline,
    get_available_models,
    get_dummy_baseline_models,
)
from src.multi_dataset_loader import (
    HARMONIZED_CAD_CAT,
    HARMONIZED_CAD_CONT,
    harmonize_uci_and_tehran,
    load_z_alizadeh_sani,
)
from src.preprocessing import extract_features_and_target
from src.utils import load_config, set_global_seed
from src.validation import iter_loho_splits, iter_within_hospital_splits


def run_dummy_baselines(df45: pd.DataFrame, df_harm: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Evaluate DummyClassifier (most_frequent and prior) across CV and LOHO protocols."""
    seed = int(cfg["project"]["random_seed"])
    n_splits = int(cfg["validation"]["n_splits"])
    n_repeats = int(cfg["validation"]["n_repeats"])
    threshold = float(cfg["evaluation"]["default_threshold"])
    n_bins = int(cfg["calibration"]["n_bins"])
    cont45 = cfg["data"]["continuous_features"]
    cat45 = cfg["data"]["categorical_features"]
    zero45 = cfg["preprocessing"]["zero_to_nan_features"]

    rows: list[dict[str, Any]] = []
    dummies = get_dummy_baseline_models()

    # 1. Within-hospital Cleveland 5x5 CV
    df_clev = df45[df45["hospital"] == cfg["validation"]["within_hospital_site"]].reset_index(drop=True)
    Xc, yc = extract_features_and_target(df_clev, cont45, cat45, "target")
    for dname in dummies:
        fold_m = []
        for _, _, tr_idx, te_idx in iter_within_hospital_splits(
            df_clev, target_col="target", n_splits=n_splits, n_repeats=n_repeats, seed=seed
        ):
            pipe = build_model_pipeline(dname, cont45, cat45, zero45, "none", seed=seed)
            pipe.fit(Xc.iloc[tr_idx], yc[tr_idx])
            yp = pipe.predict_proba(Xc.iloc[te_idx])[:, 1]
            fold_m.append(compute_classification_metrics(yc[te_idx], yp, threshold=threshold, n_bins=n_bins))
        fdf = pd.DataFrame(fold_m)
        rows.append(
            {
                "protocol": "within_cleveland_5x5",
                "held_out_hospital": "cleveland",
                "model": dname,
                "n_samples": int(len(df_clev)),
                "accuracy": round(float(fdf["accuracy"].mean()), 4),
                "f1": round(float(fdf["f1"].mean()), 4),
                "balanced_accuracy": round(float(fdf["balanced_accuracy"].mean()), 4),
                "roc_auc": round(float(fdf["roc_auc"].mean()), 4),
                "brier_score": round(float(fdf["brier_score"].mean()), 4),
                "ece": round(float(fdf["ece"].mean()), 4),
            }
        )

    # 2. 4-Site UCI-45 LOHO
    X45, y45 = extract_features_and_target(df45, cont45, cat45, "target")
    for held_out, tr_idx, te_idx in iter_loho_splits(df45, site_col="hospital", sites=cfg["validation"]["loho_sites"]):
        for dname in dummies:
            pipe = build_model_pipeline(dname, cont45, cat45, zero45, "none", seed=seed)
            pipe.fit(X45.iloc[tr_idx], y45[tr_idx])
            yp = pipe.predict_proba(X45.iloc[te_idx])[:, 1]
            m = compute_classification_metrics(y45[te_idx], yp, threshold=threshold, n_bins=n_bins)
            rows.append(
                {
                    "protocol": "uci45_loho_4site",
                    "held_out_hospital": held_out,
                    "model": dname,
                    "n_samples": int(len(te_idx)),
                    "accuracy": round(m["accuracy"], 4),
                    "f1": round(m["f1"], 4),
                    "balanced_accuracy": round(m["balanced_accuracy"], 4),
                    "roc_auc": round(m["roc_auc"], 4),
                    "brier_score": round(m["brier_score"], 4),
                    "ece": round(m["ece"], 4),
                }
            )

    # 3. 5-Site Harmonized CAD LOHO
    Xh, yh = extract_features_and_target(df_harm, HARMONIZED_CAD_CONT, HARMONIZED_CAD_CAT, "target")
    for held_out, tr_idx, te_idx in iter_loho_splits(
        df_harm, site_col="hospital", sites=["cleveland", "hungarian", "switzerland", "va", "tehran_2013"]
    ):
        for dname in dummies:
            pipe = build_model_pipeline(dname, HARMONIZED_CAD_CONT, HARMONIZED_CAD_CAT, ["trestbps"], "none", seed=seed)
            pipe.fit(Xh.iloc[tr_idx], yh[tr_idx])
            yp = pipe.predict_proba(Xh.iloc[te_idx])[:, 1]
            m = compute_classification_metrics(yh[te_idx], yp, threshold=threshold, n_bins=n_bins)
            rows.append(
                {
                    "protocol": "harmonized_5site_loho",
                    "held_out_hospital": held_out,
                    "model": dname,
                    "n_samples": int(len(te_idx)),
                    "accuracy": round(m["accuracy"], 4),
                    "f1": round(m["f1"], 4),
                    "balanced_accuracy": round(m["balanced_accuracy"], 4),
                    "roc_auc": round(m["roc_auc"], 4),
                    "brier_score": round(m["brier_score"], 4),
                    "ece": round(m["ece"], 4),
                }
            )

    return pd.DataFrame(rows)


def run_restecg_ablation(df_harm: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Compare 6-feature vs 5-feature (dropping restecg) across 5-site LOHO (N=1,223)."""
    seed = int(cfg["project"]["random_seed"])
    threshold = float(cfg["evaluation"]["default_threshold"])
    n_bins = int(cfg["calibration"]["n_bins"])
    sites5 = ["cleveland", "hungarian", "switzerland", "va", "tehran_2013"]
    models = get_available_models()

    schemas = {
        "6feat_with_restecg": HARMONIZED_CAD_CAT,
        "5feat_without_restecg": [c for c in HARMONIZED_CAD_CAT if c != "restecg"],
    }

    rows: list[dict[str, Any]] = []
    for schema_name, cat_cols in schemas.items():
        X, y = extract_features_and_target(df_harm, HARMONIZED_CAD_CONT, cat_cols, "target")
        for held_out, tr_idx, te_idx in iter_loho_splits(df_harm, site_col="hospital", sites=sites5):
            for model_name in models:
                pipe = build_model_pipeline(
                    model_name, HARMONIZED_CAD_CONT, cat_cols, ["trestbps"], "none", seed=seed
                )
                pipe.fit(X.iloc[tr_idx], y[tr_idx])
                yp = pipe.predict_proba(X.iloc[te_idx])[:, 1]
                m = compute_classification_metrics(y[te_idx], yp, threshold=threshold, n_bins=n_bins)
                rows.append(
                    {
                        "schema": schema_name,
                        "held_out_hospital": held_out,
                        "model": model_name,
                        "roc_auc": round(m["roc_auc"], 4),
                        "pr_auc": round(m["pr_auc"], 4),
                        "brier_score": round(m["brier_score"], 4),
                        "ece": round(m["ece"], 4),
                    }
                )
    return pd.DataFrame(rows)


def run_threshold_sensitivity(df45: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Evaluate fixed thresholds (0.30-0.70) and training-only Youden/F1 thresholds on UCI-45 LOHO."""
    seed = int(cfg["project"]["random_seed"])
    n_bins = int(cfg["calibration"]["n_bins"])
    cont45 = cfg["data"]["continuous_features"]
    cat45 = cfg["data"]["categorical_features"]
    zero45 = cfg["preprocessing"]["zero_to_nan_features"]
    sites = cfg["validation"]["loho_sites"]

    preds_path = ROOT / cfg["paths"]["predictions_dir"] / "loho_predictions.csv"
    loho_preds = pd.read_csv(preds_path)

    X45, y45 = extract_features_and_target(df45, cont45, cat45, "target")
    models = get_available_models()
    fixed_thresholds = [0.30, 0.40, 0.50, 0.60, 0.70]

    # Compute training-only thresholds (Youden's J & F1) via 5-fold OOF on the 3 training hospitals ONLY
    train_thresholds: dict[tuple[str, str], tuple[float, float]] = {}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for held_out, tr_idx, _ in iter_loho_splits(df45, site_col="hospital", sites=sites):
        X_tr, y_tr = X45.iloc[tr_idx], y45[tr_idx]
        for model_name in models:
            pipe = build_model_pipeline(model_name, cont45, cat45, zero45, "none", seed=seed)
            oof_prob = cross_val_predict(pipe, X_tr, y_tr, cv=skf, method="predict_proba")[:, 1]

            fpr, tpr, roc_th = roc_curve(y_tr, oof_prob)
            j_idx = int(np.argmax(tpr - fpr))
            th_youden = float(np.clip(roc_th[j_idx], 0.05, 0.95))

            grid_th = np.linspace(0.20, 0.80, 61)
            f1_vals = [f1_score(y_tr, (oof_prob >= t).astype(int), zero_division=0) for t in grid_th]
            th_f1 = float(grid_th[int(np.argmax(f1_vals))])
            train_thresholds[(held_out, model_name)] = (th_youden, th_f1)

    rows: list[dict[str, Any]] = []
    for (hosp, model_name), grp in loho_preds.groupby(["held_out_hospital", "model"]):
        yt = grp["y_true"].to_numpy()
        yp = grp["y_prob"].to_numpy()
        th_youden, th_f1 = train_thresholds[(str(hosp), str(model_name))]

        eval_specs = [(f"fixed_{t:.2f}", t) for t in fixed_thresholds] + [
            ("train_oof_youden", th_youden),
            ("train_oof_f1", th_f1),
        ]
        for rule_name, th_val in eval_specs:
            m = compute_classification_metrics(yt, yp, threshold=float(th_val), n_bins=n_bins)
            rows.append(
                {
                    "held_out_hospital": hosp,
                    "model": model_name,
                    "threshold_rule": rule_name,
                    "threshold_value": round(float(th_val), 4),
                    "accuracy": round(m["accuracy"], 4),
                    "precision": round(m["precision"], 4),
                    "recall": round(m["recall"], 4),
                    "specificity": round(m["specificity"], 4),
                    "f1": round(m["f1"], 4),
                    "balanced_accuracy": round(m["balanced_accuracy"], 4),
                }
            )
    return pd.DataFrame(rows)


def run_calibration_with_cis(df45: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Compute LOHO calibration metrics alongside 1,000-bootstrap 95% CIs for Brier and ECE."""
    seed = int(cfg["project"]["random_seed"])
    threshold = float(cfg["evaluation"]["default_threshold"])
    n_bins = int(cfg["calibration"]["n_bins"])
    cal_cv = int(cfg["calibration"]["cv_folds"])
    min_iso = int(cfg["calibration"]["min_samples_isotonic"])
    n_boot = int(cfg["evaluation"]["bootstrap_iterations"])
    conf = float(cfg["evaluation"]["confidence_level"])

    cont45 = cfg["data"]["continuous_features"]
    cat45 = cfg["data"]["categorical_features"]
    zero45 = cfg["preprocessing"]["zero_to_nan_features"]
    sites = cfg["validation"]["loho_sites"]
    models = get_available_models()
    X45, y45 = extract_features_and_target(df45, cont45, cat45, "target")

    import joblib

    models_dir = ROOT / cfg["paths"]["models_dir"]
    rows: list[dict[str, Any]] = []
    for held_out, tr_idx, te_idx in iter_loho_splits(df45, site_col="hospital", sites=sites):
        X_tr, y_tr = X45.iloc[tr_idx], y45[tr_idx]
        X_te, y_te = X45.iloc[te_idx], y45[te_idx]
        for model_name in models:
            model_path = models_dir / f"loho_{held_out}_{model_name}.joblib"
            if model_path.exists():
                base = joblib.load(model_path)
            else:
                base = build_model_pipeline(model_name, cont45, cat45, zero45, "none", seed=seed)
            for method in cfg["calibration"]["methods"]:
                cal_est, status = fit_calibrated_model(base, X_tr, y_tr, method, cal_cv, min_iso)
                if cal_est is None:
                    continue
                yp = cal_est.predict_proba(X_te)[:, 1]
                m = compute_classification_metrics(y_te, yp, threshold=threshold, n_bins=n_bins)
                cis = bootstrap_multi_metric_ci(
                    y_te, yp, ["brier_score", "ece"], n_boot=n_boot, confidence=conf, seed=seed
                )
                rows.append(
                    {
                        "held_out_hospital": held_out,
                        "model": model_name,
                        "calibration_method": method,
                        "n_samples": m["n_samples"],
                        "n_negative": m["n_negative"],
                        "brier_score": round(m["brier_score"], 4),
                        "brier_ci_low": round(cis["brier_score"][0], 4),
                        "brier_ci_high": round(cis["brier_score"][1], 4),
                        "ece": round(m["ece"], 4),
                        "ece_ci_low": round(cis["ece"][0], 4),
                        "ece_ci_high": round(cis["ece"][1], 4),
                        "cal_intercept": round(m["cal_intercept"], 4),
                        "cal_slope": round(m["cal_slope"], 4),
                        "small_sample_warning": "n_negative < 20 (unstable)" if m["n_negative"] < 20 else "",
                    }
                )
    return pd.DataFrame(rows)


def run_all_audit_extensions() -> dict[str, pd.DataFrame]:
    cfg = load_config()
    set_global_seed(int(cfg["project"]["random_seed"]))
    tables = ROOT / cfg["paths"]["tables_dir"]

    df45 = load_all_hospitals(cfg)
    df_teh = load_z_alizadeh_sani(cfg)
    df_harm = harmonize_uci_and_tehran(df45, df_teh)

    if (tables / "baseline_comparisons.csv").exists():
        baselines_df = pd.read_csv(tables / "baseline_comparisons.csv")
    else:
        print("Running DummyClassifier baseline comparisons...", flush=True)
        baselines_df = run_dummy_baselines(df45, df_harm, cfg)
        baselines_df.to_csv(tables / "baseline_comparisons.csv", index=False)

    if (tables / "harmonized_restecg_sensitivity.csv").exists():
        restecg_df = pd.read_csv(tables / "harmonized_restecg_sensitivity.csv")
    else:
        print("Running 5-feature (no restecg) vs 6-feature CAD harmonization sensitivity...", flush=True)
        restecg_df = run_restecg_ablation(df_harm, cfg)
        restecg_df.to_csv(tables / "harmonized_restecg_sensitivity.csv", index=False)

    if (tables / "loho_threshold_sensitivity.csv").exists():
        thresh_df = pd.read_csv(tables / "loho_threshold_sensitivity.csv")
    else:
        print("Running leakage-safe threshold sensitivity analysis (LOHO)...", flush=True)
        thresh_df = run_threshold_sensitivity(df45, cfg)
        thresh_df.to_csv(tables / "loho_threshold_sensitivity.csv", index=False)

    print("Running calibration bootstrap CIs...", flush=True)
    cal_ci_df = run_calibration_with_cis(df45, cfg)
    cal_ci_df.to_csv(tables / "calibration_loho_with_cis.csv", index=False)

    return {
        "baseline_comparisons": baselines_df,
        "harmonized_restecg_sensitivity": restecg_df,
        "loho_threshold_sensitivity": thresh_df,
        "calibration_loho_with_cis": cal_ci_df,
    }


if __name__ == "__main__":
    res = run_all_audit_extensions()
    print("\n=== DUMMY BASELINES (UCI-45 LOHO & WITHIN CLEVELAND) ===")
    print(res["baseline_comparisons"][res["baseline_comparisons"]["protocol"] != "harmonized_5site_loho"].to_string(index=False))

    print("\n=== RESTECG ABLATION (6-FEAT VS 5-FEAT, MEAN ACROSS 5 SITES & TEHRAN SPECIFICALLY) ===")
    r = res["harmonized_restecg_sensitivity"]
    print("5-Site Macro Mean:")
    print(r.groupby(["schema", "model"])[["roc_auc", "pr_auc", "brier_score", "ece"]].mean().round(4))
    print("\nTehran 2013 Held-Out:")
    print(r[r["held_out_hospital"] == "tehran_2013"].to_string(index=False))

    print("\n=== THRESHOLD SENSITIVITY (LOGISTIC REGRESSION MACRO AVG ACROSS 4 UCI-45 HOSPITALS) ===")
    t = res["loho_threshold_sensitivity"]
    print(t[t["model"] == "logistic_regression"].groupby("threshold_rule")[["threshold_value", "accuracy", "precision", "recall", "specificity", "f1", "balanced_accuracy"]].mean().round(4))

    print("\n=== CALIBRATION WITH CIs (LOGISTIC REGRESSION) ===")
    c = res["calibration_loho_with_cis"]
    print(c[c["model"] == "logistic_regression"].to_string(index=False))
