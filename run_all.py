"""End-to-end reproducible research pipeline for cross-hospital-heart-disease-ml."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.download_data import download_uci_heart_disease
from scripts.run_advanced_analysis import run_advanced_analyses
from scripts.run_audit_extensions import run_all_audit_extensions
from scripts.validate_data import validate_and_export
from src.data_loader import load_all_hospitals
from src.explainability import run_explainability_analysis
from src.multi_dataset_experiments import run_all_multi_dataset_experiments
from src.multi_dataset_visualization import generate_multi_dataset_figures
from src.subgroup_analysis import run_subgroup_analysis
from src.training import (
    run_calibration_experiments,
    run_imbalance_experiments,
    run_loho_experiments,
    run_within_hospital_experiments,
)
from src.utils import (
    ensure_dir,
    get_environment_info,
    load_config,
    save_json,
    set_global_seed,
    setup_logging,
)
from src.visualization import generate_all_figures


def main(force: bool = False) -> None:
    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    set_global_seed(seed)

    logs_dir = ensure_dir(ROOT / cfg["paths"]["logs_dir"])
    tables_dir = ensure_dir(ROOT / cfg["paths"]["tables_dir"])
    preds_dir = ensure_dir(ROOT / cfg["paths"]["predictions_dir"])
    models_dir = ensure_dir(ROOT / cfg["paths"]["models_dir"])
    figures_dir = ensure_dir(ROOT / cfg["paths"]["figures_dir"])

    logger = setup_logging(logs_dir / "pipeline.log")
    logger.info("Starting cross-hospital-heart-disease-ml pipeline (seed=%d, force=%s)", seed, force)
    save_json(get_environment_info(), logs_dir / "environment.json")

    # Stage 1: Download official UCI dataset
    logger.info("Stage 1/9: Downloading / verifying official UCI Heart Disease dataset")
    download_meta = download_uci_heart_disease(force=force)

    # Stage 2: Validate dataset & export EDA/missingness/zero/duplicate audit tables
    logger.info("Stage 2/9: Validating schema, missingness, zeros, and duplicates")
    validate_and_export()
    df = load_all_hospitals(cfg)
    hospital_summary = pd.read_csv(tables_dir / "dataset_hospital_summary.csv")
    missing_summary = pd.read_csv(tables_dir / "missingness_by_hospital.csv")

    # Stage 3: Experiment A — Within-Hospital Validation (Cleveland 5x5 CV)
    within_summary_path = tables_dir / "within_hospital_summary.csv"
    within_folds_path = tables_dir / "within_hospital_folds.csv"
    within_preds_path = preds_dir / "within_hospital_predictions.csv"
    if not force and within_summary_path.exists() and within_folds_path.exists() and within_preds_path.exists():
        logger.info("Stage 3/9: Loading cached Within-Hospital CV results")
        within_summary = pd.read_csv(within_summary_path)
    else:
        logger.info("Stage 3/9: Running Within-Hospital 5x5 Stratified CV (Cleveland)")
        within_folds, within_summary, within_preds = run_within_hospital_experiments(df, cfg)
        within_folds.to_csv(within_folds_path, index=False)
        within_summary.to_csv(within_summary_path, index=False)
        within_preds.to_csv(within_preds_path, index=False)

    # Stage 4: Experiment B — Leave-One-Hospital-Out (LOHO)
    loho_path = tables_dir / "loho_results.csv"
    loho_summary_path = tables_dir / "loho_summary.csv"
    loho_preds_path = preds_dir / "loho_predictions.csv"
    fitted_loho_models = {}
    if not force and loho_path.exists() and loho_summary_path.exists() and loho_preds_path.exists():
        logger.info("Stage 4/9: Loading cached LOHO results & models")
        loho_df = pd.read_csv(loho_path)
        loho_preds = pd.read_csv(loho_preds_path)
        for p in models_dir.glob("loho_*.joblib"):
            # filename format: loho_<hospital>_<model_name>.joblib
            stem = p.stem[len("loho_") :]
            hosp, mname = stem.split("_", 1)
            fitted_loho_models[(hosp, mname)] = joblib.load(p)
    else:
        logger.info("Stage 4/9: Running Leave-One-Hospital-Out (LOHO) experiments")
        loho_df, loho_summary, loho_preds, fitted_loho_models = run_loho_experiments(df, cfg)
        loho_df.to_csv(loho_path, index=False)
        loho_summary.to_csv(loho_summary_path, index=False)
        loho_preds.to_csv(loho_preds_path, index=False)

    # Stage 5: Experiment C — Class Imbalance
    imb_loho_path = tables_dir / "imbalance_loho_results.csv"
    imb_within_path = tables_dir / "imbalance_within_results.csv"
    imb_dist_path = tables_dir / "imbalance_distributions.csv"
    if not force and imb_loho_path.exists() and imb_within_path.exists() and imb_dist_path.exists():
        logger.info("Stage 5/9: Loading cached Class Imbalance results")
        imb_dist = pd.read_csv(imb_dist_path)
    else:
        logger.info("Stage 5/9: Running Class Imbalance experiments")
        imb_loho, imb_within, imb_dist = run_imbalance_experiments(df, cfg)
        imb_loho.to_csv(imb_loho_path, index=False)
        imb_within.to_csv(imb_within_path, index=False)
        imb_dist.to_csv(imb_dist_path, index=False)

    # Stage 6: Experiment D — Calibration
    cal_path = tables_dir / "calibration_results.csv"
    cal_curves_path = tables_dir / "calibration_curves.csv"
    if not force and cal_path.exists() and cal_curves_path.exists():
        logger.info("Stage 6/9: Loading cached Calibration results")
        cal_df = pd.read_csv(cal_path)
        cal_curves = pd.read_csv(cal_curves_path)
    else:
        logger.info("Stage 6/9: Running Calibration experiments (uncalibrated, sigmoid, isotonic)")
        cal_df, cal_curves = run_calibration_experiments(df, cfg, fitted_loho_models)
        cal_df.to_csv(cal_path, index=False)
        cal_curves.to_csv(cal_curves_path, index=False)

    # Stage 7: Experiment E — Explainability & Feature Stability
    loho_imp_path = tables_dir / "feature_importance_loho.csv"
    within_imp_path = tables_dir / "feature_importance_within.csv"
    spearman_path = tables_dir / "feature_ranking_spearman.csv"
    shap_cache_path = models_dir / "shap_artifacts.joblib"
    if (
        not force
        and loho_imp_path.exists()
        and within_imp_path.exists()
        and spearman_path.exists()
        and shap_cache_path.exists()
    ):
        logger.info("Stage 7/9: Loading cached SHAP Explainability results")
        loho_imp = pd.read_csv(loho_imp_path)
        within_imp = pd.read_csv(within_imp_path)
        spearman_df = pd.read_csv(spearman_path)
        shap_artifacts = joblib.load(shap_cache_path)
    else:
        logger.info("Stage 7/9: Running SHAP Explainability & Feature Stability analysis")
        loho_imp, within_imp, spearman_df, shap_artifacts = run_explainability_analysis(
            df, cfg, fitted_loho_models
        )
        loho_imp.to_csv(loho_imp_path, index=False)
        within_imp.to_csv(within_imp_path, index=False)
        spearman_df.to_csv(spearman_path, index=False)
        joblib.dump(shap_artifacts, shap_cache_path)

    # Stage 8: Exploratory Subgroup Analysis
    subgroup_path = tables_dir / "subgroup_results.csv"
    if not force and subgroup_path.exists():
        logger.info("Stage 8/9: Loading cached Subgroup results")
        subgroup_df = pd.read_csv(subgroup_path)
    else:
        logger.info("Stage 8/9: Running Exploratory Subgroup Analysis")
        subgroup_df = run_subgroup_analysis(loho_preds, cfg)
        subgroup_df.to_csv(subgroup_path, index=False)

    # Stage 8b: Prevalence-Shift Recalibration Sensitivity & Paired Bootstrap Tests
    if (
        not force
        and (tables_dir / "prevalence_shift_calibration_analysis.csv").exists()
        and (tables_dir / "model_paired_comparisons.csv").exists()
    ):
        logger.info("Stage 8b/9: Loading cached Prevalence-Shift Sensitivity & Paired Bootstrap results")
    else:
        logger.info("Stage 8b/9: Running Prevalence-Shift Sensitivity & Paired Bootstrap Tests")
        run_advanced_analyses()

    # Stage 8c: Multi-Dataset Benchmark & Cross-Era Experiments
    multi_keys = [
        "multi_cohort_summary",
        "harmonized_5site_loho",
        "cross_era_tehran_calibration",
        "cross_era_reverse_tehran_to_uci45",
        "heart_failure_time_leakage_ablation",
        "multi_dataset_benchmark",
        "multi_dataset_imbalance",
        "multi_dataset_shap",
        "minimal_age_bp_transfer",
    ]
    if not force and all((tables_dir / f"{k}.csv").exists() for k in multi_keys):
        logger.info("Stage 8c/9: Loading cached Multi-Dataset experiment results")
        multi_results = {k: pd.read_csv(tables_dir / f"{k}.csv") for k in multi_keys}
    else:
        logger.info("Stage 8c/9: Running Multi-Dataset & Cross-Era Transfer Experiments")
        multi_results = run_all_multi_dataset_experiments(df, cfg)
        for k, mdf in multi_results.items():
            mdf.to_csv(tables_dir / f"{k}.csv", index=False)

    # Stage 8d: Audit Extensions (Dummy baselines, restecg ablation, threshold sensitivity, calibration CIs)
    audit_keys = [
        "baseline_comparisons",
        "harmonized_restecg_sensitivity",
        "loho_threshold_sensitivity",
        "calibration_loho_with_cis",
    ]
    if not force and all((tables_dir / f"{k}.csv").exists() for k in audit_keys):
        logger.info("Stage 8d/9: Loading cached Audit Extension results")
    else:
        logger.info("Stage 8d/9: Running Audit Extensions (Baselines, restecg ablation, thresholds, calibration CIs)")
        run_all_audit_extensions()

    # Stage 9: Publication-quality Figures
    logger.info("Stage 9/9: Generating publication-quality PNG & PDF figures")
    created_figs = generate_all_figures(
        df_raw=df,
        hospital_summary=hospital_summary,
        missing_summary=missing_summary,
        within_summary=within_summary,
        loho_df=loho_df,
        loho_preds=loho_preds,
        cal_df=cal_df,
        cal_curves=cal_curves,
        imbalance_dist=imb_dist,
        loho_imp=loho_imp,
        within_imp=within_imp,
        spearman_df=spearman_df,
        subgroup_df=subgroup_df,
        shap_artifacts=shap_artifacts,
        figures_dir=figures_dir,
    )
    created_multi_figs = generate_multi_dataset_figures(
        cohort_summary=multi_results["multi_cohort_summary"],
        loho_13feat=loho_df,
        loho5_6feat=multi_results["harmonized_5site_loho"],
        tehran_cal=multi_results["cross_era_tehran_calibration"],
        hf_ablation=multi_results["heart_failure_time_leakage_ablation"],
        multi_bench=multi_results["multi_dataset_benchmark"],
        within_cleveland=within_summary,
        multi_shap=multi_results["multi_dataset_shap"],
        figures_dir=figures_dir,
    )
    created_figs.extend(created_multi_figs)

    save_json(
        {
            "dataset_metadata": download_meta,
            "uci45_rows": int(len(df)),
            "total_patients_all_cohorts": int(multi_results["multi_cohort_summary"]["n_observations"].sum()),
            "figures_generated": created_figs,
        },
        logs_dir / "run_summary.json",
    )
    logger.info("Pipeline completed successfully. Generated %d figure sets.", len(created_figs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run cross-hospital heart disease ML pipeline.")
    parser.add_argument("--force", action="store_true", help="Re-run all stages ignoring cache.")
    args = parser.parse_args()
    main(force=args.force)
