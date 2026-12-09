"""Tests for classification metrics, ECE, and single-class edge cases."""

from __future__ import annotations

import numpy as np

from src.calibration import prior_shift_recalibrate
from src.evaluation import compute_classification_metrics, compute_ece, paired_bootstrap_diff


def test_metrics_perfect_predictions() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9])
    m = compute_classification_metrics(y_true, y_prob, threshold=0.5)
    assert m["accuracy"] == 1.0
    assert m["roc_auc"] == 1.0
    assert m["pr_auc"] == 1.0
    assert m["sensitivity"] if "sensitivity" in m else m["recall"] == 1.0
    assert m["specificity"] == 1.0
    assert m["brier_score"] < 0.05


def test_single_class_edge_case_returns_nan_for_auc() -> None:
    y_true = np.array([1, 1, 1, 1])
    y_prob = np.array([0.6, 0.7, 0.8, 0.9])
    m = compute_classification_metrics(y_true, y_prob, threshold=0.5)
    assert np.isnan(m["roc_auc"])
    assert np.isnan(m["pr_auc"])
    assert np.isnan(m["balanced_accuracy"])
    assert "Single-class" in m["metric_note"]


def test_ece_bounds() -> None:
    y_true = np.array([0, 1, 0, 1, 1, 0])
    y_prob = np.array([0.1, 0.9, 0.2, 0.8, 0.7, 0.3])
    ece = compute_ece(y_true, y_prob, n_bins=5)
    assert 0.0 <= ece <= 1.0


def test_prior_shift_recalibrate_increases_probs_when_target_prevalence_higher() -> None:
    p = np.array([0.2, 0.5, 0.8])
    adj = prior_shift_recalibrate(p, pi_train=0.4, pi_target=0.9)
    assert np.all(adj > p)
    assert np.all((adj > 0.0) & (adj < 1.0))


def test_paired_bootstrap_diff_identical_models_zero_diff() -> None:
    rng = np.random.default_rng(42)
    yt = rng.integers(0, 2, 60)
    yp = rng.uniform(0.1, 0.9, 60)
    res = paired_bootstrap_diff(yt, yp, yp, metric_name="roc_auc", n_boot=100, seed=42)
    assert res["diff"] == 0.0


def test_dummy_baseline_pipelines_fit_and_predict() -> None:
    import pandas as pd
    from src.models import build_model_pipeline, get_dummy_baseline_models

    df = pd.DataFrame({"age": [40.0, 50.0, 60.0, 70.0], "sex": [0.0, 1.0, 1.0, 0.0]})
    y = np.array([0, 1, 1, 1])
    for dname in get_dummy_baseline_models():
        pipe = build_model_pipeline(dname, ["age"], ["sex"], [], "none", seed=42)
        pipe.fit(df, y)
        probs = pipe.predict_proba(df)[:, 1]
        assert probs.shape == (4,)
        assert np.all((probs >= 0.0) & (probs <= 1.0))
