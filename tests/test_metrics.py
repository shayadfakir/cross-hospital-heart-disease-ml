"""Tests for classification metrics, ECE, and single-class edge cases."""

from __future__ import annotations

import numpy as np

from src.evaluation import compute_classification_metrics, compute_ece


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
