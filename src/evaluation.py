"""Classification, probability, calibration, and uncertainty evaluation metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) using uniform probability bins."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    if n == 0:
        return float("nan")

    # Match uniform [lo, hi) bins with [lo, hi] for the final bin
    bin_idx = np.floor(np.clip(y_prob, 0.0, 1.0) * n_bins).astype(int)
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)
    counts = np.bincount(bin_idx, minlength=n_bins)
    sum_true = np.bincount(bin_idx, weights=y_true, minlength=n_bins)
    sum_prob = np.bincount(bin_idx, weights=y_prob, minlength=n_bins)
    nonzero = counts > 0
    ece = np.sum(np.abs(sum_true[nonzero] - sum_prob[nonzero])) / n
    return float(ece)


def compute_calibration_intercept_slope(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_samples: int = 20,
) -> tuple[float, float]:
    """Estimate calibration intercept and slope via logistic recalibration.

    Returns (NaN, NaN) if fewer than min_samples or only one class is present.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    if len(y_true) < min_samples or len(np.unique(y_true)) < 2:
        return float("nan"), float("nan")

    clipped = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)

    try:
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        lr.fit(logits, y_true)
        slope = float(lr.coef_[0][0])
        intercept = float(lr.intercept_[0])
        return intercept, slope
    except Exception:
        return float("nan"), float("nan")


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute full suite of classification and probability metrics with single-class guards."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    n_total = int(len(y_true))
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    unique_classes = np.unique(y_true)
    two_classes = len(unique_classes) == 2

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")

    if two_classes:
        roc_auc = float(roc_auc_score(y_true, y_prob))
        pr_auc = float(average_precision_score(y_true, y_prob))
        bal_acc = float(0.5 * (sensitivity + specificity))
        cal_int, cal_slope = compute_calibration_intercept_slope(y_true, y_prob)
        note = ""
    else:
        roc_auc = float("nan")
        pr_auc = float("nan")
        bal_acc = float("nan")
        cal_int, cal_slope = float("nan"), float("nan")
        note = "Single-class evaluation subset; ROC-AUC, PR-AUC, Balanced Accuracy undefined."

    return {
        "n_samples": n_total,
        "n_positive": n_pos,
        "n_negative": n_neg,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": specificity,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": bal_acc,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "ece": compute_ece(y_true, y_prob, n_bins=n_bins),
        "cal_intercept": cal_int,
        "cal_slope": cal_slope,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "metric_note": note,
    }


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_name: str,
    n_boot: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
    threshold: float = 0.5,
) -> tuple[float, float]:
    """Compute percentile bootstrap confidence interval for a scalar metric."""
    res = bootstrap_multi_metric_ci(
        y_true=y_true,
        y_prob=y_prob,
        metric_names=[metric_name],
        n_boot=n_boot,
        confidence=confidence,
        seed=seed,
        threshold=threshold,
    )
    return res[metric_name]


def bootstrap_multi_metric_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_names: list[str],
    n_boot: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
    threshold: float = 0.5,
) -> dict[str, tuple[float, float]]:
    """Compute percentile bootstrap CIs for multiple metrics in a single pass."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    if n < 20 or len(np.unique(y_true)) < 2:
        return {m: (float("nan"), float("nan")) for m in metric_names}

    rng = np.random.default_rng(seed)
    vals: dict[str, list[float]] = {m: [] for m in metric_names}

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        ypred = (yp >= threshold).astype(int)
        for m in metric_names:
            if m == "roc_auc":
                vals[m].append(float(roc_auc_score(yt, yp)))
            elif m == "pr_auc":
                vals[m].append(float(average_precision_score(yt, yp)))
            elif m == "brier_score":
                vals[m].append(float(np.mean((yp - yt) ** 2)))
            elif m == "ece":
                vals[m].append(compute_ece(yt, yp, n_bins=10))
            elif m == "accuracy":
                vals[m].append(float(accuracy_score(yt, ypred)))
            elif m == "f1":
                vals[m].append(float(f1_score(yt, ypred, zero_division=0)))

    alpha = (1.0 - confidence) / 2.0
    out: dict[str, tuple[float, float]] = {}
    for m in metric_names:
        if len(vals[m]) < 50:
            out[m] = (float("nan"), float("nan"))
        else:
            out[m] = (float(np.quantile(vals[m], alpha)), float(np.quantile(vals[m], 1.0 - alpha)))
    return out


def paired_bootstrap_diff(
    y_true: np.ndarray,
    y_prob_a: np.ndarray,
    y_prob_b: np.ndarray,
    metric_name: str = "roc_auc",
    n_boot: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap test for metric difference (Model A - Model B)."""
    yt = np.asarray(y_true, dtype=int)
    pa = np.asarray(y_prob_a, dtype=float)
    pb = np.asarray(y_prob_b, dtype=float)
    n = len(yt)
    if n < 20 or len(np.unique(yt)) < 2:
        return {"diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_value": float("nan")}

    def _score(y: np.ndarray, p: np.ndarray) -> float:
        if metric_name == "roc_auc":
            return float(roc_auc_score(y, p))
        if metric_name == "brier_score":
            return float(brier_score_loss(y, p))
        if metric_name == "pr_auc":
            return float(average_precision_score(y, p))
        raise ValueError(f"Unsupported metric_name: {metric_name}")

    obs_diff = _score(yt, pa) - _score(yt, pb)
    rng = np.random.default_rng(seed)
    diffs: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        y_b = yt[idx]
        if len(np.unique(y_b)) < 2:
            continue
        diffs.append(_score(y_b, pa[idx]) - _score(y_b, pb[idx]))

    arr = np.asarray(diffs, dtype=float)
    alpha = (1.0 - confidence) / 2.0
    p_two_sided = float(2.0 * min(np.mean(arr <= 0), np.mean(arr >= 0)))
    return {
        "diff": float(obs_diff),
        "ci_low": float(np.quantile(arr, alpha)),
        "ci_high": float(np.quantile(arr, 1.0 - alpha)),
        "p_value": min(1.0, p_two_sided),
    }
