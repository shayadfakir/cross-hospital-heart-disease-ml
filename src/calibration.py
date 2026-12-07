"""Leakage-safe probability calibration utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve


def fit_calibrated_model(
    base_pipeline: BaseEstimator,
    X_train: Any,
    y_train: np.ndarray,
    method: str,
    cv_folds: int = 5,
    min_samples_isotonic: int = 200,
) -> tuple[BaseEstimator | None, str]:
    """Fit uncalibrated, sigmoid, or isotonic calibrated model on training data only.

    Returns (fitted_model, status_note). If isotonic is requested on insufficient
    training data (< min_samples_isotonic), returns (None, reason).
    """
    if method == "uncalibrated":
        est = clone(base_pipeline)
        est.fit(X_train, y_train)
        return est, "ok"

    if method == "isotonic" and len(y_train) < min_samples_isotonic:
        return (
            None,
            f"Skipped isotonic calibration: n_train={len(y_train)} < min_samples_isotonic={min_samples_isotonic}.",
        )

    if method not in {"sigmoid", "isotonic"}:
        raise ValueError(f"Unsupported calibration method: {method}")

    cal = CalibratedClassifierCV(
        estimator=clone(base_pipeline),
        method=method,
        cv=cv_folds,
    )
    cal.fit(X_train, y_train)
    return cal, "ok"


def compute_calibration_curve_points(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute fraction of positives and mean predicted probability per bin."""
    prob_true, prob_pred = calibration_curve(
        y_true, y_prob, n_bins=n_bins, strategy="uniform"
    )
    return prob_true, prob_pred


def prior_shift_recalibrate(
    y_prob: np.ndarray,
    pi_train: float,
    pi_target: float,
) -> np.ndarray:
    """Apply Bayes-rule prior-odds adjustment for target-site prevalence shift.

    Used as an oracle sensitivity analysis (assuming target prevalence is known)
    to decompose calibration error into prevalence shift vs. covariate/concept shift.
    """
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    pi_tr = float(np.clip(pi_train, 1e-6, 1.0 - 1e-6))
    pi_te = float(np.clip(pi_target, 1e-6, 1.0 - 1e-6))

    logit_p = np.log(p / (1.0 - p))
    shift = np.log(pi_te / (1.0 - pi_te)) - np.log(pi_tr / (1.0 - pi_tr))
    adj_logit = logit_p + shift
    return 1.0 / (1.0 + np.exp(-adj_logit))
