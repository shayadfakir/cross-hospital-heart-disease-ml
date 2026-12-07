"""Automated data leakage audit tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models import build_model_pipeline
from src.preprocessing import extract_features_and_target


def test_forbidden_columns_rejected_as_features() -> None:
    df = pd.DataFrame({"age": [50], "num": [1], "target": [1], "hospital": ["cleveland"]})
    with pytest.raises(ValueError, match="Forbidden columns"):
        extract_features_and_target(df, ["age", "num"], [], target_col="target")
    with pytest.raises(ValueError, match="Forbidden columns"):
        extract_features_and_target(df, ["age"], ["hospital"], target_col="target")


def test_preprocessing_fit_isolation_between_train_and_test() -> None:
    """Verify scaler/imputer statistics come strictly from train split, not test split."""
    cont = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    cat = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]

    rng = np.random.default_rng(42)
    n_tr, n_te = 40, 20
    train_df = pd.DataFrame(
        {
            "age": rng.normal(50, 5, n_tr),
            "trestbps": rng.normal(120, 10, n_tr),
            "chol": rng.normal(200, 20, n_tr),
            "thalach": rng.normal(150, 15, n_tr),
            "oldpeak": rng.uniform(0, 2, n_tr),
            "sex": rng.integers(0, 2, n_tr).astype(float),
            "cp": rng.integers(1, 5, n_tr).astype(float),
            "fbs": rng.integers(0, 2, n_tr).astype(float),
            "restecg": rng.integers(0, 3, n_tr).astype(float),
            "exang": rng.integers(0, 2, n_tr).astype(float),
            "slope": rng.integers(1, 4, n_tr).astype(float),
            "ca": rng.integers(0, 4, n_tr).astype(float),
            "thal": rng.choice([3.0, 6.0, 7.0], n_tr),
        }
    )
    y_tr = rng.integers(0, 2, n_tr)

    # Extreme shift in test_df should NOT affect fitted scaler mean on train_df
    test_df = train_df.iloc[:n_te].copy()
    test_df["age"] = 999.0

    pipe = build_model_pipeline(
        model_name="logistic_regression",
        continuous_features=cont,
        categorical_features=cat,
        zero_to_nan_features=["chol", "trestbps"],
        imbalance_strategy="none",
        seed=42,
    )
    pipe.fit(train_df, y_tr)
    scaler_mean_age = pipe.named_steps["preprocessor"].named_transformers_["num"].named_steps["scaler"].mean_[0]
    assert abs(scaler_mean_age - train_df["age"].mean()) < 1e-6


def test_smotenc_produces_no_fractional_categories() -> None:
    """Verify SMOTENC inside ImbPipeline preserves exact discrete categorical values."""
    cont = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    cat = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]

    rng = np.random.default_rng(42)
    n = 60
    X = pd.DataFrame(
        {
            "age": rng.normal(55, 8, n),
            "trestbps": rng.normal(130, 12, n),
            "chol": rng.normal(220, 30, n),
            "thalach": rng.normal(145, 20, n),
            "oldpeak": rng.uniform(0, 3, n),
            "sex": rng.choice([0.0, 1.0], n),
            "cp": rng.choice([1.0, 2.0, 3.0, 4.0], n),
            "fbs": rng.choice([0.0, 1.0], n),
            "restecg": rng.choice([0.0, 1.0, 2.0], n),
            "exang": rng.choice([0.0, 1.0], n),
            "slope": rng.choice([1.0, 2.0, 3.0], n),
            "ca": rng.choice([0.0, 1.0, 2.0], n),
            "thal": rng.choice([3.0, 6.0, 7.0], n),
        }
    )
    y = np.array([0] * 45 + [1] * 15)

    pipe = build_model_pipeline(
        model_name="random_forest",
        continuous_features=cont,
        categorical_features=cat,
        zero_to_nan_features=["chol", "trestbps"],
        imbalance_strategy="smotenc",
        seed=42,
    )
    X_imp = pipe.named_steps["imputer"].fit_transform(X, y)
    X_res, y_res = pipe.named_steps["sampler"].fit_resample(X_imp, y)
    assert np.sum(y_res == 1) == np.sum(y_res == 0)
    # Categorical columns are indices 5..12; every value must be integer-valued (no fractions)
    cat_vals = X_res[:, 5:]
    assert np.allclose(cat_vals, np.round(cat_vals))
