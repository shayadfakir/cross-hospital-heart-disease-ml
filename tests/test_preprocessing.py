"""Tests for missing-value handling, valid zero preservation, and encoding."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocessing import (
    ZeroToNanTransformer,
    build_preprocessor,
    extract_features_and_target,
)


def test_zero_to_nan_preserves_legitimate_zeros() -> None:
    df = pd.DataFrame(
        {
            "age": [55.0, 62.0],
            "trestbps": [120.0, 0.0],
            "chol": [0.0, 240.0],
            "thalach": [150.0, 130.0],
            "oldpeak": [0.0, 1.5],
            "sex": [1.0, 0.0],
            "cp": [1.0, 4.0],
            "fbs": [0.0, 1.0],
            "restecg": [0.0, 2.0],
            "exang": [0.0, 1.0],
            "slope": [1.0, 2.0],
            "ca": [0.0, 2.0],
            "thal": [3.0, 7.0],
        }
    )
    t = ZeroToNanTransformer(columns=["chol", "trestbps"])
    out = t.transform(df)
    assert np.isnan(out.loc[0, "chol"])
    assert np.isnan(out.loc[1, "trestbps"])
    # Legitimate zeros must remain 0.0
    assert out.loc[0, "oldpeak"] == 0.0
    assert out.loc[0, "fbs"] == 0.0
    assert out.loc[0, "exang"] == 0.0
    assert out.loc[0, "ca"] == 0.0


def test_preprocessor_handles_unknown_categories_and_missing() -> None:
    cont = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    cat = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
    train_df = pd.DataFrame(
        {
            "age": [50.0, 60.0, 55.0, 45.0],
            "trestbps": [120.0, 140.0, 130.0, 110.0],
            "chol": [200.0, 240.0, 0.0, 210.0],
            "thalach": [150.0, 130.0, 140.0, 160.0],
            "oldpeak": [0.0, 1.2, 0.5, 0.0],
            "sex": [1.0, 0.0, 1.0, 0.0],
            "cp": [1.0, 2.0, 3.0, 4.0],
            "fbs": [0.0, 1.0, 0.0, 0.0],
            "restecg": [0.0, 1.0, 0.0, 2.0],
            "exang": [0.0, 1.0, 0.0, 1.0],
            "slope": [1.0, 2.0, 1.0, 2.0],
            "ca": [0.0, 1.0, 0.0, np.nan],
            "thal": [3.0, 7.0, 3.0, 6.0],
        }
    )
    test_df = train_df.iloc[[0]].copy()
    test_df["cp"] = 99.0  # unseen category

    pre = build_preprocessor(cont, cat, zero_to_nan_features=["chol", "trestbps"], scale_numeric=True)
    X_tr = pre.fit_transform(train_df)
    X_te = pre.transform(test_df)
    assert not np.isnan(X_tr).any()
    assert not np.isnan(X_te).any()
    assert X_tr.shape[1] == X_te.shape[1]


def test_extract_features_excludes_target_and_hospital() -> None:
    df = pd.DataFrame(
        {
            "age": [50.0],
            "sex": [1.0],
            "num": [2],
            "target": [1],
            "hospital": ["cleveland"],
        }
    )
    X, y = extract_features_and_target(df, ["age"], ["sex"], target_col="target")
    assert list(X.columns) == ["age", "sex"]
    assert y.tolist() == [1]
