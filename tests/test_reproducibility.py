"""Tests for deterministic reproducibility and prediction output schema."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models import build_model_pipeline


def test_pipeline_reproducibility_with_fixed_seed() -> None:
    cont = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    cat = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
    rng = np.random.default_rng(7)
    n = 50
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
    y = rng.integers(0, 2, n)

    p1 = build_model_pipeline("random_forest", cont, cat, ["chol", "trestbps"], seed=42)
    p2 = build_model_pipeline("random_forest", cont, cat, ["chol", "trestbps"], seed=42)
    p1.fit(X, y)
    p2.fit(X, y)
    np.testing.assert_allclose(p1.predict_proba(X), p2.predict_proba(X))
