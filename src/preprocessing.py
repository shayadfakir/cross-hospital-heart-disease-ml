"""Leakage-safe preprocessing pipelines and feature-name mapping."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


FORBIDDEN_FEATURE_COLS = {"num", "target", "hospital", "record_id"}


class ZeroToNanTransformer(BaseEstimator, TransformerMixin):
    """Replace physiologically impossible zero values with NaN for specified columns."""

    def __init__(self, columns: list[str] | None = None) -> None:
        self.columns = columns or []

    def fit(self, X: pd.DataFrame, y: Any = None) -> "ZeroToNanTransformer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X.copy()
        for col in self.columns:
            if col in X_out.columns:
                X_out.loc[X_out[col] == 0, col] = np.nan
        return X_out

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features)
        return np.asarray(self.columns)


def extract_features_and_target(
    df: pd.DataFrame,
    continuous_features: list[str],
    categorical_features: list[str],
    target_col: str = "target",
) -> tuple[pd.DataFrame, np.ndarray]:
    """Extract X and y while strictly excluding target, original num, and hospital."""
    feature_cols = list(continuous_features) + list(categorical_features)
    overlap = set(feature_cols) & FORBIDDEN_FEATURE_COLS
    if overlap:
        raise ValueError(f"Forbidden columns detected in features: {sorted(overlap)}")

    X = df[feature_cols].copy()
    y = df[target_col].to_numpy(dtype=int)
    return X, y


def build_preprocessor(
    continuous_features: list[str],
    categorical_features: list[str],
    zero_to_nan_features: list[str] | None = None,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build a leakage-safe ColumnTransformer for continuous and categorical features."""
    zero_cols = [c for c in (zero_to_nan_features or []) if c in continuous_features]

    num_steps: list[tuple[str, Any]] = []
    if zero_cols:
        num_steps.append(("zero_to_nan", ZeroToNanTransformer(columns=zero_cols)))
    num_steps.append(("imputer", SimpleImputer(strategy="median")))
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipeline = Pipeline(steps=num_steps)

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, list(continuous_features)),
            ("cat", cat_pipeline, list(categorical_features)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def map_encoded_to_original_feature(
    encoded_names: list[str],
    continuous_features: list[str],
    categorical_features: list[str],
) -> dict[str, str]:
    """Map post-OneHotEncoder feature names back to their original clinical variable."""
    mapping: dict[str, str] = {}
    for name in encoded_names:
        if name in continuous_features:
            mapping[name] = name
            continue
        matched = None
        for cat in categorical_features:
            if name == cat or name.startswith(f"{cat}_"):
                matched = cat
                break
        mapping[name] = matched if matched is not None else name
    return mapping
