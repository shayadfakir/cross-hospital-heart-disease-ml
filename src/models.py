"""Model definitions, hyperparameter grids, and imbalance-aware pipelines."""

from __future__ import annotations

from typing import Any

import numpy as np
from imblearn.over_sampling import RandomOverSampler, SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessing import ZeroToNanTransformer, build_preprocessor

try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBClassifier = None
    XGBOOST_AVAILABLE = False


def get_available_models() -> list[str]:
    """Return list of supported ML model keys."""
    models = ["logistic_regression", "random_forest", "hist_gradient_boosting"]
    if XGBOOST_AVAILABLE:
        models.append("xgboost")
    return models


def get_dummy_baseline_models() -> list[str]:
    """Return list of trivial baseline keys (majority class and prior probability)."""
    return ["dummy_most_frequent", "dummy_prior"]


def build_estimator(
    model_name: str,
    seed: int = 42,
    class_weight_balanced: bool = False,
    scale_pos_weight: float = 1.0,
) -> Any:
    """Instantiate a scikit-learn, dummy baseline, or XGBoost classifier."""
    cw = "balanced" if class_weight_balanced else None

    if model_name == "dummy_most_frequent":
        return DummyClassifier(strategy="most_frequent", random_state=seed)
    if model_name == "dummy_prior":
        return DummyClassifier(strategy="prior", random_state=seed)

    if model_name == "logistic_regression":
        return LogisticRegression(
            max_iter=2000,
            solver="lbfgs",
            class_weight=cw,
            random_state=seed,
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=100,
            class_weight=cw,
            random_state=seed,
            n_jobs=1,
        )
    if model_name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            max_iter=100,
            class_weight=cw,
            random_state=seed,
        )
    if model_name == "xgboost":
        if not XGBOOST_AVAILABLE:
            raise ImportError("xgboost is not installed.")
        spw = scale_pos_weight if class_weight_balanced else 1.0
        return XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            scale_pos_weight=spw,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
        )
    raise ValueError(f"Unknown model_name: {model_name}")


def get_param_grid(model_name: str) -> dict[str, list[Any]]:
    """Return modest, small-data-appropriate hyperparameter grid for GridSearchCV."""
    if model_name == "logistic_regression":
        return {"model__C": [0.1, 1.0, 10.0]}
    if model_name == "random_forest":
        return {
            "model__n_estimators": [100],
            "model__max_depth": [4, 8, None],
            "model__min_samples_leaf": [1, 3],
        }
    if model_name == "hist_gradient_boosting":
        return {
            "model__max_iter": [100],
            "model__max_depth": [3, 5],
            "model__learning_rate": [0.05, 0.1],
        }
    if model_name == "xgboost":
        return {
            "model__n_estimators": [100],
            "model__max_depth": [3, 5],
            "model__learning_rate": [0.05, 0.1],
        }
    raise ValueError(f"Unknown model_name: {model_name}")


def build_model_pipeline(
    model_name: str,
    continuous_features: list[str],
    categorical_features: list[str],
    zero_to_nan_features: list[str] | None = None,
    imbalance_strategy: str = "none",
    seed: int = 42,
    scale_pos_weight: float = 1.0,
    smotenc_k_neighbors: int = 5,
) -> Pipeline | ImbPipeline:
    """Construct a leakage-safe preprocessing + resampling + model pipeline."""
    scale_numeric = model_name == "logistic_regression"
    use_class_weight = imbalance_strategy == "class_weight"
    estimator = build_estimator(
        model_name=model_name,
        seed=seed,
        class_weight_balanced=use_class_weight,
        scale_pos_weight=scale_pos_weight,
    )

    if imbalance_strategy in {"none", "class_weight"}:
        pre = build_preprocessor(
            continuous_features=continuous_features,
            categorical_features=categorical_features,
            zero_to_nan_features=zero_to_nan_features,
            scale_numeric=scale_numeric,
        )
        return Pipeline(steps=[("preprocessor", pre), ("model", estimator)])

    if imbalance_strategy == "random_oversampling":
        pre = build_preprocessor(
            continuous_features=continuous_features,
            categorical_features=categorical_features,
            zero_to_nan_features=zero_to_nan_features,
            scale_numeric=scale_numeric,
        )
        return ImbPipeline(
            steps=[
                ("preprocessor", pre),
                ("sampler", RandomOverSampler(random_state=seed)),
                ("model", estimator),
            ]
        )

    if imbalance_strategy == "smotenc":
        # Step 1: Impute only (no one-hot encoding yet) so SMOTENC operates on
        # true categorical indices and never creates fractional categories.
        zero_cols = [c for c in (zero_to_nan_features or []) if c in continuous_features]
        num_impute_steps: list[tuple[str, Any]] = []
        if zero_cols:
            num_impute_steps.append(("zero_to_nan", ZeroToNanTransformer(columns=zero_cols)))
        num_impute_steps.append(("imputer", SimpleImputer(strategy="median")))

        impute_ct = ColumnTransformer(
            transformers=[
                ("num", Pipeline(num_impute_steps), list(continuous_features)),
                ("cat", SimpleImputer(strategy="most_frequent"), list(categorical_features)),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        )

        n_num = len(continuous_features)
        n_cat = len(categorical_features)
        num_idx = list(range(n_num))
        cat_idx = list(range(n_num, n_num + n_cat))

        encode_transformers: list[tuple[str, Any, list[int]]] = []
        if scale_numeric:
            encode_transformers.append(("num_scale", StandardScaler(), num_idx))
        else:
            encode_transformers.append(("num_pass", "passthrough", num_idx))
        encode_transformers.append(
            (
                "cat_ohe",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_idx,
            )
        )
        encode_ct = ColumnTransformer(
            transformers=encode_transformers,
            remainder="drop",
            verbose_feature_names_out=False,
        )

        sampler = SMOTENC(
            categorical_features=cat_idx,
            k_neighbors=smotenc_k_neighbors,
            random_state=seed,
        )
        return ImbPipeline(
            steps=[
                ("imputer", impute_ct),
                ("sampler", sampler),
                ("encoder", encode_ct),
                ("model", estimator),
            ]
        )

    raise ValueError(f"Unsupported imbalance_strategy: {imbalance_strategy}")
