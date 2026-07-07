from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from constraintml._typing import Task
from constraintml.utils.metrics import rmse


def _to_dataframe(X: Any):
    import pandas as pd
    if isinstance(X, pd.DataFrame):
        return X.copy()
    arr = np.asarray(X)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return pd.DataFrame(arr, columns=[f"x{j}" for j in range(arr.shape[1])])


@dataclass(frozen=True)
class BaselineResult:
    name: str
    task: Task
    metrics: dict[str, float]
    predictions: np.ndarray
    proba: np.ndarray | None = None
    fit_seconds: float | None = None
    predict_seconds: float | None = None
    estimator: Any | None = None

    def to_dict(self) -> dict[str, Any]:
        data = {
            "name": self.name,
            "task": self.task,
            "metrics": dict(self.metrics),
            "predictions": self.predictions.tolist(),
            "proba": None if self.proba is None else self.proba.tolist(),
            "fit_seconds": self.fit_seconds,
            "predict_seconds": self.predict_seconds,
        }
        return data


def _preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric, make_column_selector(dtype_include=np.number)),
            ("cat", categorical, make_column_selector(dtype_exclude=np.number)),
        ],
        remainder="drop",
    )


def _classification_metrics(y_true: np.ndarray, pred: np.ndarray, proba: np.ndarray | None) -> dict[str, float]:
    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "f1_macro": float(f1_score(y_true, pred, average="macro", zero_division=0)),
    }
    if proba is not None:
        try:
            labels = np.unique(y_true)
            metrics["log_loss"] = float(log_loss(y_true, proba, labels=labels))
        except Exception:
            pass
        try:
            if proba.ndim == 2 and proba.shape[1] == 2:
                metrics["roc_auc"] = float(roc_auc_score(y_true, proba[:, 1]))
        except Exception:
            pass
    return metrics


def _regression_metrics(y_true: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": rmse(y_true, pred),
        "mae": float(mean_absolute_error(y_true, pred)),
        "r2": float(r2_score(y_true, pred)),
    }


class BaselineSuite:
    """Respectable default baseline suite for tabular ML.

    All preprocessing is inside scikit-learn Pipelines so it is fit only on
    training data and then applied to validation/test data.
    """

    def __init__(
        self,
        task: Task,
        *,
        random_state: int = 7,
        include_calibrated: bool = True,
        models: dict[str, BaseEstimator] | None = None,
    ) -> None:
        if task not in {"classification", "regression"}:
            raise ValueError("BaselineSuite supports 'classification' or 'regression'.")
        self.task = task
        self.random_state = random_state
        self.include_calibrated = include_calibrated
        self.models = models

    def default_models(self) -> dict[str, BaseEstimator]:
        if self.models is not None:
            return self.models
        if self.task == "classification":
            models: dict[str, BaseEstimator] = {
                "dummy": DummyClassifier(strategy="most_frequent"),
                "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
                "random_forest": RandomForestClassifier(
                    n_estimators=100, min_samples_leaf=2, class_weight="balanced", random_state=self.random_state
                ),
                "gradient_boosting": GradientBoostingClassifier(n_estimators=50, random_state=self.random_state),
            }
            if self.include_calibrated:
                models["calibrated_logistic"] = CalibratedClassifierCV(
                    LogisticRegression(max_iter=2000, class_weight="balanced"), cv=3
                )
            return models
        return {
            "dummy": DummyRegressor(strategy="mean"),
            "ridge": Ridge(alpha=1.0),
            "random_forest": RandomForestRegressor(
                n_estimators=100, min_samples_leaf=2, random_state=self.random_state
            ),
            "gradient_boosting": GradientBoostingRegressor(n_estimators=50, random_state=self.random_state),
        }

    def _make_pipeline(self, estimator: BaseEstimator) -> Pipeline:
        return Pipeline(steps=[("preprocess", _preprocessor()), ("model", estimator)])

    def evaluate(self, X_train: Any, y_train: Any, X_test: Any, y_test: Any) -> dict[str, BaselineResult]:
        import time

        X_train_df = _to_dataframe(X_train)
        X_test_df = _to_dataframe(X_test)
        y_test_arr = np.asarray(y_test)
        results: dict[str, BaselineResult] = {}
        for name, estimator in self.default_models().items():
            pipe = self._make_pipeline(clone(estimator))
            t0 = time.perf_counter()
            pipe.fit(X_train_df, y_train)
            fit_seconds = time.perf_counter() - t0
            t1 = time.perf_counter()
            pred = pipe.predict(X_test_df)
            predict_seconds = time.perf_counter() - t1
            proba = None
            if self.task == "classification" and hasattr(pipe, "predict_proba"):
                try:
                    proba = pipe.predict_proba(X_test_df)
                except Exception:
                    proba = None
            metrics = (
                _classification_metrics(y_test_arr, pred, proba)
                if self.task == "classification"
                else _regression_metrics(y_test_arr, pred)
            )
            results[name] = BaselineResult(
                name=name,
                task=self.task,
                metrics=metrics,
                predictions=np.asarray(pred),
                proba=None if proba is None else np.asarray(proba),
                fit_seconds=float(fit_seconds),
                predict_seconds=float(predict_seconds),
                estimator=pipe,
            )
        return results
