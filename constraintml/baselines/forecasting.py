from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error


@dataclass(frozen=True)
class ForecastResult:
    name: str
    horizon: int
    metrics: dict[str, float]
    predictions: np.ndarray


def _metrics(y_true: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": float(mean_squared_error(y_true, pred, squared=False)),
        "mae": float(mean_absolute_error(y_true, pred)),
    }


def make_lag_matrix(y: np.ndarray, n_lags: int) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(y, dtype=float).reshape(-1)
    if len(arr) <= n_lags:
        raise ValueError("Need more observations than n_lags.")
    X = np.column_stack([arr[i : len(arr) - n_lags + i] for i in range(n_lags)])
    target = arr[n_lags:]
    return X, target


class ForecastingBaselineSuite:
    """Simple forecasting baselines: naive, seasonal naive, ridge lag model."""

    def __init__(self, *, season_length: int | None = None, n_lags: int = 12) -> None:
        self.season_length = season_length
        self.n_lags = n_lags

    def evaluate(self, y_train: np.ndarray, y_test: np.ndarray) -> dict[str, ForecastResult]:
        y_train = np.asarray(y_train, dtype=float).reshape(-1)
        y_test = np.asarray(y_test, dtype=float).reshape(-1)
        horizon = len(y_test)
        results: dict[str, ForecastResult] = {}

        naive_pred = np.repeat(y_train[-1], horizon)
        results["naive_last_value"] = ForecastResult(
            name="naive_last_value", horizon=horizon, metrics=_metrics(y_test, naive_pred), predictions=naive_pred
        )

        if self.season_length is not None and len(y_train) >= self.season_length:
            pattern = y_train[-self.season_length :]
            seasonal_pred = np.resize(pattern, horizon)
            results["seasonal_naive"] = ForecastResult(
                name="seasonal_naive", horizon=horizon, metrics=_metrics(y_test, seasonal_pred), predictions=seasonal_pred
            )

        if len(y_train) > self.n_lags + 5:
            X_lag, target = make_lag_matrix(y_train, self.n_lags)
            model = Ridge(alpha=1.0).fit(X_lag, target)
            history = list(y_train)
            preds: list[float] = []
            for _ in range(horizon):
                x_next = np.asarray(history[-self.n_lags :], dtype=float).reshape(1, -1)
                y_next = float(model.predict(x_next)[0])
                preds.append(y_next)
                history.append(y_next)
            ridge_pred = np.asarray(preds)
            results["ridge_lag"] = ForecastResult(
                name="ridge_lag", horizon=horizon, metrics=_metrics(y_test, ridge_pred), predictions=ridge_pred
            )
        return results
