from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error


@dataclass(frozen=True)
class ScientificResult:
    name: str
    relative_l2: float
    predictions: np.ndarray


def relative_l2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.linalg.norm(np.asarray(y_true).reshape(-1))
    if denom == 0:
        denom = 1.0
    return float(np.linalg.norm(np.asarray(y_true).reshape(-1) - np.asarray(y_pred).reshape(-1)) / denom)


class ScientificBaselineSuite:
    """Initial scientific/sensor baselines.

    These are intentionally simple. Later versions should include POD/ridge,
    graph-smoothed baselines, and physics-residual baselines tailored to each PDE.
    """

    def mean_field(self, y_train: np.ndarray, y_test: np.ndarray) -> ScientificResult:
        pred = np.full_like(np.asarray(y_test, dtype=float), np.nanmean(y_train), dtype=float)
        return ScientificResult("mean_field", relative_l2(y_test, pred), pred)

    def pod_ridge(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        *,
        alpha: float = 1.0,
    ) -> ScientificResult:
        model = Ridge(alpha=alpha).fit(X_train, y_train)
        pred = model.predict(X_test)
        _ = mean_squared_error(y_test, pred)  # validates shape and finite metric path
        return ScientificResult("pod_ridge", relative_l2(y_test, pred), np.asarray(pred))
