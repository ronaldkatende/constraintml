from __future__ import annotations

from typing import Any


def rmse(y_true: Any, y_pred: Any) -> float:
    """Version-compatible root mean squared error.

    scikit-learn added ``root_mean_squared_error`` in newer releases, while
    older releases use ``mean_squared_error(..., squared=False)``. This helper
    keeps ConstraintML examples and tests stable across supported versions.
    """
    try:
        from sklearn.metrics import root_mean_squared_error

        return float(root_mean_squared_error(y_true, y_pred))
    except Exception:
        from sklearn.metrics import mean_squared_error

        return float(mean_squared_error(y_true, y_pred, squared=False))
