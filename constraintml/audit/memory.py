from __future__ import annotations

import numpy as np


def _as_1d_numeric(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    return arr


def autocorrelation(x: np.ndarray, max_lag: int = 20) -> np.ndarray:
    """Return sample autocorrelations for lags 1..max_lag.

    This is intentionally lightweight. For serious long-memory diagnostics,
    ConstraintML should later add Hurst/DFA/local Whittle estimators.
    """
    arr = _as_1d_numeric(x)
    if arr.size < 3:
        return np.zeros(max_lag, dtype=float)
    arr = arr - np.mean(arr)
    denom = float(np.dot(arr, arr))
    if denom <= 0:
        return np.zeros(max_lag, dtype=float)
    vals: list[float] = []
    for lag in range(1, max_lag + 1):
        if lag >= arr.size:
            vals.append(0.0)
        else:
            vals.append(float(np.dot(arr[:-lag], arr[lag:]) / denom))
    return np.asarray(vals, dtype=float)


def autocorrelation_score(x: np.ndarray, max_lag: int = 20) -> float:
    """A scalar temporal-dependence score in [0, 1] based on absolute ACF."""
    acf = np.abs(autocorrelation(x, max_lag=max_lag))
    if acf.size == 0:
        return 0.0
    return float(np.clip(np.nanmean(acf), 0.0, 1.0))


def effective_sample_size(x: np.ndarray, max_lag: int = 20) -> float:
    """Estimate effective sample size using positive autocorrelation mass.

    n_eff = n / (1 + 2 * sum positive rho_k).
    """
    arr = _as_1d_numeric(x)
    n = arr.size
    if n == 0:
        return 0.0
    acf = autocorrelation(arr, max_lag=min(max_lag, max(1, n - 1)))
    positive_mass = float(np.sum(np.maximum(acf, 0.0)))
    return float(max(1.0, n / (1.0 + 2.0 * positive_mass)))
