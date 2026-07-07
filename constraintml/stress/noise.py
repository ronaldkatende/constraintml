from __future__ import annotations

import numpy as np
import pandas as pd


def add_feature_noise(X: object, sigma: float = 0.1, *, random_state: int = 7) -> object:
    """Add Gaussian noise to numeric features; leave non-numeric columns unchanged."""
    if sigma < 0:
        raise ValueError("sigma must be non-negative.")
    rng = np.random.default_rng(random_state)
    if isinstance(X, pd.DataFrame):
        df = X.copy()
        numeric_cols = df.select_dtypes(include=np.number).columns
        noise = rng.normal(0.0, sigma, size=(len(df), len(numeric_cols)))
        df.loc[:, numeric_cols] = df.loc[:, numeric_cols].to_numpy(dtype=float) + noise
        return df
    arr = np.asarray(X, dtype=float).copy()
    return arr + rng.normal(0.0, sigma, size=arr.shape)


def flip_labels(y: np.ndarray, rate: float = 0.05, *, random_state: int = 7) -> np.ndarray:
    """Randomly flip classification labels."""
    if not 0 <= rate <= 1:
        raise ValueError("rate must be in [0, 1].")
    rng = np.random.default_rng(random_state)
    y_arr = np.asarray(y).copy()
    classes = np.unique(y_arr)
    if len(classes) < 2:
        return y_arr
    n_flip = int(round(rate * len(y_arr)))
    idx = rng.choice(np.arange(len(y_arr)), size=n_flip, replace=False)
    for i in idx:
        choices = classes[classes != y_arr[i]]
        y_arr[i] = rng.choice(choices)
    return y_arr
