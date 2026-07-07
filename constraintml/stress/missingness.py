from __future__ import annotations

import numpy as np
import pandas as pd


def _copy_like(X: object) -> tuple[pd.DataFrame, bool]:
    if isinstance(X, pd.DataFrame):
        return X.copy(), True
    arr = np.asarray(X)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return pd.DataFrame(arr), False


def _return_like(df: pd.DataFrame, was_df: bool) -> pd.DataFrame | np.ndarray:
    return df if was_df else df.to_numpy()


def inject_mcar_missingness(X: object, rate: float, *, random_state: int = 7) -> pd.DataFrame | np.ndarray:
    """Inject missing completely at random into a copy of X."""
    if not 0 <= rate <= 1:
        raise ValueError("rate must be in [0, 1].")
    rng = np.random.default_rng(random_state)
    df, was_df = _copy_like(X)
    mask = rng.random(df.shape) < rate
    return _return_like(df.mask(mask), was_df)


def inject_block_missingness(
    X: object,
    *,
    row_rate: float = 0.1,
    col_rate: float = 0.2,
    random_state: int = 7,
) -> pd.DataFrame | np.ndarray:
    """Inject block missingness into a copy of X."""
    if not 0 <= row_rate <= 1 or not 0 <= col_rate <= 1:
        raise ValueError("row_rate and col_rate must be in [0, 1].")
    rng = np.random.default_rng(random_state)
    df, was_df = _copy_like(X)
    n_rows = max(1, int(round(row_rate * len(df))))
    n_cols = max(1, int(round(col_rate * df.shape[1])))
    rows = rng.choice(df.index.to_numpy(), size=min(n_rows, len(df)), replace=False)
    cols = rng.choice(df.columns.to_numpy(), size=min(n_cols, df.shape[1]), replace=False)
    df.loc[rows, cols] = np.nan
    return _return_like(df, was_df)
