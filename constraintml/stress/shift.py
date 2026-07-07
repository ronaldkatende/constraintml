from __future__ import annotations

import numpy as np
import pandas as pd


def temporal_split(timestamps: object, test_fraction: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Return train/test indices sorted by time."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be in (0, 1).")
    t = pd.Series(timestamps)
    order = np.argsort(t.to_numpy())
    n_test = max(1, int(round(test_fraction * len(t))))
    return order[:-n_test], order[-n_test:]


def covariate_shift_split(X: object, feature: int | str, test_fraction: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Create a simple covariate-shift split using the high tail of one feature as test."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be in (0, 1).")
    df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
    values = pd.to_numeric(df[feature], errors="coerce")
    order = np.argsort(values.fillna(values.median()).to_numpy())
    n_test = max(1, int(round(test_fraction * len(df))))
    return order[:-n_test], order[-n_test:]
