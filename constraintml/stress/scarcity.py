from __future__ import annotations

import numpy as np


def label_budget_indices(
    y: np.ndarray,
    fractions: list[float] | tuple[float, ...] = (0.05, 0.1, 0.2, 0.5, 1.0),
    *,
    random_state: int = 7,
    stratified: bool = True,
) -> dict[float, np.ndarray]:
    """Return training indices for label-budget stress regimes."""
    rng = np.random.default_rng(random_state)
    y_arr = np.asarray(y)
    n = len(y_arr)
    out: dict[float, np.ndarray] = {}
    for frac in fractions:
        if not 0 < frac <= 1:
            raise ValueError("fractions must lie in (0, 1].")
        k = max(1, int(round(frac * n)))
        if stratified and len(np.unique(y_arr)) < min(20, n):
            selected: list[int] = []
            for cls in np.unique(y_arr):
                cls_idx = np.flatnonzero(y_arr == cls)
                cls_k = max(1, int(round(frac * len(cls_idx))))
                selected.extend(rng.choice(cls_idx, size=min(cls_k, len(cls_idx)), replace=False).tolist())
            if len(selected) > k:
                selected = rng.choice(np.asarray(selected), size=k, replace=False).tolist()
            idx = np.asarray(selected, dtype=int)
        else:
            idx = rng.choice(np.arange(n), size=k, replace=False)
        out[float(frac)] = np.sort(idx)
    return out
