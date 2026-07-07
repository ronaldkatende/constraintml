from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

from constraintml._typing import Task


def repeated_train_test_splits(
    X: Any,
    y: Any,
    *,
    task: Task,
    n_repeats: int = 5,
    test_size: float = 0.25,
    random_state: int = 7,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return repeat train/test index splits."""
    y_arr = np.asarray(y)
    n = len(y_arr)
    indices = np.arange(n)
    stratify = y_arr if task == "classification" and len(np.unique(y_arr)) > 1 else None
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for r in range(n_repeats):
        train_idx, test_idx = train_test_split(
            indices,
            test_size=test_size,
            stratify=stratify,
            random_state=random_state + r,
        )
        splits.append((np.asarray(train_idx), np.asarray(test_idx)))
    return splits
