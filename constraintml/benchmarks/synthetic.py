from __future__ import annotations

import numpy as np
from sklearn.datasets import make_classification, make_regression

from constraintml.stress.missingness import inject_mcar_missingness
from constraintml.stress.noise import flip_labels


def make_constrained_classification(
    *,
    n_samples: int = 500,
    n_features: int = 20,
    imbalance: float = 0.85,
    missing_rate: float = 0.0,
    label_noise: float = 0.0,
    random_state: int = 7,
):
    weights = [imbalance, 1 - imbalance] if 0.5 <= imbalance < 1 else None
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=max(2, n_features // 3),
        n_redundant=max(0, n_features // 10),
        weights=weights,
        random_state=random_state,
    )
    if missing_rate > 0:
        X = inject_mcar_missingness(X, missing_rate, random_state=random_state)
    if label_noise > 0:
        y = flip_labels(y, label_noise, random_state=random_state)
    return X, y


def make_constrained_regression(
    *,
    n_samples: int = 500,
    n_features: int = 20,
    noise: float = 10.0,
    missing_rate: float = 0.0,
    random_state: int = 7,
):
    X, y = make_regression(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=max(2, n_features // 3),
        noise=noise,
        random_state=random_state,
    )
    if missing_rate > 0:
        X = inject_mcar_missingness(X, missing_rate, random_state=random_state)
    return X, y


def make_persistent_series(n: int = 300, phi: float = 0.8, sigma: float = 1.0, *, random_state: int = 7) -> np.ndarray:
    rng = np.random.default_rng(random_state)
    y = np.zeros(n, dtype=float)
    eps = rng.normal(0.0, sigma, size=n)
    for t in range(1, n):
        y[t] = phi * y[t - 1] + eps[t]
    return y
