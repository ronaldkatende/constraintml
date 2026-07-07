from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


MetricFn = Callable[[np.ndarray, np.ndarray], float]


@dataclass(frozen=True)
class BootstrapInterval:
    """Paired-bootstrap interval for candidate-minus-baseline loss delta."""

    delta_mean: float
    lower: float
    upper: float
    alpha: float
    n_bootstrap: int

    @property
    def ucb(self) -> float:
        return self.upper

    @property
    def lcb(self) -> float:
        return self.lower


def _validate_inputs(
    y_true: np.ndarray, candidate_pred: np.ndarray, baseline_pred: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = np.asarray(y_true)
    cand = np.asarray(candidate_pred)
    base = np.asarray(baseline_pred)
    if not (len(y) == len(cand) == len(base)):
        raise ValueError("y_true, candidate_pred, and baseline_pred must have the same length.")
    if len(y) == 0:
        raise ValueError("Cannot bootstrap an empty sample.")
    return y, cand, base


def _loss_delta(
    y: np.ndarray,
    cand: np.ndarray,
    base: np.ndarray,
    idx: np.ndarray,
    metric_fn: MetricFn,
    greater_is_better: bool,
) -> float:
    c = float(metric_fn(y[idx], cand[idx]))
    b = float(metric_fn(y[idx], base[idx]))
    return (b - c) if greater_is_better else (c - b)


def _interval_from_deltas(deltas: np.ndarray, alpha: float, n_bootstrap: int) -> BootstrapInterval:
    lower, upper = np.quantile(deltas, [alpha / 2, 1 - alpha / 2])
    return BootstrapInterval(
        delta_mean=float(np.mean(deltas)),
        lower=float(lower),
        upper=float(upper),
        alpha=float(alpha),
        n_bootstrap=int(n_bootstrap),
    )


def paired_bootstrap_delta_ci(
    y_true: np.ndarray,
    candidate_pred: np.ndarray,
    baseline_pred: np.ndarray,
    metric_fn: MetricFn,
    *,
    greater_is_better: bool,
    alpha: float = 0.05,
    n_bootstrap: int = 2000,
    random_state: int = 7,
) -> BootstrapInterval:
    """Paired bootstrap CI for candidate-vs-baseline loss delta.

    The no-harm convention is always lower delta is better:
    - if the metric is a loss, delta = candidate_loss - baseline_loss;
    - if the metric is a score, delta = baseline_score - candidate_score.

    Therefore ``delta <= 0`` means the candidate is at least as good as baseline.
    """
    y, cand, base = _validate_inputs(y_true, candidate_pred, baseline_pred)
    n = len(y)
    rng = np.random.default_rng(random_state)
    deltas = np.empty(n_bootstrap, dtype=float)
    all_idx = np.arange(n)
    for j in range(n_bootstrap):
        idx = rng.choice(all_idx, size=n, replace=True)
        deltas[j] = _loss_delta(y, cand, base, idx, metric_fn, greater_is_better)
    return _interval_from_deltas(deltas, alpha, n_bootstrap)


def paired_stratified_bootstrap_delta_ci(
    y_true: np.ndarray,
    candidate_pred: np.ndarray,
    baseline_pred: np.ndarray,
    metric_fn: MetricFn,
    *,
    greater_is_better: bool,
    alpha: float = 0.05,
    n_bootstrap: int = 2000,
    random_state: int = 7,
) -> BootstrapInterval:
    """Stratified paired bootstrap for classification metrics.

    Each bootstrap replicate preserves the original class counts. This avoids
    degenerate resamples with missing classes, which can flood classification
    metrics such as balanced accuracy with warnings and unstable intervals.
    """
    y, cand, base = _validate_inputs(y_true, candidate_pred, baseline_pred)
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) <= 1:
        # No class stratification is possible. Fall back to the ordinary paired bootstrap.
        return paired_bootstrap_delta_ci(
            y,
            cand,
            base,
            metric_fn,
            greater_is_better=greater_is_better,
            alpha=alpha,
            n_bootstrap=n_bootstrap,
            random_state=random_state,
        )

    class_indices = [np.flatnonzero(y == cls) for cls in classes]
    rng = np.random.default_rng(random_state)
    deltas = np.empty(n_bootstrap, dtype=float)
    for j in range(n_bootstrap):
        sampled_parts = [rng.choice(idx, size=len(idx), replace=True) for idx in class_indices]
        boot_idx = np.concatenate(sampled_parts)
        rng.shuffle(boot_idx)
        deltas[j] = _loss_delta(y, cand, base, boot_idx, metric_fn, greater_is_better)
    return _interval_from_deltas(deltas, alpha, n_bootstrap)
