from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
)

from constraintml._typing import Task
from constraintml.baselines.tabular import BaselineResult
from constraintml.noharm.decision import Decision
from constraintml.noharm.uncertainty import (
    BootstrapInterval,
    paired_bootstrap_delta_ci,
    paired_stratified_bootstrap_delta_ci,
)
from constraintml.utils.metrics import rmse


_CLASSIFICATION_METRICS = {"accuracy", "balanced_accuracy", "f1_macro"}


def _metric_lookup(name: str) -> tuple[Callable[[np.ndarray, np.ndarray], float], bool]:
    if name == "accuracy":
        return lambda y, p: float(accuracy_score(y, p)), True
    if name == "balanced_accuracy":
        return lambda y, p: float(balanced_accuracy_score(y, p)), True
    if name == "f1_macro":
        return lambda y, p: float(f1_score(y, p, average="macro", zero_division=0)), True
    if name == "rmse":
        return lambda y, p: rmse(y, p), False
    if name == "mae":
        return lambda y, p: float(mean_absolute_error(y, p)), False
    if name == "r2":
        return lambda y, p: float(r2_score(y, p)), True
    raise ValueError(f"Unknown metric: {name}")


class NoHarmSelector:
    """No-harm accept/reject/abstain selector.

    Decision convention: bootstrap delta is always expressed as candidate loss
    minus baseline loss. For score metrics, this is converted internally as
    baseline_score - candidate_score. So lower is always better.
    """

    def __init__(
        self,
        *,
        metric: str = "balanced_accuracy",
        task: Task | None = None,
        greater_is_better: bool | None = None,
        epsilon_safe: float = 0.0,
        alpha: float = 0.05,
        n_bootstrap: int = 2000,
        random_state: int = 7,
        stratified_bootstrap: bool | str = "auto",
    ) -> None:
        metric_fn, default_greater = _metric_lookup(metric)
        self.metric = metric
        self.metric_fn = metric_fn
        self.task = task
        self.greater_is_better = default_greater if greater_is_better is None else greater_is_better
        self.epsilon_safe = float(epsilon_safe)
        self.alpha = float(alpha)
        self.n_bootstrap = int(n_bootstrap)
        self.random_state = int(random_state)
        self.stratified_bootstrap = stratified_bootstrap

    def classify_intervals(self, intervals: Mapping[str, BootstrapInterval]) -> tuple[str, str]:
        """Classify a set of main/stress intervals using no-harm logic.

        ACCEPT: every upper bound is within the safety margin.
        USE_BASELINE: at least one lower bound is beyond the safety margin.
        ABSTAIN: neither condition is conclusive.
        """
        if not intervals:
            raise ValueError("At least one interval is required.")
        max_ucb = max(interval.upper for interval in intervals.values())
        max_lcb = max(interval.lower for interval in intervals.values())
        if max_ucb <= self.epsilon_safe:
            return "ACCEPT", "All main/stress upper bounds satisfy the no-harm safety margin."
        if max_lcb > self.epsilon_safe:
            return "USE_BASELINE", "At least one regime is clearly worse than the baseline beyond the safety margin."
        return "ABSTAIN", "Uncertainty overlaps the safety threshold; collect more data or keep the baseline."

    def classify_interval(self, interval: BootstrapInterval) -> tuple[str, str]:
        return self.classify_intervals({"main": interval})

    def _use_stratified(self) -> bool:
        if self.stratified_bootstrap == "auto":
            return self.task == "classification" or self.metric in _CLASSIFICATION_METRICS
        return bool(self.stratified_bootstrap)

    def _bootstrap_interval(
        self,
        y_true: np.ndarray,
        candidate_pred: np.ndarray,
        baseline_pred: np.ndarray,
        *,
        random_state: int | None = None,
    ) -> BootstrapInterval:
        fn = paired_stratified_bootstrap_delta_ci if self._use_stratified() else paired_bootstrap_delta_ci
        return fn(
            np.asarray(y_true),
            np.asarray(candidate_pred),
            np.asarray(baseline_pred),
            self.metric_fn,
            greater_is_better=self.greater_is_better,
            alpha=self.alpha,
            n_bootstrap=self.n_bootstrap,
            random_state=self.random_state if random_state is None else random_state,
        )

    def compare_predictions(
        self,
        *,
        y_true: np.ndarray,
        candidate_pred: np.ndarray,
        baseline_results: Mapping[str, BaselineResult],
        baseline_name: str | None = None,
        stress_predictions: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    ) -> Decision:
        """Compare candidate predictions against a selected baseline.

        Parameters
        ----------
        stress_predictions:
            Optional mapping from stress regime name to
            ``(y_true_s, candidate_pred_s, baseline_pred_s)``.
        """
        if not baseline_results:
            raise ValueError("baseline_results cannot be empty.")
        if baseline_name is None:
            baseline_name = self._choose_strongest_baseline(baseline_results)
        if baseline_name not in baseline_results:
            raise KeyError(f"Unknown baseline_name: {baseline_name}")
        baseline_pred = baseline_results[baseline_name].predictions
        interval = self._bootstrap_interval(y_true, candidate_pred, baseline_pred)

        stress_intervals: dict[str, BootstrapInterval] = {}
        if stress_predictions:
            for i, (regime, (ys, cs, bs)) in enumerate(stress_predictions.items(), start=1):
                stress_intervals[regime] = self._bootstrap_interval(
                    ys, cs, bs, random_state=self.random_state + i
                )

        all_intervals = {"main": interval, **stress_intervals}
        label, rationale = self.classify_intervals(all_intervals)
        if stress_intervals:
            rationale += " The final decision uses all main and stress-regime intervals."
        return Decision(
            label=label,  # type: ignore[arg-type]
            metric=self.metric,
            baseline_name=baseline_name,
            epsilon_safe=self.epsilon_safe,
            interval=interval,
            stress_intervals=stress_intervals,
            rationale=rationale,
        )

    def _choose_strongest_baseline(self, baseline_results: Mapping[str, BaselineResult]) -> str:
        candidates = []
        for name, result in baseline_results.items():
            if self.metric not in result.metrics:
                continue
            value = result.metrics[self.metric]
            candidates.append((name, value))
        if not candidates:
            raise ValueError(f"Metric {self.metric!r} not found in baseline results.")
        if self.greater_is_better:
            return max(candidates, key=lambda item: item[1])[0]
        return min(candidates, key=lambda item: item[1])[0]
