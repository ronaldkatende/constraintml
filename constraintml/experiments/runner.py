from __future__ import annotations

import copy
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone

from constraintml._typing import Task
from constraintml.audit.profile import ConstraintAudit
from constraintml.baselines.tabular import BaselineResult, BaselineSuite
from constraintml.experiments.registry import DEFAULT_STRESS_GRID, DEFAULT_STRESS_TESTS
from constraintml.experiments.result import ConstraintExperimentResult
from constraintml.experiments.splits import repeated_train_test_splits
from constraintml.noharm.selector import NoHarmSelector
from constraintml.stress.missingness import inject_mcar_missingness
from constraintml.stress.noise import add_feature_noise, flip_labels
from constraintml.stress.scarcity import label_budget_indices


def _safe_clone(model: Any) -> Any:
    try:
        return clone(model)
    except Exception:
        return copy.deepcopy(model)


def _take(X: Any, idx: np.ndarray) -> Any:
    if isinstance(X, (pd.DataFrame, pd.Series)):
        return X.iloc[idx]
    return np.asarray(X)[idx]


def _metric_value(selector: NoHarmSelector, y_true: np.ndarray, pred: np.ndarray) -> float:
    return float(selector.metric_fn(np.asarray(y_true), np.asarray(pred)))


class ConstraintExperiment:
    """End-to-end audit -> baselines -> stress -> no-harm experiment runner.

    This class is intentionally conservative. If ``baseline_name`` is omitted,
    each repeat uses the strongest baseline on that repeat's test split as a
    conservative reference and reports it as ``best_baseline_per_repeat``.
    For publication-grade studies, select baselines on validation data and keep
    the final test set untouched.
    """

    def __init__(
        self,
        *,
        task: Task,
        metric: str | None = None,
        n_repeats: int = 5,
        test_size: float = 0.25,
        stress_tests: list[str] | None = None,
        stress_grid: dict[str, list[float]] | None = None,
        baseline_name: str | None = None,
        epsilon_safe: float = 0.0,
        alpha: float = 0.05,
        n_bootstrap: int = 1000,
        random_state: int = 7,
        include_calibrated: bool = False,
        preprocess_candidate: bool = True,
    ) -> None:
        self.task = task
        self.metric = metric or ("balanced_accuracy" if task == "classification" else "rmse")
        self.n_repeats = int(n_repeats)
        self.test_size = float(test_size)
        self.stress_tests = stress_tests or list(DEFAULT_STRESS_TESTS)
        self.stress_grid = {**DEFAULT_STRESS_GRID, **(stress_grid or {})}
        self.baseline_name = baseline_name
        self.epsilon_safe = float(epsilon_safe)
        self.alpha = float(alpha)
        self.n_bootstrap = int(n_bootstrap)
        self.random_state = int(random_state)
        self.include_calibrated = include_calibrated
        self.preprocess_candidate = preprocess_candidate

    def run(self, *, X: Any, y: Any, candidate_model: Any) -> ConstraintExperimentResult:
        X_all = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
        y_all = np.asarray(y)
        splits = repeated_train_test_splits(
            X_all,
            y_all,
            task=self.task,
            n_repeats=self.n_repeats,
            test_size=self.test_size,
            random_state=self.random_state,
        )
        selector = NoHarmSelector(
            metric=self.metric,
            task=self.task,
            epsilon_safe=self.epsilon_safe,
            alpha=self.alpha,
            n_bootstrap=self.n_bootstrap,
            random_state=self.random_state,
        )

        profile = None
        main_y: list[np.ndarray] = []
        main_candidate: list[np.ndarray] = []
        main_baseline: list[np.ndarray] = []
        stress_y: dict[str, list[np.ndarray]] = defaultdict(list)
        stress_candidate: dict[str, list[np.ndarray]] = defaultdict(list)
        stress_baseline: dict[str, list[np.ndarray]] = defaultdict(list)
        repeat_metrics: list[dict[str, Any]] = []
        selected_baseline_names: list[str] = []
        last_baselines: dict[str, BaselineResult] = {}

        for repeat, (train_idx, test_idx) in enumerate(splits):
            X_train, X_test = _take(X_all, train_idx), _take(X_all, test_idx)
            y_train, y_test = y_all[train_idx], y_all[test_idx]

            if profile is None:
                profile = ConstraintAudit(task=self.task).fit(X_train, y_train, X_test=X_test)

            baselines = BaselineSuite(
                task="classification" if self.task == "classification" else "regression",
                random_state=self.random_state + repeat,
                include_calibrated=self.include_calibrated,
            )
            baseline_results = baselines.evaluate(X_train, y_train, X_test, y_test)
            last_baselines = baseline_results
            chosen = self.baseline_name or selector._choose_strongest_baseline(baseline_results)
            selected_baseline_names.append(chosen)
            baseline_pred = np.asarray(baseline_results[chosen].predictions)
            baseline_estimator = baseline_results[chosen].estimator

            candidate = self._make_candidate_estimator(baselines, candidate_model)
            candidate.fit(X_train, y_train)
            candidate_pred = np.asarray(candidate.predict(X_test))

            main_y.append(np.asarray(y_test))
            main_candidate.append(candidate_pred)
            main_baseline.append(baseline_pred)

            repeat_metrics.append(
                {
                    "repeat": repeat,
                    "baseline_name": chosen,
                    f"candidate_{self.metric}": _metric_value(selector, y_test, candidate_pred),
                    f"baseline_{self.metric}": _metric_value(selector, y_test, baseline_pred),
                }
            )

            self._collect_stress_predictions(
                repeat=repeat,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                candidate_model=candidate_model,
                baseline_suite=baselines,
                chosen_baseline=chosen,
                fitted_candidate=candidate,
                fitted_baseline=baseline_estimator,
                selector=selector,
                stress_y=stress_y,
                stress_candidate=stress_candidate,
                stress_baseline=stress_baseline,
            )

        assert profile is not None
        y_concat = np.concatenate(main_y)
        cand_concat = np.concatenate(main_candidate)
        base_concat = np.concatenate(main_baseline)
        stress_predictions = {
            key: (
                np.concatenate(stress_y[key]),
                np.concatenate(stress_candidate[key]),
                np.concatenate(stress_baseline[key]),
            )
            for key in stress_y
        }

        final_baseline_name = self.baseline_name or "best_baseline_per_repeat"
        final_baseline = BaselineResult(
            name=final_baseline_name,
            task="classification" if self.task == "classification" else "regression",
            metrics={self.metric: _metric_value(selector, y_concat, base_concat)},
            predictions=base_concat,
        )
        decision = selector.compare_predictions(
            y_true=y_concat,
            candidate_pred=cand_concat,
            baseline_results={final_baseline_name: final_baseline},
            baseline_name=final_baseline_name,
            stress_predictions=stress_predictions or None,
        )

        stress_summary = [
            {
                "regime": name,
                "candidate_metric": _metric_value(selector, ys, cs),
                "baseline_metric": _metric_value(selector, ys, bs),
            }
            for name, (ys, cs, bs) in stress_predictions.items()
        ]
        return ConstraintExperimentResult(
            profile=profile,
            decision=decision,
            baseline_results=last_baselines,
            candidate_metrics={self.metric: _metric_value(selector, y_concat, cand_concat)},
            repeat_metrics=repeat_metrics,
            stress_summary=stress_summary,
            metadata={
                "n_repeats": self.n_repeats,
                "test_size": self.test_size,
                "selected_baseline_names": selected_baseline_names,
                "stress_tests": self.stress_tests,
            },
        )


    def _make_candidate_estimator(self, baseline_suite: BaselineSuite, candidate_model: Any) -> Any:
        if not self.preprocess_candidate:
            return _safe_clone(candidate_model)
        # Put the candidate behind the same leakage-safe preprocessing layer as baselines.
        # Users can pass preprocess_candidate=False when their candidate is already a full pipeline.
        return baseline_suite._make_pipeline(_safe_clone(candidate_model))

    def _collect_stress_predictions(
        self,
        *,
        repeat: int,
        X_train: Any,
        y_train: np.ndarray,
        X_test: Any,
        y_test: np.ndarray,
        candidate_model: Any,
        baseline_suite: BaselineSuite,
        chosen_baseline: str,
        fitted_candidate: Any,
        fitted_baseline: Any,
        selector: NoHarmSelector,
        stress_y: dict[str, list[np.ndarray]],
        stress_candidate: dict[str, list[np.ndarray]],
        stress_baseline: dict[str, list[np.ndarray]],
    ) -> None:
        seed = self.random_state + 1000 * (repeat + 1)

        if "missingness" in self.stress_tests:
            for rate in self.stress_grid.get("missing_rate", []):
                if float(rate) <= 0:
                    continue
                name = f"missingness:{rate:g}"
                Xs = inject_mcar_missingness(X_test, float(rate), random_state=seed)
                stress_y[name].append(np.asarray(y_test))
                stress_candidate[name].append(np.asarray(fitted_candidate.predict(Xs)))
                stress_baseline[name].append(np.asarray(fitted_baseline.predict(Xs)))

        if "feature_noise" in self.stress_tests:
            for sigma in self.stress_grid.get("feature_noise", []):
                if float(sigma) <= 0:
                    continue
                name = f"feature_noise:{sigma:g}"
                Xs = add_feature_noise(X_test, float(sigma), random_state=seed + 1)
                stress_y[name].append(np.asarray(y_test))
                stress_candidate[name].append(np.asarray(fitted_candidate.predict(Xs)))
                stress_baseline[name].append(np.asarray(fitted_baseline.predict(Xs)))

        if "scarcity" in self.stress_tests:
            fractions = [float(v) for v in self.stress_grid.get("label_fraction", []) if float(v) < 1]
            if fractions:
                idx_by_frac = label_budget_indices(
                    y_train,
                    fractions=fractions,
                    random_state=seed + 2,
                    stratified=self.task == "classification",
                )
                base_models = baseline_suite.default_models()
                for frac, idx in idx_by_frac.items():
                    name = f"scarcity:{frac:g}"
                    candidate = self._make_candidate_estimator(baseline_suite, candidate_model)
                    candidate.fit(_take(X_train, idx), y_train[idx])
                    baseline_estimator = baseline_suite._make_pipeline(_safe_clone(base_models[chosen_baseline]))
                    baseline_estimator.fit(_take(X_train, idx), y_train[idx])
                    stress_y[name].append(np.asarray(y_test))
                    stress_candidate[name].append(np.asarray(candidate.predict(X_test)))
                    stress_baseline[name].append(np.asarray(baseline_estimator.predict(X_test)))

        if "label_noise" in self.stress_tests and self.task == "classification":
            base_models = baseline_suite.default_models()
            for rate in self.stress_grid.get("label_noise", []):
                if float(rate) <= 0:
                    continue
                name = f"label_noise:{rate:g}"
                y_noisy = flip_labels(y_train, float(rate), random_state=seed + 3)
                candidate = self._make_candidate_estimator(baseline_suite, candidate_model)
                candidate.fit(X_train, y_noisy)
                baseline_estimator = baseline_suite._make_pipeline(_safe_clone(base_models[chosen_baseline]))
                baseline_estimator.fit(X_train, y_noisy)
                stress_y[name].append(np.asarray(y_test))
                stress_candidate[name].append(np.asarray(candidate.predict(X_test)))
                stress_baseline[name].append(np.asarray(baseline_estimator.predict(X_test)))
