from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import entropy, ks_2samp
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder

from constraintml._typing import Task
from constraintml.audit.memory import autocorrelation_score, effective_sample_size
from constraintml.audit.structure import StructureFlags, infer_structure_flags


def _to_dataframe(X: Any, prefix: str = "x") -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X.copy()
    arr = np.asarray(X)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return pd.DataFrame(arr, columns=[f"{prefix}{j}" for j in range(arr.shape[1])])


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        val = float(x)
    except Exception:
        return default
    if not np.isfinite(val):
        return default
    return val


@dataclass(frozen=True)
class ConstraintProfile:
    task: Task
    n_samples: int
    n_features: int
    p_over_n: float
    missing_rate: float
    constant_feature_rate: float
    numeric_feature_rate: float
    imbalance_ratio: float | None = None
    class_entropy: float | None = None
    n_classes: int | None = None
    label_inconsistency_proxy: float | None = None
    noise_score: float | None = None
    shift_score: float | None = None
    memory_score: float | None = None
    effective_n: float | None = None
    label_budget: int | None = None
    compute_budget_seconds: float | None = None
    structure_flags: StructureFlags = field(default_factory=StructureFlags)
    warnings: list[str] = field(default_factory=list)
    severity_thresholds: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["structure_flags"] = self.structure_flags.to_dict()
        return data

    def severity(self) -> dict[str, str]:
        """Coarse, human-readable severity bands for reporting.

        These bands are diagnostic heuristics, not universal scientific thresholds.
        Override thresholds through ``ConstraintAudit(severity_config=...)``.
        """
        t = {
            "n_high": 100,
            "n_medium": 1000,
            "p_over_n_high": 1.0,
            "p_over_n_medium": 0.2,
            "missing_high": 0.2,
            "missing_medium": 0.05,
            "imbalance_high": 10.0,
            "imbalance_medium": 3.0,
            "shift_high": 0.4,
            "shift_medium": 0.15,
            "memory_high": 0.4,
            "memory_medium": 0.15,
        }
        t.update(self.severity_thresholds)
        return {
            "sample_size": "high" if self.n_samples < t["n_high"] else "medium" if self.n_samples < t["n_medium"] else "low",
            "p_over_n": "high" if self.p_over_n > t["p_over_n_high"] else "medium" if self.p_over_n > t["p_over_n_medium"] else "low",
            "missingness": "high" if self.missing_rate > t["missing_high"] else "medium" if self.missing_rate > t["missing_medium"] else "low",
            "imbalance": (
                "unknown"
                if self.imbalance_ratio is None
                else "high"
                if self.imbalance_ratio > t["imbalance_high"]
                else "medium"
                if self.imbalance_ratio > t["imbalance_medium"]
                else "low"
            ),
            "shift": (
                "unknown"
                if self.shift_score is None
                else "high"
                if self.shift_score > t["shift_high"]
                else "medium"
                if self.shift_score > t["shift_medium"]
                else "low"
            ),
            "memory": (
                "unknown"
                if self.memory_score is None
                else "high"
                if self.memory_score > t["memory_high"]
                else "medium"
                if self.memory_score > t["memory_medium"]
                else "low"
            ),
        }


def _class_entropy(y: np.ndarray) -> tuple[float, float, int]:
    vals, counts = np.unique(y, return_counts=True)
    if counts.size <= 1:
        return 0.0, float("inf"), int(counts.size)
    probs = counts / counts.sum()
    norm_entropy = float(entropy(probs) / np.log(len(probs)))
    imbalance = float(counts.max() / max(1, counts.min()))
    return norm_entropy, imbalance, int(len(vals))


def _shift_score(X_ref: pd.DataFrame, X_cur: pd.DataFrame) -> float:
    """Mean feature-wise drift score.

    Numeric columns use two-sample KS statistic. Categorical/object columns use
    Jensen-Shannon distance between empirical frequency distributions.
    """
    scores: list[float] = []
    common = [c for c in X_ref.columns if c in X_cur.columns]
    for col in common:
        a = X_ref[col]
        b = X_cur[col]
        a_num = pd.to_numeric(a, errors="coerce")
        b_num = pd.to_numeric(b, errors="coerce")
        if a_num.notna().sum() >= 5 and b_num.notna().sum() >= 5:
            try:
                stat = ks_2samp(a_num.dropna().to_numpy(), b_num.dropna().to_numpy()).statistic
                scores.append(_safe_float(stat))
                continue
            except Exception:
                pass
        cats = sorted(set(a.astype(str).dropna()).union(set(b.astype(str).dropna())))
        if not cats:
            continue
        pa = a.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
        pb = b.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
        scores.append(_safe_float(jensenshannon(pa, pb)))
    return float(np.mean(scores)) if scores else 0.0


def _label_inconsistency_proxy(X: pd.DataFrame, y: np.ndarray, task: Task) -> float | None:
    """Cheap proxy for label inconsistency.

    For classification, fit a small KNN on numeric imputed features and report
    in-sample disagreement. This is not a proof of noise; it is a screening signal.
    """
    if task != "classification" or len(y) < 20:
        return None
    Xn = X.apply(pd.to_numeric, errors="coerce")
    if Xn.notna().sum().sum() == 0:
        return None
    Xn = Xn.fillna(Xn.median(numeric_only=True)).fillna(0.0)
    if Xn.shape[1] == 0:
        return None
    encoder = LabelEncoder()
    yy = encoder.fit_transform(y)
    k = min(7, max(1, int(np.sqrt(len(yy)))))
    try:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(Xn.to_numpy(dtype=float), yy)
        pred = model.predict(Xn.to_numpy(dtype=float))
        return float(np.mean(pred != yy))
    except Exception:
        return None


class ConstraintAudit:
    """Estimate a dataset's constraint profile.

    Parameters
    ----------
    task:
        One of ``classification``, ``regression``, or ``forecasting``.
    compute_budget_seconds:
        Optional budget for reporting and stress tests.
    label_budget:
        Optional number of labels available.
    """

    def __init__(
        self,
        task: Task,
        *,
        compute_budget_seconds: float | None = None,
        label_budget: int | None = None,
        severity_config: dict[str, float] | None = None,
    ) -> None:
        self.task = task
        self.compute_budget_seconds = compute_budget_seconds
        self.label_budget = label_budget
        self.severity_config = severity_config or {}
        self.profile_: ConstraintProfile | None = None

    def fit(
        self,
        X: Any,
        y: Any | None = None,
        *,
        X_test: Any | None = None,
        timestamps: Any | None = None,
        groups: Any | None = None,
        coordinates: Any | None = None,
        graph: Any | None = None,
        physics_metadata: dict[str, Any] | None = None,
    ) -> ConstraintProfile:
        X_df = _to_dataframe(X)
        n, p = X_df.shape
        warnings: list[str] = []
        if n < 50:
            warnings.append("Very small sample size; use repeated splits and conservative intervals.")
        if p >= n:
            warnings.append("p >= n; prefer regularized or low-variance baselines.")

        missing_rate = float(X_df.isna().to_numpy().mean()) if n * p else 0.0
        constant_rate = float(np.mean([X_df[c].nunique(dropna=False) <= 1 for c in X_df.columns])) if p else 0.0
        numeric_rate = float(np.mean([pd.api.types.is_numeric_dtype(X_df[c]) for c in X_df.columns])) if p else 0.0

        imbalance_ratio = None
        class_ent = None
        n_classes = None
        noise_score = None
        if y is not None:
            y_arr = np.asarray(y)
            if self.task == "classification":
                class_ent, imbalance_ratio, n_classes = _class_entropy(y_arr)
            noise_score = _label_inconsistency_proxy(X_df, y_arr, self.task)

        shift = None
        if X_test is not None:
            shift = _shift_score(X_df, _to_dataframe(X_test))

        memory = None
        eff_n = None
        if timestamps is not None and y is not None:
            y_num = pd.to_numeric(pd.Series(y), errors="coerce").to_numpy(dtype=float)
            memory = autocorrelation_score(y_num)
            eff_n = effective_sample_size(y_num)
        elif self.task == "forecasting" and y is not None:
            y_num = pd.to_numeric(pd.Series(y), errors="coerce").to_numpy(dtype=float)
            memory = autocorrelation_score(y_num)
            eff_n = effective_sample_size(y_num)

        flags = infer_structure_flags(
            timestamps=timestamps,
            groups=groups,
            coordinates=coordinates,
            graph=graph,
            physics_metadata=physics_metadata,
        )

        profile = ConstraintProfile(
            task=self.task,
            n_samples=int(n),
            n_features=int(p),
            p_over_n=float(p / max(1, n)),
            missing_rate=missing_rate,
            constant_feature_rate=constant_rate,
            numeric_feature_rate=numeric_rate,
            imbalance_ratio=imbalance_ratio,
            class_entropy=class_ent,
            n_classes=n_classes,
            label_inconsistency_proxy=noise_score,
            noise_score=noise_score,
            shift_score=shift,
            memory_score=memory,
            effective_n=eff_n,
            label_budget=self.label_budget,
            compute_budget_seconds=self.compute_budget_seconds,
            structure_flags=flags,
            warnings=warnings,
            severity_thresholds=self.severity_config,
        )
        self.profile_ = profile
        return profile
