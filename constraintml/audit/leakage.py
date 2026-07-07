from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.utils import murmurhash3_32


@dataclass(frozen=True)
class LeakageReport:
    duplicate_train_test_rows: int
    duplicate_rate_test: float
    suspicious_target_like_features: list[str]
    warnings: list[str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _to_dataframe(X: object, prefix: str = "x") -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X.copy()
    arr = np.asarray(X)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return pd.DataFrame(arr, columns=[f"{prefix}{j}" for j in range(arr.shape[1])])


def _row_hashes(df: pd.DataFrame) -> list[int]:
    # Stable enough for leakage screening; exact duplicate check is not a cryptographic operation.
    # A list is returned so duplicate test rows are counted rather than collapsed.
    filled = df.astype("string").fillna("<NA>")
    return [murmurhash3_32("||".join(row), seed=47) for row in filled.to_numpy(dtype=str)]


def check_train_test_leakage(
    X_train: object,
    X_test: object,
    y_train: object | None = None,
    *,
    corr_threshold: float = 0.999,
) -> LeakageReport:
    """Screen for obvious train-test duplicate leakage and target-like columns.

    This does not prove absence of leakage; it catches common high-risk cases.
    """
    train_df = _to_dataframe(X_train)
    test_df = _to_dataframe(X_test)

    train_hashes = set(_row_hashes(train_df))
    test_hashes = _row_hashes(test_df)
    dup_count = sum(h in train_hashes for h in test_hashes)
    duplicate_rate = dup_count / max(1, len(test_hashes))

    suspicious: list[str] = []
    if y_train is not None:
        y = np.asarray(y_train)
        if y.ndim == 1 and len(y) == len(train_df):
            for col in train_df.columns:
                series = pd.to_numeric(train_df[col], errors="coerce")
                if series.notna().sum() < max(5, 0.5 * len(series)):
                    continue
                if np.nanstd(series) == 0 or np.nanstd(y) == 0:
                    continue
                corr = np.corrcoef(series.fillna(series.mean()).to_numpy(), y)[0, 1]
                if np.isfinite(corr) and abs(corr) >= corr_threshold:
                    suspicious.append(str(col))

    warnings: list[str] = []
    if duplicate_rate > 0:
        warnings.append("Some test rows also appear in training data.")
    if suspicious:
        warnings.append("Some features are almost perfectly correlated with the target.")

    return LeakageReport(
        duplicate_train_test_rows=int(dup_count),
        duplicate_rate_test=float(duplicate_rate),
        suspicious_target_like_features=suspicious,
        warnings=warnings,
    )
