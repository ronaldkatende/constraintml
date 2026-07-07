from __future__ import annotations

from typing import Any, Literal, Protocol

import numpy as np
import pandas as pd

ArrayLike = np.ndarray | pd.DataFrame | pd.Series | list[list[float]] | list[float]
Task = Literal["classification", "regression", "forecasting"]
DecisionLabel = Literal["ACCEPT", "USE_BASELINE", "ABSTAIN"]


class Predictor(Protocol):
    def fit(self, X: Any, y: Any) -> Any: ...

    def predict(self, X: Any) -> np.ndarray: ...
