import warnings

import numpy as np
from sklearn.metrics import balanced_accuracy_score

from constraintml.noharm.uncertainty import paired_stratified_bootstrap_delta_ci


def test_stratified_bootstrap_preserves_class_metrics_without_warning_flood():
    y = np.array([0] * 18 + [1] * 2)
    cand = y.copy()
    base = np.zeros_like(y)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        interval = paired_stratified_bootstrap_delta_ci(
            y,
            cand,
            base,
            lambda yt, yp: float(balanced_accuracy_score(yt, yp)),
            greater_is_better=True,
            n_bootstrap=50,
            random_state=7,
        )
    assert interval.upper <= 0
    assert len(caught) == 0
