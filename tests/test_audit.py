import numpy as np

from constraintml import ConstraintAudit


def test_constraint_audit_classification_profile():
    X = np.array([[1.0, np.nan], [2.0, 0.0], [3.0, 1.0], [4.0, 0.0]])
    y = np.array([0, 0, 0, 1])
    profile = ConstraintAudit(task="classification").fit(X, y, X_test=X)
    assert profile.n_samples == 4
    assert profile.n_features == 2
    assert profile.missing_rate > 0
    assert profile.imbalance_ratio == 3.0
    assert profile.shift_score == 0.0
