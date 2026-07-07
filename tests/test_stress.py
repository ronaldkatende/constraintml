import numpy as np

from constraintml.stress import flip_labels, inject_mcar_missingness, label_budget_indices


def test_label_budget_indices():
    y = np.array([0] * 50 + [1] * 50)
    out = label_budget_indices(y, fractions=[0.1], random_state=7)
    assert 0.1 in out
    assert len(out[0.1]) >= 2


def test_missingness_and_noise():
    X = np.ones((20, 3))
    Xm = inject_mcar_missingness(X, 0.2, random_state=7)
    assert np.isnan(Xm).sum() > 0
    y = np.array([0, 1] * 10)
    yf = flip_labels(y, 0.2, random_state=7)
    assert yf.shape == y.shape
