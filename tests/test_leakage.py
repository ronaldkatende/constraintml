import numpy as np

from constraintml.audit.leakage import check_train_test_leakage


def test_duplicate_test_rows_are_not_collapsed():
    X_train = np.array([[1, 2], [3, 4]])
    X_test = np.array([[1, 2], [1, 2], [9, 9]])
    report = check_train_test_leakage(X_train, X_test)
    assert report.duplicate_train_test_rows == 2
    assert report.duplicate_rate_test == 2 / 3
