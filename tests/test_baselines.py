from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from constraintml import BaselineSuite


def test_baseline_output_shapes_and_estimators():
    X, y = make_classification(n_samples=80, n_features=6, random_state=7)
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=7)
    results = BaselineSuite(task="classification", include_calibrated=False).evaluate(
        X_train, y_train, X_test, y_test
    )
    assert results
    for result in results.values():
        assert len(result.predictions) == len(y_test)
        assert result.estimator is not None
        assert "balanced_accuracy" in result.metrics
