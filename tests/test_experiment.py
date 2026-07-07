from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from constraintml import ConstraintExperiment


def test_constraint_experiment_reproducible_decision():
    X, y = make_classification(
        n_samples=120,
        n_features=8,
        weights=[0.75, 0.25],
        random_state=7,
    )
    kwargs = dict(
        task="classification",
        n_repeats=2,
        n_bootstrap=80,
        random_state=7,
        stress_tests=["missingness"],
        stress_grid={"missing_rate": [0.1]},
        include_calibrated=False,
    )
    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    r1 = ConstraintExperiment(**kwargs).run(X=X, y=y, candidate_model=model)
    r2 = ConstraintExperiment(**kwargs).run(X=X, y=y, candidate_model=model)
    assert r1.decision.label == r2.decision.label
    assert r1.decision.interval.upper == r2.decision.interval.upper
    assert r1.stress_summary
