from pathlib import Path
import sys

# Allows `python examples/quickstart.py` from a fresh source checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from constraintml import BaselineSuite, ConstraintAudit, NoHarmSelector
from constraintml.reports import constraint_card_markdown

X, y = make_classification(n_samples=500, n_features=20, weights=[0.85, 0.15], random_state=7)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=7
)

profile = ConstraintAudit(task="classification").fit(X_train, y_train, X_test=X_test)

baseline_results = BaselineSuite(task="classification", random_state=7, include_calibrated=False).evaluate(
    X_train, y_train, X_test, y_test
)

candidate = RandomForestClassifier(n_estimators=100, random_state=7)
candidate.fit(X_train, y_train)
candidate_pred = candidate.predict(X_test)

decision = NoHarmSelector(
    metric="balanced_accuracy",
    epsilon_safe=0.0,
    n_bootstrap=200,
    random_state=7,
).compare_predictions(
    y_true=y_test,
    candidate_pred=candidate_pred,
    baseline_results=baseline_results,
    baseline_name="logistic_regression",
)

print(constraint_card_markdown(profile, decision))
