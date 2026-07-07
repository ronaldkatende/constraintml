from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

from constraintml import ConstraintExperiment

X, y = make_classification(
    n_samples=500,
    n_features=20,
    weights=[0.85, 0.15],
    random_state=7,
)

result = ConstraintExperiment(
    task="classification",
    n_repeats=3,
    n_bootstrap=200,
    stress_tests=["scarcity", "missingness", "feature_noise", "label_noise"],
    stress_grid={
        "label_fraction": [0.2, 0.5],
        "missing_rate": [0.1],
        "feature_noise": [0.1],
        "label_noise": [0.05],
    },
    random_state=7,
).run(
    X=X,
    y=y,
    candidate_model=RandomForestClassifier(n_estimators=100, random_state=7),
)

print(result.decision.to_markdown())
print("\nStress summary:")
for row in result.stress_summary:
    print(row)
