# ConstraintML

**ConstraintML** is an open-source diagnostic and decision layer for data-efficient machine learning under real-world data constraints. It audits datasets, runs respectable baselines, applies stress tests, and makes no-harm **ACCEPT / USE_BASELINE / ABSTAIN** decisions against a baseline.

ConstraintML is **not** a replacement for scikit-learn, cleanlab, Evidently, imbalanced-learn, WILDS, TableShift, or RobustBench. The intended novelty is the integration of:

```text
constraint diagnosis + strong baselines + stress testing + uncertainty + no-harm selection
```

## Safe novelty claim

Use this claim:

```text
We introduce an integrated open-source toolkit for diagnosing data constraints,
stress-testing learning pipelines, comparing against strong baselines, and applying
no-harm selection rules for data-efficient machine learning under scarce, noisy,
shifted, incomplete, imbalanced, dependent, compute-limited, and structured data.
```

Do **not** claim:

```text
This is the first package for data-efficient machine learning.
```

That claim is too broad.

## Core idea

For a dataset `D`, ConstraintML estimates a constraint profile:

```text
P(D) = (n, p, missing_rate, label_inconsistency_proxy, shift_score,
        imbalance_ratio, memory_score, label_budget,
        compute_budget, structure_flags)
```

It then asks:

```text
What constraints does this dataset have?
Which baseline is hard to beat?
Does the candidate model truly help?
Does it still help under stress?
Should we accept it, reject it, or abstain?
```

## Install for development

From the repository root:

```bash
pip install -e ".[dev]"
pytest
python examples/quickstart.py
```

The example also works directly from a fresh checkout:

```bash
python examples/quickstart.py
```

## Five-minute quickstart

```python
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from constraintml import ConstraintAudit, BaselineSuite, NoHarmSelector

X, y = make_classification(n_samples=500, n_features=20, weights=[0.85, 0.15], random_state=7)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=7
)

profile = ConstraintAudit(task="classification").fit(X_train, y_train, X_test=X_test)
print(profile.to_dict())

baseline_results = BaselineSuite(task="classification", random_state=7).evaluate(
    X_train, y_train, X_test, y_test
)

candidate = RandomForestClassifier(n_estimators=300, random_state=7)
candidate.fit(X_train, y_train)
candidate_pred = candidate.predict(X_test)

selector = NoHarmSelector(
    task="classification",
    metric="balanced_accuracy",
    epsilon_safe=0.0,
    n_bootstrap=500,
)

decision = selector.compare_predictions(
    y_true=y_test,
    candidate_pred=candidate_pred,
    baseline_results=baseline_results,
    baseline_name="logistic_regression",
)

print(decision.to_markdown())
```

## End-to-end experiment runner

The v0.2 scaffold includes the missing central engine:

```python
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

from constraintml import ConstraintExperiment

X, y = make_classification(n_samples=600, n_features=20, weights=[0.85, 0.15], random_state=7)

result = ConstraintExperiment(
    task="classification",
    n_repeats=5,
    stress_tests=["scarcity", "missingness", "feature_noise", "label_noise"],
    stress_grid={
        "label_fraction": [0.2, 0.5, 1.0],
        "missing_rate": [0.1, 0.2],
        "feature_noise": [0.1],
        "label_noise": [0.05],
    },
    n_bootstrap=1000,
    random_state=7,
).run(
    X=X,
    y=y,
    candidate_model=RandomForestClassifier(n_estimators=200, random_state=7),
)

print(result.decision.to_markdown())
result.write_outputs("outputs/run_001")
```

This runs:

```text
audit -> baselines -> candidate -> stress -> bootstrap -> no-harm decision -> reports
```

## CLI

After installing with `pip install -e .`, you can run:

```bash
constraintml audit data.csv --target outcome --task classification --output constraint_card.md
constraintml benchmark data.csv --target outcome --task classification --output-dir outputs/run_001
```

## No-harm rule

For a loss metric where lower is better:

```text
Delta = L_candidate - L_baseline
```

For a score metric where higher is better, ConstraintML converts it internally to the same loss-delta convention:

```text
Delta = score_baseline - score_candidate
```

So in all cases:

```text
Delta <= 0 means the candidate is at least as good as the baseline.
```

The candidate is accepted only if:

```text
UCB(Delta_s) <= epsilon_safe
```

for the main test set and all stress regimes `s`.

Decision logic:

```text
ACCEPT       if all upper bounds are <= epsilon_safe
USE_BASELINE if at least one lower bound is > epsilon_safe
ABSTAIN      otherwise
```

## Package layout

```text
constraintml/
  audit/        constraint profiles, leakage checks, memory/structure diagnostics
  baselines/    tabular, forecasting, scientific/sensor baselines
  stress/       scarcity, missingness, noise, shift, compute stress tests
  noharm/       bootstrap uncertainty and accept/reject/abstain selector
  reports/      markdown, LaTeX, and plotting utilities
  benchmarks/   synthetic and digital-twin benchmark hooks
  experiments/  end-to-end runner, repeated splits, result container
  cli.py        command-line interface
```

## Current limitations

This is still a scaffold, not yet a field-ready release.

Important cautions:

```text
1. Severity bands are diagnostic heuristics, not universal thresholds.
2. label_inconsistency_proxy is a screening signal, not proof of label noise.
3. Synthetic benchmarks are useful for testing but not enough for a Patterns paper.
4. Public benchmark loaders and richer reporting should be added next.
5. For publication-grade comparisons, select baselines on validation data, then compare once on held-out test data.
```

## Development status

v0.2 adds:

```text
- direct quickstart execution fix
- stratified bootstrap for classification metrics
- duplicate leakage counting fix
- RMSE compatibility helper
- experiment runner
- CLI skeleton
- more tests
- no-harm interval plotting helper
- clearer diagnostic language around noise and severity bands
```

Run checks:

```bash
python -m compileall -q constraintml
pytest -q
```
