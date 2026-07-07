# ConstraintML description

ConstraintML is a Python toolkit for no-harm model selection under real-world data constraints.

It is designed as a diagnostic and decision layer around ordinary machine-learning workflows. The package estimates a dataset's constraint profile, evaluates respectable baselines, applies stress regimes, computes uncertainty intervals, and produces an ACCEPT / USE_BASELINE / ABSTAIN decision for a candidate model.

The project is not positioned as the first data-efficient machine-learning library. Its defensible contribution is the integration of constraint diagnosis, strong baseline comparison, stress testing, and no-harm decision rules in one reusable workflow.

## v0.2 focus

```text
1. Stabilize the v0.1 scaffold.
2. Add a central experiment runner.
3. Integrate stress tests into no-harm decisions.
4. Improve bootstrap behaviour for classification.
5. Add CLI and automatic report outputs.
```

## Intended paper identity

```text
ConstraintML: No-Harm Model Selection Under Real-World Data Constraints
```

The strongest future paper form is a resource paper with public benchmarks, reproducible stress protocols, automatic reports, and case studies across tabular, forecasting, and scientific/sensor data.
