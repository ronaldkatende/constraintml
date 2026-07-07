# ConstraintML roadmap

## v0.1: scaffold

- Package architecture.
- Constraint audit.
- Baseline suite.
- Stress utility functions.
- No-harm selector.
- Markdown/LaTeX/plotting seeds.
- Synthetic and digital-twin benchmark hooks.

## v0.2: robust minimum tool

- Fix quickstart import fragility.
- Add stratified bootstrap for classification.
- Fix train-test duplicate leakage counting.
- Add RMSE compatibility helper.
- Add experiment runner:

```text
audit -> baselines -> candidate -> stress -> bootstrap -> decision -> reports
```

- Add CLI:

```bash
constraintml audit data.csv --target outcome
constraintml benchmark data.csv --target outcome
```

- Add tests for leakage, baselines, uncertainty, and reproducibility.

## v0.3: benchmark credibility

- Add public tabular classification/regression benchmark loaders.
- Add forecasting benchmark loaders.
- Add scientific/sensor benchmark examples.
- Add validation/test separation for publication-grade baseline selection.
- Add benchmark registry and config-based runs.

## v0.4: reporting and figures

- Constraint profile plots.
- Baseline ranking plots.
- Data-efficiency curves.
- Stress-response heatmaps.
- No-harm interval plots.
- Constraint maps.
- Automatic paper-ready tables.

## v1.0: field-facing release

- Full docs.
- Public benchmark suite.
- Reproducible case studies.
- PyPI release.
- Zenodo DOI.
- Stable API.
