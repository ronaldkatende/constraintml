# ConstraintML — resource sufficiency extension (research preview)

This is an additive extension for Ronald Katende's ConstraintML v0.2 repository. It does not replace the existing audit, stress tests, baseline suite or CLI. The original source could not be cloned in the execution environment, so full integration testing against the upstream suite is pending. The new module can also run directly without importing the upstream package. No PyPI publication is intended under the existing name: an unrelated project already occupies `constraintml` on PyPI.

## Research question

Given a classification task, a loss tolerance and a finite set of feature groups and sample budgets, which tested configuration uses the fewest training feature cells while preserving class-specific predictive performance relative to a full-data reference? The measured frontier also includes fitting time, model size, validation and test prediction time, and sampled process RSS. Cells are a proxy, not currency, physical sensor cost, FLOPs or measured energy. Feature groups are user-defined; no guarantee of a global minimum or causal sufficiency is made. All available labels and features are initially loaded; a reduced training configuration is not proof of reduced data collection costs. Search overhead is reported separately and can outweigh savings for one-off fits.

## Install and run (Windows Anaconda Prompt)

Extract this archive into the existing repository root, merging folders. The files are new additions. From that root:

```cmd
python -m pip install -r requirements-sufficiency.txt
python -m pytest -q tests/test_sufficiency_extension.py
python -m constraintml.sufficiency benchmark --dataset covertype --cache data_cache --out results/covertype --threads 4
python -m constraintml.sufficiency benchmark --dataset taxi --months 3 --cache data_cache --out results/taxi_2024 --threads 4
```

If the original package dependencies have not been installed, first run `python -m pip install -e .` from the repository root. For the extension by itself, substitute `python constraintml/sufficiency.py` for `python -m constraintml.sufficiency`. Do not install the unrelated PyPI package. For a shorter trial add `--quick` (two model families and three training fractions). For a larger run use `--months 6` with a fresh output directory. Downloads are cached. The exhaustive search can require substantial CPU time; this is not an out-of-core trainer. RAM is not a hard-enforced cap; the taxi reader uses projected Parquet batches, then stores the derived numeric arrays in RAM. The data files are not redistributed. An interrupted run may leave a partially written directory; use a new output directory for a new run. Do not change tolerances after inspecting the final test results and then call the same test independent.

## Public benchmarks

- UCI Covertype: 581,012 real forest cover records, 54 features. Seven classes. Groups are terrain (10), wilderness indicators (4), soil indicators (40). Source https://archive.ics.uci.edu/dataset/31/covertype and sklearn `fetch_covtype`. Random stratified split is a reproducible benchmark, not geographic generalisation. A spatially independent study would require spatial metadata not supplied by this loader.
- NYC TLC yellow taxi records: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page . Default January–March 2024: January training, February validation, March test. A 6-month run uses January–April for training, May for validation and June for test. Reads official monthly Parquet files, records exact row counts and SHA-256. Predict whether a completed trip lasts at least 30 minutes, using only pickup hour, weekday and pickup zone. No dropoff location, fare, distance or duration used as predictors. Dropoff timestamp is used only to construct the outcome and ensure completed trips within the month. Filters out invalid/out-of-range records and durations outside 1–180 minutes. The task is a retrospective benchmark, not a validated transport planning product. Zone ID is a numerical encoding, not a geographic distance. A stronger geography-aware or categorical model is a future baseline. Temporal dependence is not assumed away.
- `smoke`: sklearn's real Wisconsin diagnostic breast cancer dataset, 569 observations. Small software check only, not clinical validation. Do not use to diagnose patients.

## Use your own data

Prepare separate numeric CSV or Parquet tables for training, validation and test; choose splits that respect time, geography, patient IDs or other dependencies. Each table contains the same target and feature columns. Targets may be strings or integers. Features must be numeric (NaNs allowed, infinities forbidden). No preprocessing should use information from validation or test outcomes. Duplicate-file checking does not detect overlapping rows or entities; the scientist is responsible for independent split design. Example `groups.json`:

```json
{"weather": ["temperature", "humidity"], "sensors": ["pressure", "flow"]}
```

```cmd
python -m constraintml.sufficiency fit --train train.csv --validation val.csv --test test.csv --target outcome --groups groups.json --epsilon 0.01 --out results/my_task --threads 4
python -m constraintml.sufficiency predict --model results/my_task/recommended.joblib --input new_data.csv --out predictions.csv
```

Only load trusted local joblib models: deserialization can execute code. The recommended model defaults to the full reference whenever the candidate is not accepted. Input must contain its required columns with identical semantics and preprocessing. It is a research model export, not a production service with monitoring, authentication, or safety approval.

## Mathematical decision rule

For a fixed reference b and candidate c selected using training/validation only, define D_i = 1(c(X_i) != Y_i) - 1(b(X_i) != Y_i). D_i lies in [-1,1]. Compare the mean paired difference for all test observations and each class. Positive values mean increased error. The tolerance epsilon is an absolute increase in error probability, e.g. 0.01 = one percentage point. Under independent identically distributed test observations and fixed models, conditional on class sample sizes, a simultaneous two-sided Hoeffding/union bound over K groups has radius sqrt(2 log(2K/alpha)/n_g). Group intervals are clipped to [-1,1]. Accept only when every upper bound is at most epsilon. Use baseline if any lower bound exceeds epsilon. Otherwise abstain. A missing test class prevents acceptance. No theoretical novelty is claimed for Hoeffding or the union bound. This is a marginal and class-conditional error guarantee for the sampled population only, not arbitrary shift, individual safety, calibration or fairness. The built-in data do not establish IID, so they report exact finite-holdout paired differences and abstain from population acceptance (or use the baseline if no reduced configuration was selected). For explicitly independent user data only, `--assume-iid` enables the bound. This switch is an assumption, not a statistical test for independence. Validation feasibility is empirical and not a confidence claim.

## Outputs

`frontier.csv` records the searched models (linear SGD, 100- and 200-iteration histogram gradient boosting; quick omits the latter), nested training sample budgets, feature subsets, fit time, sampled peak RSS, model size and validation performance. Full-data references use the same model families, with validation-only selection by balanced error. The candidate minimizes feature cells among reduced configurations passing the validation class-wise tolerance. `selection_lock.json` records both model choices before test prediction. `report.json` includes test results, data source and hashes, environment, search time and resource ratios. `reference.joblib`, `candidate.joblib` and `recommended.joblib` can be used for prediction. Resource measurements are descriptive single-run measurements; repeat with predeclared seeds in separate directories to study variability. Model byte size refers to serialized estimator, not total runtime memory. RSS is sampled every 20ms and includes loaded data, imports and previous allocations; not an isolated peak or cap. No energy estimate is fabricated. No speedup is claimed until measured on the target workload.

## Release gates

Run upstream and extension unit tests, both public benchmarks, and independent replication. Publish the unedited result JSON/CSV, including failures and abstentions. Add stronger tuned external baselines and task-specific stress protocols before publication-level claims. Establish actual reductions in total lifecycle cost (including search, training and repeated inference), memory and class-specific error. Large-benchmark execution and Windows verification remain outstanding as of this archive. The extension was locally tested with the included small real-data smoke test and eight unit/integration tests, not with the original package or the large network datasets.
