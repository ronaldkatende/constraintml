# Real-data validation | 26 December 2026

The overall audit certified a cascade in all 15 runs. The largest increase in error was 0.893 percentage points. The limit was one percentage point. A separate audit required the same limit in each true class.

| Dataset | Test records per run | Mean feature cost saved, overall | Largest class error increase, overall | Class audit passes | Mean saving with class audit |
|---|---:|---:|---:|---:|---:|
| Adult | 13,025 | 48.67% | 3.33 pp | 5/5 | 45.66% |
| Diamonds | 21,576 | 77.22% | 0.98 pp | 5/5 | 76.45% |
| NYC flights | 53,991 | 39.15% | 3.86 pp | 0/5 | 0% |

The class audit kept the full model on flights. It used an average of 3,598 labels per run. Adult and Diamonds used 2,154 and 2,122 respectively. The overall Adult audit needed no new labels because fewer than 1% of predictions differed. Training and validation still used labels.

## What happened at each airport?

The November and December batch included 19,013 Newark, 17,568 JFK and 17,410 LaGuardia flights. We tested the same ordered candidates twice. One rule checked the batch overall. The second checked both the whole batch and each departure airport.

In seeds 1, 3 and 5, at least one airport exceeded the limit under the overall rule. In seed 1, LaGuardia's error rose from 22.69% to 23.99%. The airport rule chose a more conservative cascade and kept it at 23.38%. Across all five runs, the largest airport increase fell from 1.304 to 0.905 percentage points. Mean feature cost savings fell from 39.15% to 32.40%. Airport and true-class checks answer different questions.

## How to read the evidence

- Adult income and diamond price use random 40/20/40 train, validation and test splits. Flight delay uses January–August for fitting, September–October for thresholds and November–December for testing. Only flights with recorded arrival delays enter the study. See [data sources and features](../experiments/data.py).
- Seeds 1–5 share records. Tests use alpha 0.05 per ladder. Audit labels are revealed from stored outcomes. Full labels score the selected predictions. No claim extends to future batches.
- Costs assign one unit to basic features and four extra units to the full Adult or flights model, ten extra for Diamonds. Savings exclude audit labels and the cost of generating full reference predictions for this replay. They are estimates under those prices.
- [Overall](cascade_results.csv), [class](class_check.csv) and [airport](airport_check.csv) results include all runs. Airport rows repeat batch totals. Count those once per seed and mode. A rung of -1 means fallback. The calibration file uses repeated draws from a fixed pool at the null boundary.
- Earlier result tables remain in the parent results folder. This rerun used a different software environment from those. Some fitted errors and label counts changed. All 15 overall rung selections and all 15 class pass/fail decisions matched. [Versions and input hashes](inputs.json).

## Version 1.1.0: additional validation

- [Validation-only comparison](drift_comparison.csv): all five validation-only choices exceeded the 1 pp contract on the later batch; all five batch-audited choices met it.
- [Adult groups](adult_groups.csv): maximum race increase 2.13 pp (94 records); maximum race-sex intersection increase 3.33 pp (60 records). Race and intersection contracts each certified one of five runs. Mean illustrative deployment savings fell to 8.54% and 7.23%.
- [On-demand audit](lazy_study.csv): all 15 rungs certified; mean feature savings after counting audit and final reference acquisitions were 26.19%, 39.25%, 5.67% on Adult, Diamonds and flights. Labels and total reference acquisitions are counted once. Blank CPU fields are intentional: timing was conducted only on flights.
- [CPU timing](cpu_cost.csv): full prediction ~0.22 CPU s on the resident flight tables; live cascade and cold audit were slower. Lazy reference acquisition was also slower (~0.92 CPU s on average). These times exclude network access, training and human label work. Feature costs are illustrative, not prices.
- [Null enumeration](null_stress.csv): all 45 size-eight ternary population compositions, all draw orders, three valid null thresholds and three alpha levels (405 rows); maximum false rejection 0.00357 at alpha 0.05.
- Reproduce all studies with validate.py. Use the exact versions in inputs.json and requirements.txt for comparison. The study is retrospective and reused seeds are not independent populations.

## Matched sequential transfer test

[Five paired fits](sequential_transfer.csv) use 101 validation confidence quantiles ordered from high to low, before labels. The earlier and later audits use the same models, grid, stopping rule and error margin, with separate random orders. The test_excess column records the extra errors when transferring the earlier decision. matched_excess records the extra errors after direct certification. The 53,991 later records permit at most 539 additional errors. All five transferred rules exceeded that count, and all five direct decisions met it. This grid differs from the three-margin policy used for acquisition accounting. In that study, three out of five flight fits saved nothing after verification. Run python validate.py to reproduce both comparisons.
