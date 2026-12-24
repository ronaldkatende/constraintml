# Validating on your own real data

Write these down BEFORE looking at any audit label: epsilon, alpha, the cheap and
extra feature groups with their real costs, the batch, strata, and whether you
require per-class protection. Keep every outcome, including failures.

## A. You already have models (any library)
1. predictions.csv with columns: id, reference, then candidate columns ordered
   safest first.
2. constraintml-frontier lock --predictions predictions.csv --unit-id id \
       --reference reference --candidates c1 c2 --epsilon 0.01 --out lock
3. constraintml-frontier certify --lock lock   -> lists IDs to label.
4. Label exactly those, append to labels.csv (id,truth), then
   constraintml-frontier certify --lock lock --labels labels.csv --target truth --out r.json
   Repeat until status is FINISHED. Stopping early is allowed (no certificate);
   changing epsilon or re-locking after seeing labels is not.

## B. Build cascades from your tables
See experiments/run_v1.py (prepare/run_one) and cascade.plan_ladder /
plan_guarded_ladder. Split by time or by entity, never randomly if records repeat.

## Per-class protection
Use disagreement.audit_ladder_classwise in Python (not yet in the CLI).

## Report
Certified rung or none, labels bought, deferral rate, measured cost per record,
and, if you later label everything, the true difference overall AND per class.
To check calibration on your data, repeat experiments/run_v1.calibration.

## Claims you must not make
No claim about future data, other sites, or unlisted subgroups. No claim of saved
money without real acquisition and labelling costs.
