# ConstraintML Frontier 1.1.0

**Can a cheaper model replace the trusted one, and how few labels does it take to show it?**

A cascade decides which records need additional features. Certify it on a locked batch using either saved full-model predictions or a callback that acquires them on demand. The audit controls the finite-batch error difference under randomized sampling.

## [Real-data validation](validation/README.md)

The airport audit kept the error increase below one percentage point at all three airports across five runs. The overall audit alone missed local increases in three runs.

From the repository root, run the tests and real-data experiments with one command.

    python -m pip install -e ".[test,experiments]" && python validate.py

Each run writes a separate rerun folder. To check the saved tables without refitting, run python validate.py --check. The main benchmark results follow below.

## New in 1.1.0

The on-demand reference audit counts all acquired full predictions, including both verification and final deferrals. The new validation-only comparison, race and race/sex checks, CPU timing and acquisition ledger are described in validation/README.md.

## Results (public data, 5 seeds, margin 1 percentage point, alpha 0.05)
| Data | Overall-only: saving / worst minority-class change | Per-class protected: saving |
|---|---|---|
| Adult | 49% / +3.3 pp | 46% (worst class +0.8 pp) |
| Diamonds | 77% / +1.0 pp | 77% (worst class +0.8 pp) |
| Flights (chronological) | 39% / +3.8 pp | **none certified** |

Read the first column as a warning: meeting an overall-error contract can still
damage a minority class. Costs are illustrative units. Seeds share data. The
per-class route needed about 2,150 labels per run; at high label cost that can
outweigh the savings. Full tables: `results/`.

## Install and check
    python -m pip install -e ".[test]"
    python -m pytest -q

## Reproduce
    python -m pip install -e ".[experiments]"
    python experiments/run_v1.py          # downloads Adult and diamonds; flights ships with nycflights13
    python experiments/class_check.py

## Use on your own predictions
    constraintml-frontier lock --predictions preds.csv --unit-id id --reference ref --candidates cheap --out lock
    constraintml-frontier certify --lock lock                      # which IDs to label
    constraintml-frontier certify --lock lock --labels labels.csv --target truth

Read `docs/VALIDATION_PROTOCOL.md` first. Proofs: `docs/THEORY.md`.
Related work: `docs/RELATED_WORK.md`.

## What is in the package
`certify.py` tests · `disagreement.py` audits and ladders · `cascade.py` threshold
planning · `workflow.py` lock/certify · the v0.3 search engine, audits and batch
tools remain (`fit`, `benchmark`, `batch-plan`, `batch-audit`).

Research software. Not approved for medical, safety-critical or regulated use.
