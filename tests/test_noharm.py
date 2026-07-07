import numpy as np

from constraintml.baselines.tabular import BaselineResult
from constraintml.noharm import NoHarmSelector


def test_noharm_accepts_better_score_model():
    y = np.array([0, 1, 1, 0, 1, 0, 1, 0])
    base_pred = np.array([0, 0, 1, 0, 0, 0, 1, 1])
    cand_pred = y.copy()
    baselines = {
        "base": BaselineResult(
            name="base",
            task="classification",
            metrics={"balanced_accuracy": 0.625},
            predictions=base_pred,
        )
    }
    decision = NoHarmSelector(n_bootstrap=200, random_state=7).compare_predictions(
        y_true=y,
        candidate_pred=cand_pred,
        baseline_results=baselines,
        baseline_name="base",
    )
    assert decision.label == "ACCEPT"
