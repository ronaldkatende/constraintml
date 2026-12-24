"""Per-class safety. Two cascades per dataset and seed:

unguarded  thresholds planned and certified on overall error only;
guarded    per-predicted-class thresholds planned to protect each true class and
           certified overall AND within each true class.
Ground truth is used only to score the decisions afterwards.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_v1 import prepare, EPS, ALPHA
from constraintml_frontier.cascade import plan_ladder, plan_guarded_ladder, cascade_predictions
from constraintml_frontier.disagreement import (audit_ladder, audit_ladder_classwise,
                                                priority_order, LabelStore)

rows = []
for name in ('adult', 'flights', 'diamonds'):
    for seed in (1, 2, 3, 4, 5):
        d = prepare(name, seed)
        y, ref = d['y'], d['ref_test']
        c0, c1 = d['meta']['cheap_cost'], d['meta']['extra_cost']
        for mode, planner in (('unguarded', plan_ladder), ('guarded', plan_guarded_ladder)):
            plan = planner(d['y_val'], d['cheap_val'], d['conf_val'], d['ref_val'], epsilon=EPS)
            made = [cascade_predictions(d['cheap_test'], d['conf_test'], ref, r['tau']) for r in plan]
            ladder = [m[0] for m in made]
            store = LabelStore(lambda i: y[i])
            order = priority_order(len(y), 1000 + seed)
            if mode == 'guarded':
                res = audit_ladder_classwise(ladder, ref, store, order, (0, 1), epsilon=EPS, alpha=ALPHA,
                                             prevalence_sample=2000)
            else:
                res = audit_ladder(ladder, ref, store, order, epsilon=EPS, alpha=ALPHA)
            k = res['certified_rung']
            chosen = ladder[k] if k >= 0 else ref
            defer = made[k][1] if k >= 0 else 1.0
            out = dict(dataset=name, seed=seed, mode=mode, certified=k >= 0, deferral_rate=defer,
                       feature_cost_saving=1 - (c0 + defer * c1) / (c0 + c1) if k >= 0 else 0.0,
                       labels_bought=store.bought,
                       true_delta=float(np.mean(chosen != y) - np.mean(ref != y)))
            for c in (0, 1):
                m = y == c
                out[f'true_delta_class{c}'] = float(np.mean(chosen[m] != c) - np.mean(ref[m] != c))
            rows.append(out)
            print(out, flush=True)
pd.DataFrame(rows).to_csv(Path(__file__).resolve().parents[1] / 'results' / 'class_check.csv', index=False)
