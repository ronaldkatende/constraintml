"""Compare overall certification with requiring the same margin at each origin."""
from pathlib import Path
import numpy as np
import pandas as pd
from run_v1 import (prepare, EPS, ALPHA, cascade_predictions, plan_ladder,
                    priority_order, LabelStore, audit_ladder)
from data import DATASETS


def main():
    X, labels, (_, _, ix), *_ = DATASETS['flights'](1)
    origins = X.iloc[ix].origin.to_numpy(int)
    names = ['EWR', 'JFK', 'LGA']  # alphabetical categorical codes in data.py
    assert set(origins) == {0, 1, 2}
    rows = []
    for seed in range(1, 6):
        d = prepare('flights', seed)
        y, ref = d['y'], d['ref_test']
        assert np.array_equal(y, labels[ix])
        plan = plan_ladder(d['y_val'], d['cheap_val'], d['conf_val'], d['ref_val'], epsilon=EPS)
        made = [cascade_predictions(d['cheap_test'], d['conf_test'], ref, r['tau']) for r in plan]
        for mode, strata in [('overall', None), ('by_origin', origins)]:
            store = LabelStore(lambda i: y[i])
            audit = audit_ladder([p for p, _ in made], ref, store, priority_order(len(y), 1000 + seed),
                                 epsilon=EPS, alpha=ALPHA, strata=strata)
            k = audit['certified_rung']
            pred, defer = made[k] if k >= 0 else (ref, 1.)
            for j, site in enumerate(names):
                m = origins == j
                rows.append(dict(seed=seed, mode=mode, origin=site, n=m.sum(), batch_rung=k,
                                 batch_labels=store.bought, batch_deferral=defer,
                                 reference_error=np.mean(ref[m] != y[m]),
                                 chosen_error=np.mean(pred[m] != y[m]),
                                 delta=np.mean(pred[m] != y[m])-np.mean(ref[m] != y[m])))
    df = pd.DataFrame(rows)
    df.to_csv(Path(__file__).resolve().parents[1] / 'results/airport_check.csv', index=False)
    print(df.groupby(['mode','seed']).agg({'batch_rung':'first','batch_labels':'first','delta':'max'}))


if __name__ == '__main__':
    main()
