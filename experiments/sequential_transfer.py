"""Fixed-sequence validation audit, then transfer without using later labels."""
from run_v1 import (prepare, LabelStore, audit_ladder, priority_order,
                    cascade_predictions, EPS, ALPHA)
from pathlib import Path
from threadpoolctl import threadpool_limits
import numpy as np
import pandas as pd

def compare(seed):
    d = prepare("flights", seed)
    score = d["conf_val"]
    # The order uses scores alone. Freeze it before querying any validation labels.
    grid = np.unique(np.quantile(score, np.linspace(0, 1, 101)))[::-1]
    def predict(split, t):
        return cascade_predictions(d["cheap_"+split], d["conf_"+split],
                                   d["ref_"+split], t)
    choices = [predict("val", t)[0] for t in grid]
    labels = LabelStore(lambda i: d["y_val"][i])
    audit = audit_ladder(choices, d["ref_val"], labels,
                         priority_order(len(score), seed+1000), epsilon=EPS, alpha=ALPHA)
    k = audit["certified_rung"]
    t = grid[k] if k >= 0 else np.inf
    row = dict(seed=seed, threshold=t, rung=k, labels=labels.bought)
    for split, vector in (("val","y_val"),("test","y")):
        pred, defer = predict(split,t)
        y = d[vector]
        excess = int(np.count_nonzero(pred != y)-np.count_nonzero(d["ref_"+split] != y))
        row.update({split+"_excess":excess,split+"_n":len(y),split+"_delta":excess/len(y),
                    split+"_defer":defer,split+"_exceeds":excess/len(y)>=EPS})
    # Hold grid and prediction models fixed. Change only the audit population.
    later = LabelStore(lambda i: d["y"][i])
    same = audit_ladder([predict("test", x)[0] for x in grid], d["ref_test"], later,
                        priority_order(len(d["y"]), seed+2000), epsilon=EPS, alpha=ALPHA)
    j = same["certified_rung"]
    final, defer = predict("test", grid[j] if j >= 0 else np.inf)
    excess = int(np.count_nonzero(final != d["y"])-np.count_nonzero(d["ref_test"] != d["y"]))
    row.update(matched_rung=j, matched_labels=later.bought, matched_defer=defer,
               matched_excess=excess, matched_delta=excess/len(d["y"]))
    return row

if __name__ == "__main__":
    with threadpool_limits(limits=1):
        out = pd.DataFrame([compare(i) for i in range(1,6)])
    print(out.to_string(index=False))
    out.to_csv(Path(__file__).resolve().parents[1]/"results"/"sequential_transfer.csv",index=False)
