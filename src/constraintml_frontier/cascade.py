"""Acquire expensive features only when the cheap model is unsure.

cheap model: sees only the inexpensive feature groups.
reference  : sees every group.
cascade(tau): output the cheap class if its confidence >= tau, otherwise buy the
remaining features and output the reference class. A larger tau defers more and
is closer to the reference; disagreement sets shrink monotonically as tau grows.
"""
import numpy as np


def confidence(model, X) -> np.ndarray:
    """Top-class probability."""
    return np.max(model.predict_proba(X), axis=1)


def cascade_predictions(cheap_pred, cheap_conf, reference_pred, tau):
    """tau is one threshold, or one per cheap-predicted class (codes 0..K-1)."""
    if np.ndim(tau):
        tau = np.asarray(tau, float)[np.asarray(cheap_pred, int)]
    keep = np.asarray(cheap_conf) >= tau
    return np.where(keep, cheap_pred, reference_pred), 1.0 - float(keep.mean())


def plan_ladder(y_val, cheap_pred, cheap_conf, reference_pred, *, epsilon=.01,
                margins=(.25, .5, .75), deferrals=None):
    """Choose thresholds on validation data only.

    Rung k is the cheapest threshold whose validation error increase is at most
    margins[k] * epsilon, so rungs run from conservative to aggressive. The
    order is fixed here, before any audit label exists.
    """
    y_val = np.asarray(y_val)
    conf = np.asarray(cheap_conf)
    grid = np.unique(np.quantile(conf, np.linspace(0, 1, 401)))
    grid = np.append(grid, np.inf)                    # inf = always defer
    ref_err = np.mean(np.asarray(reference_pred) != y_val)
    table = []
    for tau in grid:
        pred, defer = cascade_predictions(cheap_pred, conf, reference_pred, tau)
        table.append((float(tau), defer, float(np.mean(pred != y_val) - ref_err)))
    ladder, previous = [], np.inf
    for margin in sorted(margins):
        ok = [row for row in table if row[2] <= margin * epsilon]
        tau, defer, delta = min(ok, key=lambda r: (r[1], -r[0]))
        tau = min(tau, previous)                      # enforce monotonicity
        if ladder and tau == ladder[-1]['tau']:
            continue
        previous = tau
        ladder.append(dict(tau=tau, validation_defer_rate=defer,
                           validation_delta=delta, margin=margin))
    return ladder


def acquisition_cost(defer_rate, cheap_cost, extra_cost):
    """Expected feature cost per record for a cascade."""
    return cheap_cost + defer_rate * extra_cost


def break_even_records(labels_bought, label_cost, saving_per_record):
    """Records needed before feature savings repay the audit labels."""
    if saving_per_record <= 0:
        return float('inf')
    return labels_bought * label_cost / saving_per_record


def plan_guarded_ladder(y_val, cheap_pred, cheap_conf, reference_pred, *, epsilon=.01,
                        margins=(.25, .5, .75), grid_size=60):
    """Binary tasks: one threshold per predicted class, protecting each true class.

    On validation data, a threshold pair is admissible at a rung only if the
    error increase is at most margin*epsilon overall AND within both true
    classes. Among admissible pairs the cheapest (least deferral) is chosen.
    Thresholds never increase along the ladder, so disagreement sets are nested.
    """
    y = np.asarray(y_val, int)
    cp, rp = np.asarray(cheap_pred, int), np.asarray(reference_pred, int)
    conf = np.asarray(cheap_conf, float)
    if not set(np.unique(np.concatenate([y, cp, rp]))) <= {0, 1}:
        raise ValueError('guarded planning supports binary 0/1 labels')
    grids = [np.append(np.unique(np.quantile(conf[cp == c], np.linspace(0, 1, grid_size))), np.inf)
             if np.any(cp == c) else np.array([np.inf]) for c in (0, 1)]
    delta_units = (cp != y).astype(int) - (rp != y).astype(int)
    stats = []
    for c in (0, 1):
        kept = conf[cp == c][None, :] >= grids[c][:, None]
        by_class = {t: (kept * (delta_units[cp == c] * (y[cp == c] == t))).sum(1) for t in (0, 1)}
        stats.append((kept.sum(1), by_class))
    total = stats[0][0][:, None] + stats[1][0][None, :]
    d = [stats[0][1][t][:, None] + stats[1][1][t][None, :] for t in (0, 1)]
    worst = np.maximum.reduce([(d[0] + d[1]) / len(y)] + [d[t] / max(1, np.sum(y == t)) for t in (0, 1)])
    ladder, ceiling = [], [np.inf, np.inf]
    for margin in sorted(margins):
        ok = (worst <= margin * epsilon) & (grids[0][:, None] <= ceiling[0]) & (grids[1][None, :] <= ceiling[1])
        if not ok.any():
            continue
        i, j = np.unravel_index(np.argmax(np.where(ok, total, -1)), total.shape)
        tau = [float(grids[0][i]), float(grids[1][j])]
        if ladder and tau == ladder[-1]['tau']:
            continue
        ceiling = tau
        ladder.append(dict(tau=tau, validation_defer_rate=float(1 - total[i, j] / len(y)),
                           validation_worst_delta=float(worst[i, j]), margin=margin))
    return ladder
