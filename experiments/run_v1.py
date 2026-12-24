"""Real-data experiments for the certified acquisition cascade.

For each dataset and seed: fit cheap and reference models, plan the ladder on
validation data, then audit a locked batch buying labels one at a time. Ground
truth for the whole batch is used only afterwards, to score the decisions.

    python experiments/run_v1.py --out results
"""
import argparse, json, sys, time, platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import DATASETS
from constraintml_frontier.cascade import (confidence, cascade_predictions, plan_ladder,
                                           acquisition_cost, break_even_records)
from constraintml_frontier.disagreement import audit_ladder, audit_pair, priority_order, LabelStore
from constraintml_frontier.certify import exact_binary_pvalue
from constraintml_frontier.audit import paired_upper

EPS, ALPHA = .01, .05


def fit(X, y, cols, seed):
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=.08, random_state=seed,
                                       early_stopping=True)
    return m.fit(X[cols].to_numpy()[:, :], y)


def prepare(name, seed):
    X, y, (tr, va, te), cheap, extra, meta = DATASETS[name](seed)
    cm = fit(X.iloc[tr], y[tr], cheap, seed)
    rm = fit(X.iloc[tr], y[tr], cheap + extra, seed)
    out = dict(meta=meta, y_val=y[va], y=y[te])
    for tag, idx in (('val', va), ('test', te)):
        Xc, Xr = X.iloc[idx][cheap].to_numpy(), X.iloc[idx][cheap + extra].to_numpy()
        out[f'cheap_{tag}'] = cm.predict(Xc)
        out[f'conf_{tag}'] = confidence(cm, Xc)
        out[f'ref_{tag}'] = rm.predict(Xr)
    out['sizes'] = dict(train=len(tr), validation=len(va), batch=len(te))
    return out


def run_one(name, seed):
    d = prepare(name, seed)
    y, ref, N = d['y'], d['ref_test'], len(d['y'])
    plan = plan_ladder(d['y_val'], d['cheap_val'], d['conf_val'], d['ref_val'], epsilon=EPS)
    ladder, defers = [], []
    for rung in plan:
        pred, defer = cascade_predictions(d['cheap_test'], d['conf_test'], ref, rung['tau'])
        ladder.append(pred)
        defers.append(defer)
    order = priority_order(N, 1000 + seed)
    store = LabelStore(lambda i: y[i])
    res = audit_ladder(ladder, ref, store, order, epsilon=EPS, alpha=ALPHA)
    k = res['certified_rung']
    meta = d['meta']
    c0, c1 = meta['cheap_cost'], meta['extra_cost']
    full = c0 + c1
    defer = defers[k] if k >= 0 else 1.0
    cost = acquisition_cost(defer, c0, c1) if k >= 0 else full
    chosen = ladder[k] if k >= 0 else ref
    cheap_only = d['cheap_test']
    row = dict(dataset=name, seed=seed, batch=N, **{f'n_{a}': b for a, b in d['sizes'].items() if a != 'batch'},
               reference_error=float(np.mean(ref != y)),
               cheap_only_error=float(np.mean(cheap_only != y)),
               cheap_only_true_delta=float(np.mean(cheap_only != y) - np.mean(ref != y)),
               rungs_planned=len(plan), certified_rung=k, deferral_rate=defer,
               certified_error=float(np.mean(chosen != y)),
               true_delta=float(np.mean(chosen != y) - np.mean(ref != y)),
               disagreement_rate=float(np.mean(chosen != ref)),
               labels_bought=store.bought, label_fraction=store.bought / N,
               full_cost_per_record=full, cascade_cost_per_record=cost,
               feature_cost_saving=1 - cost / full,
               break_even_records_at_label_cost_10=break_even_records(store.bought, 10.0, full - cost))
    return row, dict(plan=plan, audit=res), d, ladder, defers


def label_methods(name, seed, d, pred):
    """Labels needed to certify ONE pre-chosen cascade, by method."""
    y, ref, N = d['y'], d['ref_test'], len(d['y'])
    order = priority_order(N, 7000 + seed)
    out = {}
    s = LabelStore(lambda i: y[i])
    r = audit_pair(pred, ref, s, order, epsilon=EPS, alpha=ALPHA)
    out['disagreement_sequential'] = (r['labels_used'], r['accepted'])
    # Same test, but every record is in the pool (labels are spread uniformly).
    from constraintml_frontier.certify import FinitePoolBet
    diff = (pred != y).astype(int) - (ref != y).astype(int)
    bet = FinitePoolBet(N, EPS * N)
    used = N
    for t, i in enumerate(order, 1):
        if bet.update(int(diff[i])) <= ALPHA:
            used = t
            break
    out['uniform_sequential'] = (used, bet.p_value <= ALPHA)
    # v0.3-style conservative paired bound on a labelled i.i.d.-like sample:
    # smallest doubling sample size at which it accepts.
    n, ok = 250, False
    while True:
        n = min(n, N)
        sub = diff[order[:n]]
        ok = paired_upper(int((sub == 1).sum()), int((sub == -1).sum()), n, ALPHA) < EPS
        if ok or n == N:
            break
        n *= 2
    out['v03_paired_bound'] = (n, ok)
    n, ok = 250, False
    while True:
        n = min(n, N)
        ok = diff[order[:n]].mean() + np.sqrt(2 * np.log(1 / ALPHA) / n) < EPS
        if ok or n == N:
            break
        n *= 2
    out['hoeffding'] = (n, ok)
    return out


def calibration(d, pred, reps=2000, budget=2000):
    """Real disagreement pool, margin set exactly at the truth (H0 true).

    A valid test must accept in at most alpha of the random labelling orders.
    'naive' accepts when the labelled sample mean is below the margin.
    """
    y, ref, N = d['y'], d['ref_test'], len(d['y'])
    pool = np.flatnonzero(pred != ref)
    diff = (pred[pool] != y[pool]).astype(int) - (ref[pool] != y[pool]).astype(int)
    eps_true = diff.sum() / N
    K = len(pool)
    n = min(budget, K // 2)
    rng = np.random.default_rng(11)
    from constraintml_frontier.certify import FinitePoolBet
    acc = dict(exact=0, sequential=0, naive=0, peeking_naive=0)
    for r in range(reps):
        sample = diff[rng.permutation(K)[:n]]
        h = int((sample == 1).sum())
        acc['exact'] += exact_binary_pvalue(h, n, K, eps_true * N) <= ALPHA
        acc['naive'] += sample.mean() * K < eps_true * N
        run = np.cumsum(sample) / np.arange(1, n + 1)
        acc['peeking_naive'] += bool(np.any(run[50:] * K < eps_true * N))
        if r < 400:
            bet = FinitePoolBet(K, eps_true * N)
            for v in sample:
                if bet.update(int(v)) <= ALPHA:
                    acc['sequential'] += 1
                    break
    return dict(true_delta=float(eps_true), pool=K, sample=n, reps_exact=reps, reps_sequential=400,
                false_accept_exact=acc['exact'] / reps, false_accept_sequential=acc['sequential'] / 400,
                false_accept_naive=acc['naive'] / reps,
                false_accept_naive_with_peeking=acc['peeking_naive'] / reps)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', default='results')
    ap.add_argument('--datasets', nargs='+', default=list(DATASETS))
    ap.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, methods, calib, details = [], [], [], {}
    start = time.time()
    for name in a.datasets:
        for seed in a.seeds:
            row, det, d, ladder, defers = run_one(name, seed)
            rows.append(row)
            details[f'{name}_{seed}'] = det
            print(row, flush=True)
            # Method comparison uses the most conservative rung, fixed by validation.
            for m, (used, ok) in label_methods(name, seed, d, ladder[0]).items():
                methods.append(dict(dataset=name, seed=seed, method=m, labels=used, certified=bool(ok),
                                    batch=len(d['y'])))
            if seed == a.seeds[0]:
                calib.append(dict(dataset=name, **calibration(d, ladder[-1])))
                print(calib[-1], flush=True)
    pd.DataFrame(rows).to_csv(out / 'cascade_results.csv', index=False)
    pd.DataFrame(methods).to_csv(out / 'label_methods.csv', index=False)
    pd.DataFrame(calib).to_csv(out / 'calibration.csv', index=False)
    (out / 'audit_details.json').write_text(json.dumps(details, indent=1, default=float))
    (out / 'environment.json').write_text(json.dumps(dict(
        python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__,
        platform=platform.platform(), epsilon=EPS, alpha=ALPHA, seeds=a.seeds,
        seconds=time.time() - start), indent=2))


if __name__ == '__main__':
    main()
