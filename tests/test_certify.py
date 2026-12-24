import json
import numpy as np
import pandas as pd
import pytest
from scipy.stats import hypergeom
from constraintml_frontier.certify import exact_binary_pvalue, FinitePoolBet, BoundedBet
from constraintml_frontier.disagreement import audit_pair, audit_ladder, priority_order, LabelStore, pool_of
from constraintml_frontier.cascade import plan_ladder, cascade_predictions, break_even_records
from constraintml_frontier.cli import main


def test_exact_size_by_full_enumeration():
    """Every null configuration of a small pool rejects with probability <= alpha."""
    for pool in (5, 17, 40):
        for n in (1, pool // 2, pool):
            for limit in (-2.5, 0, 1.3, 4):
                for H in range(pool + 1):
                    if 2 * H - pool < limit:
                        continue          # not a null configuration
                    size = sum(hypergeom.pmf(h, pool, H, n) for h in range(max(0, n - pool + H), min(n, H) + 1)
                               if exact_binary_pvalue(h, n, pool, limit) <= .05)
                    assert size <= .05 + 1e-12


@pytest.mark.parametrize('limit', [-3., 0., 2.])
def test_sequential_size_on_boundary(limit):
    pool = 60
    d = np.zeros(pool, int)
    harm = int((pool + limit) // 2 + 1)
    d[:harm], d[harm:] = 1, -1
    assert d.sum() >= limit
    rng, hits = np.random.default_rng(0), 0
    for _ in range(1500):
        bet = FinitePoolBet(pool, limit)
        hits += any(bet.update(int(v)) <= .1 for v in rng.permutation(d))
    assert hits / 1500 <= .1


def test_wealth_mean_at_most_one_exactly():
    """Enumerate all draw orders of a tiny null pool: E[wealth_t] <= 1 at each t."""
    from itertools import permutations
    d, limit = (1, 1, 0, -1, -1), 0
    orders = list(permutations(range(5)))
    for t in range(1, 5):
        values = []
        for o in orders:
            bet = FinitePoolBet(5, limit)
            for i in o[:t]:
                bet.update(d[i])
            values.append(bet.wealth.mean())
        assert np.mean(values) <= 1 + 1e-12


def test_certain_rejection_is_only_when_arithmetic():
    bet = FinitePoolBet(10, 4)
    for _ in range(3):
        bet.update(-1)
    assert bet.p_value > 0
    bet.update(-1)                      # best remaining total is 6 - 4 = 2 < 4
    assert bet.p_value == 0


def test_bounded_bet_controls_size_and_has_power():
    rng, hits = np.random.default_rng(3), 0
    for _ in range(500):
        bet = BoundedBet(1.0, 0.0)
        hits += any(bet.update(z) <= .05 for z in rng.choice([-1., 1.], 200))
    assert hits / 500 <= .05
    bet = BoundedBet(1.0, 0.0)
    assert any(bet.update(z) <= .05 for z in rng.uniform(-1, -.2, 200))


def test_zero_label_certificate():
    ref = np.zeros(1000, int)
    cand = ref.copy()
    cand[:5] = 1
    store = LabelStore(lambda i: (_ for _ in ()).throw(AssertionError('no label should be bought')))
    r = audit_pair(cand, ref, store, priority_order(1000, 0), epsilon=.01)
    assert r['accepted'] and r['labels_used'] == 0 and r['disagreement_rate'] == .005


def test_harmful_candidate_never_certified():
    y = np.random.default_rng(1).integers(0, 2, 4000)
    cand = y.copy()
    cand[:600] = 1 - cand[:600]
    r = audit_pair(cand, y, LabelStore(lambda i: y[i]), priority_order(4000, 5))
    assert not r['accepted']


def test_priority_prefix_is_uniform_on_subset():
    mask = np.zeros(20, bool)
    mask[[2, 7, 11, 19]] = True
    counts = {}
    for seed in range(4000):
        order = priority_order(20, seed)
        first = int(order[mask[order]][0])
        counts[first] = counts.get(first, 0) + 1
    assert all(abs(v / 4000 - .25) < .03 for v in counts.values())


def test_ladder_stops_at_first_failure_and_reuses_labels():
    y = np.random.default_rng(2).integers(0, 2, 3000)
    good, bad = y.copy(), 1 - y
    r = audit_ladder([good, bad, good], y, LabelStore(lambda i: y[i]), priority_order(3000, 1))
    assert r['certified_rung'] == 0 and len(r['rungs']) == 2


def test_plan_and_cascade_monotone():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 5000)
    conf = rng.uniform(.5, 1, 5000)
    cheap = np.where(rng.uniform(size=5000) < conf, y, 1 - y)
    ladder = plan_ladder(y, cheap, conf, y, epsilon=.05)
    taus = [r['tau'] for r in ladder]
    assert taus == sorted(taus, reverse=True)
    pools = [set(pool_of(cascade_predictions(cheap, conf, y, t)[0], y)) for t in taus]
    assert all(a <= b for a, b in zip(pools, pools[1:]))
    assert break_even_records(10, 2.0, 0) == float('inf')


def test_round_by_round_workflow(tmp_path):
    rng = np.random.default_rng(8)
    y = rng.integers(0, 2, 3000)
    cand = np.where(rng.uniform(size=3000) < .03, 1 - y, y)
    ref = np.where(rng.uniform(size=3000) < .03, 1 - y, y)
    pd.DataFrame(dict(id=range(3000), ref=ref, cheap=cand)).to_csv(tmp_path / 'p.csv', index=False)
    main(['lock', '--predictions', str(tmp_path / 'p.csv'), '--unit-id', 'id', '--reference', 'ref',
          '--candidates', 'cheap', '--epsilon', '.02', '--seed', '3', '--out', str(tmp_path / 'lock')])
    have = {}
    for _ in range(20):
        labels = tmp_path / 'lab.csv'
        pd.DataFrame(dict(id=list(have), truth=list(have.values()))).to_csv(labels, index=False)
        main(['certify', '--lock', str(tmp_path / 'lock'), '--labels', str(labels), '--target', 'truth',
              '--request', '50', '--out', str(tmp_path / 'r.json')])
        r = json.loads((tmp_path / 'r.json').read_text())
        if r['status'] == 'FINISHED':
            break
        assert r['ids_to_label_next']
        have.update({i: y[int(i)] for i in r['ids_to_label_next']})
    assert r['status'] == 'FINISHED' and r['certified_candidate'] == 'cheap'
    (tmp_path / 'lock' / 'predictions.locked.csv').write_text('tampered')
    with pytest.raises(SystemExit):
        main(['certify', '--lock', str(tmp_path / 'lock')])


def test_class_certificate_blocks_hidden_minority_harm():
    """Overall error is fine, the rare class is damaged: only the class audit sees it."""
    from constraintml_frontier.disagreement import audit_ladder_classwise
    rng = np.random.default_rng(5)
    y = (rng.uniform(size=20000) < .1).astype(int)
    ref = y.copy()
    flip = rng.uniform(size=20000)
    ref[(y == 0) & (flip < .05)] = 1           # reference has false alarms
    cand = ref.copy()
    cand[(y == 0) & (ref == 1)] = 0            # candidate removes them...
    cand[(y == 1) & (flip < .2)] = 0           # ...but misses a fifth of the rare class
    store = lambda: LabelStore(lambda i: y[i])
    order = priority_order(20000, 9)
    assert audit_ladder([cand], ref, store(), order)['certified_rung'] == 0
    assert audit_ladder_classwise([cand], ref, store(), order, (0, 1))['certified_rung'] == -1
    assert audit_ladder_classwise([ref], ref, store(), order, (0, 1))['certified_rung'] == 0


def test_class_audit_size_on_boundary():
    from constraintml_frontier.disagreement import audit_class
    N, eps = 3000, .02
    y = np.zeros(N, int)
    y[:600] = 1
    ref = y.copy()
    cand = y.copy()
    cand[:12] = 0                              # class-1 increase exactly eps: H0 true
    hits = 0
    for seed in range(600):
        r = audit_class(cand, ref, LabelStore(lambda i: y[i]), priority_order(N, seed), 1,
                        epsilon=eps, prevalence_sample=800)
        hits += r['accepted']
    assert hits / 600 <= .05


def test_guarded_plan_protects_both_classes_on_validation():
    from constraintml_frontier.cascade import plan_guarded_ladder
    rng = np.random.default_rng(6)
    y = (rng.uniform(size=8000) < .2).astype(int)
    conf = rng.uniform(.5, 1, 8000)
    cheap = np.where(rng.uniform(size=8000) < conf, y, 1 - y)
    for rung in plan_guarded_ladder(y, cheap, conf, y, epsilon=.02):
        pred, _ = cascade_predictions(cheap, conf, y, rung['tau'])
        for c in (0, 1):
            assert np.mean(pred[y == c] != c) <= rung['margin'] * .02 + 1e-12


def test_wealth_is_monotone_in_the_threshold_on_the_null():
    """Lemma used by the class certificate: a smaller threshold is never easier."""
    rng = np.random.default_rng(12)
    for _ in range(400):
        pool = int(rng.integers(2, 40))
        d = rng.integers(-1, 2, pool)
        high = float(d.sum())                      # null true at this threshold
        low = high - float(rng.uniform(0, pool))
        a, b = FinitePoolBet(pool, low), FinitePoolBet(pool, high)
        for v in rng.permutation(d):
            a.update(int(v))
            b.update(int(v))
            assert a.p_value >= b.p_value - 1e-12


def test_label_format_cannot_fake_agreement(tmp_path):
    from constraintml_frontier import workflow
    y = np.arange(2000) % 2
    pd.DataFrame(dict(id=range(2000), ref=y, cheap=1 - y)).to_csv(tmp_path / 'p.csv', index=False)
    workflow.lock(tmp_path / 'p.csv', 'id', 'ref', ['cheap'], tmp_path / 'lock', seed=1)
    pd.DataFrame(dict(id=range(2000), truth=y.astype(float))).to_csv(tmp_path / 'l.csv', index=False)
    r = workflow.audit(tmp_path / 'lock', tmp_path / 'l.csv', 'truth')
    assert r['certified_candidate'] is None          # '1.0' must equal '1'
    pd.DataFrame(dict(id=range(2000), truth=['yes'] * 2000)).to_csv(tmp_path / 'bad.csv', index=False)
    with pytest.raises(ValueError):
        workflow.audit(tmp_path / 'lock', tmp_path / 'bad.csv', 'truth')
