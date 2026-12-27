"""Audits that spend labels only where the candidate and reference disagree.

For any loss that depends on the prediction and the label, a unit on which the
two models output the same class has paired difference exactly zero. So
    risk(candidate) - risk(reference) = (1/N) * sum_{i in A} d_i,
where A = {i : candidate_i != reference_i} is known before any label is bought.
The identity is elementary and is used by prior work (see docs/RELATED_WORK.md).
Here it is combined with exact sampling without replacement from A, and with a
ladder of cascades that shares one labelling order.
"""
import numpy as np
import pandas as pd
from .certify import exact_binary_pvalue, FinitePoolBet
from .finite import count_upper


def pool_of(candidate, reference, mask=None):
    """Indices on which the two models disagree (optionally within a stratum)."""
    differ = np.asarray(candidate) != np.asarray(reference)
    if mask is not None:
        differ &= np.asarray(mask, bool)
    return np.flatnonzero(differ)


def priority_order(n_units: int, seed: int) -> np.ndarray:
    """One random permutation, fixed before labelling and shared by all audits.

    Restricting a uniform permutation to any pre-specified subset A gives a
    uniform permutation of A, so the first m members of A in this order are a
    simple random sample of size m from A.
    """
    return np.random.default_rng(seed).permutation(n_units)


class LabelStore:
    """Buys each label once and counts how many were bought."""

    def __init__(self, oracle):
        self.oracle, self.cache = oracle, {}

    def __call__(self, i: int):
        i = int(i)
        if i not in self.cache:
            y = self.oracle(i)
            if y is None:               # not labelled yet
                return None
            self.cache[i] = y
        return self.cache[i]

    @property
    def bought(self) -> int:
        return len(self.cache)


def _difference(y, c, r) -> int:
    return int(c != y) - int(r != y)


def _checked_order(order, n):
    order = np.asarray(order)
    if order.ndim != 1 or len(order) != n or not np.issubdtype(order.dtype, np.integer):
        raise ValueError('order must be a permutation of all unit indices')
    if n and (order.min() < 0 or order.max() >= n or not np.all(np.bincount(order, minlength=n) == 1)):
        raise ValueError('order must be a permutation of all unit indices')
    return order


def audit_pair(candidate, reference, labels: LabelStore, order, *, epsilon=.01,
               alpha=.05, mask=None, max_labels=None, method='sequential', binary=None,
               request=200):
    """Test H0: error(candidate) - error(reference) >= epsilon on a locked batch.

    method='sequential' stops as soon as the evidence suffices (valid at any
    stopping time). method='exact' draws exactly max_labels and applies the
    hypergeometric test; it needs binary labels.
    """
    candidate, reference = np.asarray(candidate), np.asarray(reference)
    if candidate.shape != reference.shape or candidate.ndim != 1:
        raise ValueError('aligned one-dimensional predictions required')
    if pd.isna(candidate).any() or pd.isna(reference).any():
        raise ValueError('missing predictions')
    if not 0 <= epsilon <= 1 or not 0 < alpha < 1:
        raise ValueError('invalid contract')
    order = _checked_order(order, len(candidate))
    if mask is not None:
        mask = np.asarray(mask)
        if mask.shape != candidate.shape or mask.dtype != bool:
            raise ValueError('mask must be boolean and aligned with predictions')
    if max_labels is not None and max_labels < 0 or request <= 0:
        raise ValueError('invalid label budget or request')
    size = int(len(candidate) if mask is None else np.sum(mask))
    if size == 0:
        raise ValueError('empty stratum')
    in_pool = np.zeros(len(candidate), bool)
    in_pool[pool_of(candidate, reference, mask)] = True
    queue = order[in_pool[order]]
    pool, limit = len(queue), epsilon * size
    cap = pool if max_labels is None else min(int(max_labels), pool)
    start = labels.bought
    harm = benefit = used = 0
    needs = []
    if method == 'exact':
        if binary is not True:
            raise ValueError('exact method requires explicit binary=True and a binary task')
        for i in queue[:cap]:
            y = labels(i)
            if y is None:
                raise ValueError('the exact test needs every drawn label')
            d = _difference(y, candidate[i], reference[i])
            if d == 0:
                raise ValueError('exact method requires a binary task')
            harm += d == 1
            benefit += d == -1
        used = cap
        p = exact_binary_pvalue(harm, used, pool, limit)
    elif method == 'sequential':
        bet = FinitePoolBet(pool, limit)
        p = bet.p_value
        for i in queue[:cap]:
            if p <= alpha:
                break
            y = labels(i)
            if y is None:
                needs = [int(j) for j in queue[used:used + request]]
                break
            d = _difference(y, candidate[i], reference[i])
            harm += d == 1
            benefit += d == -1
            used += 1
            p = bet.update(d)
    else:
        raise ValueError('method must be sequential or exact')
    return dict(accepted=bool(p <= alpha), p_value=float(p), units=size, pool=pool,
                disagreement_rate=pool / size, labels_used=used,
                new_labels=labels.bought - start, harm=int(harm), benefit=int(benefit),
                sample_delta_on_pool=(harm - benefit) / used if used else 0.0,
                exhausted=used == pool, needs=needs, epsilon=epsilon, alpha=alpha, method=method)


def audit_ladder(ladder, reference, labels: LabelStore, order, *, epsilon=.01,
                 alpha=.05, strata=None, max_labels=None, method='sequential', request=200):
    """Fixed-sequence certification of an ordered list of candidates.

    ladder is a list of prediction arrays ordered, before any audit label is
    seen, from most conservative to most aggressive. Each rung is tested at full
    level alpha and testing stops at the first failure, which controls the
    probability of accepting *any* rung whose true difference is >= epsilon at
    alpha. With strata (known before labelling) a rung passes only if every
    stratum passes (intersection-union, no extra correction).
    """
    if not ladder:
        raise ValueError('empty ladder')
    groups = {'all': None}
    if strata is not None:
        strata = np.asarray(strata)
        groups.update({f'stratum:{g}': strata == g for g in np.unique(strata)})
    rungs, certified = [], -1
    for k, candidate in enumerate(ladder):
        results = {name: audit_pair(candidate, reference, labels, order, epsilon=epsilon,
                                    alpha=alpha, mask=mask, max_labels=max_labels, method=method,
                                    request=request)
                   for name, mask in groups.items()}
        passed = all(r['accepted'] for r in results.values())
        rungs.append(dict(rung=k, accepted=passed, labels_total=labels.bought, groups=results))
        if not passed:
            break
        certified = k
    last = rungs[-1]['groups'].values()
    pending = [r for r in last if r['needs']]
    failed = [r for r in last if not r['accepted'] and not r['needs']]
    status = 'NEEDS_LABELS' if pending and not failed else 'FINISHED'
    # Keep audit order: the test consumes labels strictly in this sequence.
    needed = list(dict.fromkeys(i for r in pending for i in r['needs'])) if status == 'NEEDS_LABELS' else []
    return dict(status=status, needed_units=needed, certified_rung=certified, labels_bought=labels.bought, rungs=rungs,
                epsilon=epsilon, alpha=alpha,
                scope='this locked batch and the declared strata; randomness is the labelling order')


def audit_class(candidate, reference, labels: LabelStore, order, cls, *, epsilon=.01,
                alpha=.05, prevalence_sample=1000, prevalence_share=.1):
    """Test H0: error increase WITHIN true class `cls` >= epsilon.

    The class size N_c is unknown before labelling. A uniform sample of the batch
    (the first units of the shared order) gives a lower bound N_low <= N_c that
    fails with probability at most alpha*prevalence_share. The disagreement pool
    is then tested against total epsilon*N_low at the remaining level.
    """
    candidate, reference = np.asarray(candidate), np.asarray(reference)
    N = len(candidate)
    if candidate.shape != reference.shape or candidate.ndim != 1 or not N:
        raise ValueError("aligned non-empty predictions required")
    order = _checked_order(order, N)
    if not 0 <= epsilon <= 1 or not 0 < alpha < 1 or not 0 < prevalence_share < 1 or prevalence_sample <= 0:
        raise ValueError("invalid class audit contract")
    m = min(int(prevalence_sample), N)
    hits = 0
    for i in order[:m]:
        y = labels(i)
        if y is None:
            raise ValueError('class audit needs the prevalence sample labelled')
        hits += y == cls
    alpha_n = alpha * prevalence_share
    low = N - count_upper(m - hits, m, N, alpha_n) if m < N else hits
    queue = order[(candidate != reference)[order]]
    bet = FinitePoolBet(len(queue), epsilon * low)
    p, used = bet.p_value, 0
    for i in queue:
        if p <= alpha - alpha_n:
            break
        y = labels(i)
        if y is None:
            raise ValueError('class audit needs every drawn label')
        d = 0 if y != cls else _difference(y, candidate[i], reference[i])
        p = bet.update(d)
        used += 1
    return dict(accepted=bool(p <= alpha - alpha_n), p_value=float(p), cls=int(cls),
                class_size_lower_bound=int(low), pool=len(queue), pool_labels_used=used)


def audit_ladder_classwise(ladder, reference, labels: LabelStore, order, classes,
                           *, epsilon=.01, alpha=.05, prevalence_sample=1000):
    """Fixed-sequence ladder requiring the overall AND every true-class contract."""
    rungs, certified = [], -1
    for k, candidate in enumerate(ladder):
        overall = audit_pair(candidate, reference, labels, order, epsilon=epsilon, alpha=alpha)
        by_class = [audit_class(candidate, reference, labels, order, c, epsilon=epsilon, alpha=alpha,
                                prevalence_sample=prevalence_sample) for c in classes]
        passed = overall['accepted'] and all(r['accepted'] for r in by_class)
        rungs.append(dict(rung=k, accepted=passed, overall=overall, classes=by_class,
                          labels_total=labels.bought))
        if not passed:
            break
        certified = k
    return dict(certified_rung=certified, labels_bought=labels.bought, rungs=rungs,
                epsilon=epsilon, alpha=alpha)
