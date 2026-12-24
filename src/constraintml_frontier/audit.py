"""Fixed-sample paired non-inferiority, conditional on locked predictors."""
from math import log, sqrt
import numpy as np
from scipy.stats import beta


def binomial_upper(k: int, n: int, alpha: float) -> float:
    """One-sided Clopper-Pearson upper limit, including boundary cases."""
    if not 0 <= k <= n or not 0 < alpha < 1 or n < 1:
        raise ValueError('invalid binomial parameters')
    return 1.0 if k == n else float(beta.isf(alpha, k+1, n-k))


def paired_upper(harm: int, benefit: int, n: int, alpha: float) -> float:
    """Conservative exact finite-sample upper bound for p(harm)-p(benefit).

    Allocate alpha/3 each to lower and upper discordance limits and the
    upper conditional harm probability. Select the endpoint by sign.
    """
    k = harm + benefit
    q_hi = binomial_upper(k, n, alpha/3)
    q_lo = 1-binomial_upper(n-k, n, alpha/3)
    theta = binomial_upper(harm, k, alpha/3) if k else 1.0
    sign = 2*theta-1
    return (q_hi if sign>=0 else q_lo)*sign


def upper(d: np.ndarray, alpha: float, method: str) -> float:
    """One-sided upper bound for the mean of bounded differences in [-1,1]."""
    n = len(d)
    if method == 'exact':
        if not np.isin(d, [-1,0,1]).all():
            raise ValueError('exact method requires ternary loss differences')
        return paired_upper(int((d==1).sum()), int((d==-1).sum()), n, alpha)
    if method == 'hoeffding':
        return min(1., float(d.mean()) + sqrt(2*log(1/alpha)/n))
    if method == 'bernstein':
        if n < 2:
            return 1.0
        # Maurer-Pontil bound applied to (D+1)/2 in [0,1].
        return min(1., float(d.mean()) + sqrt(2*float(d.var(ddof=1))*log(2/alpha)/n) + 14*log(2/alpha)/(3*(n-1)))
    raise ValueError('unknown audit method')


def audit_differences(d, groups, epsilon=.01, alpha=.05, scope='finite', method='exact'):
    """Separate global intersection-union test from simultaneous intervals.

    A population ACCEPT is conditional on declared independent units. Finite
    PASS is descriptive only and is never an automatic deployment approval.
    """
    d=np.asarray(d,dtype=float)
    if d.ndim!=1 or not len(d) or not np.isfinite(d).all() or np.abs(d).max()>1:
        raise ValueError('nonempty bounded differences required')
    if not 0<=epsilon<=1 or not 0<alpha<1 or scope not in ('finite','iid'):
        raise ValueError('invalid audit options')
    if 'overall' in groups:
        raise ValueError('overall is a reserved audit group')
    masks={'overall':np.ones(len(d),bool), **groups}
    rows=[]
    for name,mask in masks.items():
        mask=np.asarray(mask)
        if mask.shape!=d.shape or mask.dtype!=bool:
            raise ValueError('group must be an aligned boolean mask')
        a=d[mask]; n=len(a)
        row={'group':str(name),'n':n,'delta':float(a.mean()) if n else None,
             'harm':int((a>0).sum()),'benefit':int((a<0).sum()),'discordance':int((a!=0).sum()),
             'gate_upper':None,'lower':None,'upper':None}
        if n and scope=='iid':
            row.update(gate_upper=upper(a,alpha,method),
                       upper=upper(a,alpha/(2*len(masks)),method),
                       lower=-upper(-a,alpha/(2*len(masks)),method))
        rows.append(row)
    observed=all(r['delta'] is not None and r['delta']<=epsilon for r in rows)
    if scope=='finite':
        decision='ABSTAIN'; reason='Fixed holdout only; no population sampling claim.'
    elif any(r['lower'] is not None and r['lower']>epsilon for r in rows):
        decision='USE_BASELINE'; reason='Simultaneous lower bound exceeds margin.'
    elif all(r['gate_upper'] is not None and r['gate_upper']<epsilon for r in rows):
        decision='ACCEPT'; reason='All one-sided non-inferiority tests pass (intersection-union gate).'
    else:
        decision='ABSTAIN'; reason='Non-inferiority not established for every group.'
    return dict(decision=decision,reason=reason,observed_pass=observed,epsilon=epsilon,alpha=alpha,scope=scope,method=method,groups=rows)


def paired_audit(y,candidate,reference,classes,epsilon=.01,alpha=.05,scope='finite',method='exact'):
    """Audit paired classification errors, overall and for every true class."""
    y,candidate,reference=map(np.asarray,(y,candidate,reference))
    if y.ndim!=1 or y.shape!=candidate.shape or y.shape!=reference.shape:
        raise ValueError('aligned one-dimensional arrays required')
    d=(candidate!=y).astype(int)-(reference!=y).astype(int)
    return audit_differences(d,{f'class:{c}':y==c for c in classes},epsilon,alpha,scope,method)
