"""Design-based paired audit of a locked finite batch, without IID assumptions."""
import numpy as np
from scipy.stats import hypergeom


def count_upper(k: int, n: int, N: int, alpha: float) -> int:
    """Invert lower hypergeometric tail for an upper population count.

    If a simple random sample of n out of N contains k successes, return
    the largest M with P_M(K <= k) > alpha, bounded by feasible counts.
    """
    if not 0<=k<=n<=N or n<1 or not 0<alpha<1: raise ValueError('invalid finite audit counts')
    lo,hi=k,N-n+k
    while lo<hi:
        mid=(lo+hi+1)//2
        if hypergeom.cdf(k,N,mid,n)>alpha: lo=mid
        else: hi=mid-1
    return lo


def difference_upper(harm: int, benefit: int, n: int, N: int, alpha: float) -> float:
    """One-sided bound on finite-batch mean paired loss difference."""
    if harm<0 or benefit<0 or harm+benefit>n: raise ValueError('invalid discordant counts')
    h=count_upper(harm,n,N,alpha/2)
    b=N-count_upper(n-benefit,n,N,alpha/2)
    return (h-b)/N


def draw_plan(ids, strata, sample_per_stratum, seed):
    """Draw uniform samples without replacement within known fixed strata."""
    ids=np.asarray(ids,dtype=str); strata=np.asarray(strata,dtype=str)
    if ids.ndim!=1 or ids.shape!=strata.shape or len(set(ids))!=len(ids) or not len(ids) or sample_per_stratum<1: raise ValueError('unique aligned IDs and positive sample size required')
    rng=np.random.default_rng(seed); plan={}
    for g in sorted(set(strata)):
        available=np.flatnonzero(strata==g); n=min(len(available),sample_per_stratum)
        picked=rng.choice(available,n,replace=False)
        plan[str(g)]={'N':len(available),'ids':ids[picked].tolist()}
    return plan


def audit_plan(plan, differences, epsilon=.01, alpha=.05):
    """Audit exactly the sampled IDs; group membership is known before labels.

    All-strata acceptance is an intersection-union test. Simultaneous bounds
    are separately supplied for individual strata and weighted overall risk.
    """
    if not plan or not 0<epsilon<=1 or not 0<alpha<1: raise ValueError('invalid finite contract')
    expected=[i for p in plan.values() for i in p['ids']]
    if len(expected)!=len(set(expected)) or set(expected)!=set(differences): raise ValueError('labels must match locked sample IDs exactly')
    rows=[]
    for g,p in plan.items():
        d=np.array([differences[i] for i in p['ids']]); n=len(d); N=p['N']
        if not np.isin(d,[-1,0,1]).all(): raise ValueError('finite audit requires paired binary losses')
        h=int((d==1).sum()); b=int((d==-1).sum())
        rows.append({'stratum':g,'N':N,'n':n,'harm':h,'benefit':b,'sample_delta':float(d.mean()),'gate_upper':difference_upper(h,b,n,N,alpha),'upper':difference_upper(h,b,n,N,alpha/(2*len(plan))),'lower':-difference_upper(b,h,n,N,alpha/(2*len(plan)))})
    N=sum(r['N'] for r in rows); low=sum(r['N']*r['lower'] for r in rows)/N; hi=sum(r['N']*r['upper'] for r in rows)/N
    decision='ACCEPT_BATCH' if all(r['gate_upper']<epsilon for r in rows) else ('USE_BASELINE' if any(r['lower']>epsilon for r in rows) else 'ABSTAIN')
    return {'decision':decision,'scope':'locked finite batch only; no future-population claim','epsilon':epsilon,'alpha':alpha,'population_rows':N,'sample_rows':len(expected),'strata':rows,'overall_simultaneous_interval':[low,hi]}
