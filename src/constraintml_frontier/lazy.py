"""Audit costly reference predictions on demand before acquiring the remaining features."""
import numpy as np
import pandas as pd
from .certify import FinitePoolBet
from .disagreement import _checked_order, _difference


def audit_lazy_ladder(cheap, conf, thresholds, read_reference, labels, order, *,
                      epsilon=.01, alpha=.05, chunk=128, strata=None):
    """Return predictions and an acquisition ledger for one locked batch.

    read_reference(indices) returns deterministic full-model predictions on just
    those indices (including acquiring extra features). labels is a LabelStore.
    Thresholds are fixed before auditing. Each rung checks all specified strata
    and the full batch. References are cached across tests and final deferrals.
    Assumes each read_reference query buys the additional features of one record.
    """
    cheap,conf=np.asarray(cheap),np.asarray(conf,float)
    n=len(cheap)
    order=_checked_order(order,n)
    if cheap.ndim!=1 or conf.shape!=cheap.shape or not n or pd.isna(cheap).any() or not np.isfinite(conf).all():
        raise ValueError('aligned nonempty predictions and confidence required')
    if not 0 < epsilon <= 1 or not 0 < alpha < 1 or chunk < 1 or int(chunk)!=chunk:
        raise ValueError('invalid contract')
    masks=[]
    for tau in thresholds:
        t=np.asarray(tau,float)
        if t.ndim==1:
            if not np.issubdtype(cheap.dtype,np.integer) or cheap.min()<0 or cheap.max()>=len(t):
                raise ValueError('class-specific threshold requires integer class codes')
            t=t[cheap]
        if np.isnan(t).any() or np.ndim(t)>1:
            raise ValueError('invalid threshold')
        masks.append(conf>=t)
    if not masks:
        raise ValueError('empty ladder')
    groups=[('all',np.ones(n,bool))]
    if strata is not None:
        strata=np.asarray(strata)
        if strata.shape!=cheap.shape or pd.isna(strata).any():
            raise ValueError('invalid strata')
        groups.extend((str(g),strata==g) for g in np.unique(strata))
    reference={}
    def acquire(ids):
        missing=np.array([i for i in ids if int(i) not in reference],dtype=int)
        if len(missing):
            pred=np.asarray(read_reference(missing))
            if pred.shape!=missing.shape or pd.isna(pred).any():
                raise ValueError('reference callback must return one label per index')
            reference.update(zip(missing.tolist(),pred.tolist()))
    rungs=[]; chosen=-1
    for k,keep in enumerate(masks):
        results=[]
        for g,mask in groups:
            queue=order[(keep&mask)[order]]
            bet=FinitePoolBet(len(queue),epsilon*int(mask.sum()))
            used=0
            for start in range(0,len(queue),chunk):
                if bet.p_value<=alpha: break
                block=queue[start:start+chunk]
                acquire(block)
                for i in block:
                    r=reference[int(i)]
                    if r==cheap[i]:
                        d=0
                    else:
                        truth=labels(i)
                        if truth is None:
                            raise ValueError('lazy audit requires requested truth labels')
                        d=_difference(truth,cheap[i],r)
                    p=bet.update(d);used+=1
                    if p<=alpha:break
            results.append(dict(group=g,passed=bet.p_value<=alpha,p_value=bet.p_value,draws=used))
        passed=all(g['passed'] for g in results)
        rungs.append(dict(rung=k,passed=passed,groups=results,references=len(reference),labels=labels.bought))
        if not passed:break
        chosen=k
    audit_count=len(reference)
    defer=~masks[chosen] if chosen>=0 else np.ones(n,bool)
    acquire(np.flatnonzero(defer))
    out=cheap.astype(object,copy=True)
    for i in np.flatnonzero(defer):out[i]=reference[int(i)]
    return dict(predictions=out,certified_rung=chosen,labels_bought=labels.bought,
                audit_reference_count=audit_count,total_reference_count=len(reference),
                deferrals=int(defer.sum()),rungs=rungs)
