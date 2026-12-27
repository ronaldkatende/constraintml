"""Audit a later flight batch, audit demographic groups and measure actual CPU work.

Timing is measured with the weather columns held in memory, so it isolates
prediction/feature materialization, not the price of a weather subscription.
"""
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from run_v1 import (prepare, EPS, ALPHA, plan_ladder, cascade_predictions, priority_order,
                    LabelStore, audit_ladder, fit, confidence)
from data import DATASETS, CACHE
ROOT = Path(__file__).resolve().parents[1]


def validation_only(d):
    y, cp, conf, rp = (d[k] for k in ('y_val','cheap_val','conf_val','ref_val'))
    grid = np.append(np.unique(np.quantile(conf, np.linspace(0, 1, 401))), np.inf)
    # A conventional plug-in normal upper bound; no correction for threshold selection
    for tau in grid:
        pred, _ = cascade_predictions(cp, conf, rp, tau)
        diff = (pred != y).astype(float) - (rp != y)
        if diff.mean() + 2*diff.std(ddof=1)/np.sqrt(len(y)) < EPS:
            return tau
    return np.inf


def timed(fn, repeats=5):
    fn()
    times=[]
    for _ in range(repeats):
        t=time.process_time()
        fn()
        times.append(time.process_time()-t)
    return float(np.median(times))


def flight(seed):
    X,y,(tr,va,te),cheap,extra,meta=DATASETS['flights'](seed)
    cm=fit(X.iloc[tr],y[tr],cheap,seed)
    rm=fit(X.iloc[tr],y[tr],cheap+extra,seed)
    def cheap_score(idx):
        p=cm.predict_proba(X.iloc[idx][cheap].to_numpy())
        return cm.classes_[p.argmax(axis=1)],p.max(axis=1)
    def full(idx):
        return rm.predict(X.iloc[idx][cheap+extra].to_numpy())
    cv,sv=cheap_score(va); ct,st=cheap_score(te)
    rv,rt=full(va),full(te)
    d=dict(y_val=y[va],cheap_val=cv,conf_val=sv,ref_val=rv)
    plan=plan_ladder(y[va],cv,sv,rv,epsilon=EPS)
    preds=[cascade_predictions(ct,st,rt,p['tau']) for p in plan]
    store=LabelStore(lambda i:y[te[i]])
    order=priority_order(len(te),seed+1000)
    a=audit_ladder([p for p,_ in preds],rt,store,order,epsilon=EPS,alpha=ALPHA)
    k=a['certified_rung']; tau=plan[k]['tau'] if k>=0 else np.inf
    def live(tau):
        c,s=cheap_score(te)
        m=s<tau
        if m.any(): c[m]=full(te[m])
        return c
    def replay():
        c,s=cheap_score(te)
        r=full(te)
        candidates=[cascade_predictions(c,s,r,p['tau'])[0] for p in plan]
        store=LabelStore(lambda i:y[te[i]])
        result=audit_ladder(candidates,r,store,order,epsilon=EPS,alpha=ALPHA)
        return candidates[result['certified_rung']] if result['certified_rung']>=0 else r
    assert np.array_equal(live(tau),preds[k][0] if k>=0 else rt)
    assert np.array_equal(replay(),live(tau))
    rows=[]
    for method,t,l in [('validation_only',validation_only(d),0),('batch_audit',tau,store.bought)]:
        p,defer=cascade_predictions(ct,st,rt,t)
        delta=np.mean(p!=y[te])-np.mean(rt!=y[te])
        rows.append(dict(seed=seed,method=method,batch=len(te),threshold=t,deferral=defer,
                         delta=delta,exceeds=delta>=EPS,labels=l,saved_feature_units=.8*(1-defer)))
    cost=dict(seed=seed,batch=len(te),full_cpu_s=timed(lambda:full(te)),
              live_cascade_cpu_s=timed(lambda:live(tau)),cold_audit_cpu_s=timed(replay),
              audit_labels=store.bought,repeat=5)
    return rows,cost


def adult(seed):
    X,y,(_,_,te),*_=DATASETS['adult'](seed)
    raw=pd.read_csv(CACHE/'adult.data',header=None,skipinitialspace=True)
    d=prepare('adult',seed)
    y=d['y']; ref=d['ref_test']
    plan=plan_ladder(d['y_val'],d['cheap_val'],d['conf_val'],d['ref_val'],epsilon=EPS)
    made=[cascade_predictions(d['cheap_test'],d['conf_test'],ref,r['tau']) for r in plan]
    group=np.array([a+' / '+b for a,b in zip(raw.iloc[te,8].astype(str),raw.iloc[te,9].astype(str))])
    race=raw.iloc[te,8].astype(str).to_numpy()
    records=[]
    for mode,groups in [('overall',None),('race',race),('race_sex',group)]:
        st=LabelStore(lambda i:y[i])
        res=audit_ladder([p for p,_ in made],ref,st,priority_order(len(y),seed+1000),
                         epsilon=EPS,alpha=ALPHA,strata=groups)
        k=res['certified_rung']
        pred,defer=made[k] if k>=0 else (ref,1.)
        for dimension,values in [('race',race),('sex',raw.iloc[te,9].astype(str).to_numpy()),
                                  ('race_sex',group)]:
            for g in np.unique(values):
                m=values==g
                records.append(dict(seed=seed,mode=mode,dimension=dimension,group=g,n=m.sum(),
                                    delta=np.mean(pred[m]!=y[m])-np.mean(ref[m]!=y[m]),
                                    rung=k,labels=st.bought,deferral=defer,saved_feature_units=.8*(1-defer)))
    return records


def main():
    rows=[]; costs=[]; groups=[]
    with threadpool_limits(limits=1):
        for seed in range(1,6):
            r,c=flight(seed); rows+=r; costs.append(c); groups+=adult(seed)
            print(seed,r,c,flush=True)
    for name,table in [('drift_comparison',rows),('cpu_cost',costs),('adult_groups',groups)]:
        pd.DataFrame(table).to_csv(ROOT/'results'/f'{name}.csv',index=False)


if __name__=='__main__':
    main()
