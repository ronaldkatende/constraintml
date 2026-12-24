import numpy as np
from scipy.stats import hypergeom
import pytest
from constraintml_frontier.finite import count_upper, difference_upper, draw_plan, audit_plan


def test_count_coverage():
    for N in (10,25):
        for n in (1,5,N):
            for M in range(N+1):
                failure=sum(hypergeom.pmf(k,N,M,n) for k in range(n+1) if count_upper(k,n,N,.05)<M)
                assert failure<=.05+1e-12


def test_census_exact():
    assert difference_upper(3,1,10,10,.05)==pytest.approx(.2)


def test_finite_plan():
    ids=list(map(str,range(4000))); strata=np.repeat(['a','b'],2000)
    plan=draw_plan(ids,strata,550,7); d={i:0 for p in plan.values() for i in p['ids']}
    assert audit_plan(plan,d)['decision']=='ACCEPT_BATCH'
    d.pop(next(iter(d)))
    with pytest.raises(ValueError): audit_plan(plan,d)


def test_batch_lock(tmp_path):
    import pandas as pd, joblib
    from sklearn.dummy import DummyClassifier
    from constraintml_frontier.batch import make_plan, finish_plan
    X=np.arange(1000).reshape(-1,1); y=np.zeros(1000,int); est=DummyClassifier(strategy='most_frequent').fit(X,y)
    batch=tmp_path/'batch.csv'; pd.DataFrame({'id':[f'{i:05d}' for i in range(1000)],'x':X[:,0]}).to_csv(batch,index=False)
    m=tmp_path/'model.joblib'; joblib.dump({'model':est,'features':['x'],'task':'classification'},m)
    out=tmp_path/'plan'; lock=make_plan(batch,'id',None,m,m,out,550,.01,.05,7)
    lab=tmp_path/'labels.csv'; pd.DataFrame({'id':lock['plan']['all']['ids'],'y':0}).to_csv(lab,index=False)
    assert finish_plan(out/'plan.json',batch,m,m,lab,'y',tmp_path/'audit.json')['decision']=='ACCEPT_BATCH'
    with batch.open('a') as f: f.write('\n')
    with pytest.raises(ValueError): finish_plan(out/'plan.json',batch,m,m,lab,'y',tmp_path/'changed.json')
