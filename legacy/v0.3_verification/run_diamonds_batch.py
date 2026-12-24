"""Retrospective demonstration; same holdout as the released search, not new validation."""
from pathlib import Path
import tempfile
import pandas as pd
import numpy as np
from constraintml_frontier.datasets import benchmark
from constraintml_frontier.batch import make_plan, finish_plan

root=Path(__file__).resolve().parent
splits,features,groups,source=benchmark('diamonds','data_cache',3,7)
X,y=splits[2]; df=pd.DataFrame(X,columns=features); df['id']=['diamond-'+str(i) for i in range(len(y))]; df['weight_stratum']=np.where(df.carat<1,'under_1_carat','at_least_1_carat')
models=root/'diamonds_strong_seed7'; out=root/'diamonds_batch'
with tempfile.TemporaryDirectory() as t:
    batch=Path(t)/'batch.csv'; df.to_csv(batch,index=False)
    lock=make_plan(batch,'id','weight_stratum',models/'reference.joblib',models/'candidate.joblib',out,4000,.01,.05,seed=1907)
    selected=set(i for p in lock['plan'].values() for i in p['ids'])
    labels=pd.DataFrame({'id':df.id,'target':y}); labels=labels[labels.id.isin(selected)]; lp=Path(t)/'labels.csv'; labels.to_csv(lp,index=False)
    print(finish_plan(out/'plan.json',batch,models/'reference.joblib',models/'candidate.joblib',lp,'target',out/'audit.json'))
