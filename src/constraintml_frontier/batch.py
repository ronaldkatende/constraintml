"""Two-step locked sampling workflow for classification audits on fixed batches."""
import json, secrets
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from .datasets import sha256
from .engine import save_json, predict
from .finite import draw_plan, audit_plan


def table(path, **kwargs):
    """Read CSV or Parquet; preserve ID string representation for CSV."""
    return pd.read_parquet(path,**kwargs) if str(path).lower().endswith('.parquet') else pd.read_csv(path,**kwargs)


def make_plan(batch, unit_id, stratum, reference, candidate, out, sample_size, epsilon, alpha, seed=None):
    """Lock a batch and both fitted models before random label sampling."""
    if not 0<epsilon<=1 or not 0<alpha<1: raise ValueError('invalid audit contract')
    out=Path(out)
    if out.exists(): raise FileExistsError(f'output exists: {out}')
    df=table(batch,**({'dtype':{unit_id:str,**({stratum:str} if stratum else {})}} if not str(batch).lower().endswith('.parquet') else {})); required=[unit_id]+([stratum] if stratum else [])
    if df[required].isna().any().any(): raise ValueError('IDs and strata cannot be missing')
    ids=df[unit_id].astype(str); groups=df[stratum].astype(str) if stratum else np.repeat('all',len(df))
    models=[joblib.load(p) for p in (reference,candidate)]
    if any(m['task']!='classification' for m in models): raise ValueError('batch audit supports classification only')
    for model in models:
        if not set(model['features'])<=set(df.columns): raise ValueError('batch is missing required model features')
    seed=secrets.randbits(64) if seed is None else seed
    plan=draw_plan(ids,groups,sample_size,seed)
    lock={'batch_sha256':sha256(batch),'reference_sha256':sha256(reference),'candidate_sha256':sha256(candidate),'unit_id':unit_id,'stratum':stratum,'epsilon':epsilon,'alpha':alpha,'seed':seed,'plan':plan}
    out.mkdir(parents=True,exist_ok=False); save_json(out/'plan.json',lock)
    # List only sampled IDs, not sensitive covariates. Obtain labels separately.
    pd.DataFrame({unit_id:[i for p in plan.values() for i in p['ids']]}).to_csv(out/'sample_ids.csv',index=False)
    return lock


def finish_plan(lock_path,batch,reference,candidate,labels,target,out):
    """Verify locked files and evaluate only the prespecified labelled sample."""
    out=Path(out)
    if out.exists(): raise FileExistsError(f'output exists: {out}')
    lock=json.loads(Path(lock_path).read_text()); unit=lock['unit_id']
    for p,key in ((batch,'batch_sha256'),(reference,'reference_sha256'),(candidate,'candidate_sha256')):
        if sha256(p)!=lock[key]: raise ValueError(f'locked input changed: {p}')
    df=table(batch,**({'dtype':{unit:str}} if not str(batch).lower().endswith('.parquet') else {})); df[unit]=df[unit].astype(str); df=df.set_index(unit,verify_integrity=True)
    lab=table(labels,**({'dtype':{unit:str}} if not str(labels).lower().endswith('.parquet') else {})); lab[unit]=lab[unit].astype(str)
    if lab[[unit,target]].isna().any().any(): raise ValueError('missing labels or IDs')
    lab=lab.set_index(unit,verify_integrity=True)
    ids=[i for p in lock['plan'].values() for i in p['ids']]
    if set(lab.index)!=set(ids): raise ValueError('labels must match locked sample IDs')
    sample=df.loc[ids]; y=lab.loc[ids,target].to_numpy(); preds=[]
    for path in (reference,candidate):
        obj=joblib.load(path); X=sample[obj['features']].to_numpy(np.float32); p,_=predict(obj['model'],X,list(range(X.shape[1]))); preds.append(p)
    d=(preds[1]!=y).astype(int)-(preds[0]!=y).astype(int)
    result=audit_plan(lock['plan'],dict(zip(ids,d)),lock['epsilon'],lock['alpha']); result['plan_sha256']=sha256(lock_path)
    save_json(out,result); return result
