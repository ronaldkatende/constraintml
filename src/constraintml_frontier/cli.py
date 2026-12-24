"""Command-line interface for reproducible resource audits."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from .datasets import benchmark, sha256
from .engine import search, predict
from .batch import make_plan, finish_plan
from . import workflow


def read_table(path,columns):
    """Read the requested columns with an actionable schema error."""
    try:
        return pd.read_parquet(path,columns=columns) if str(path).lower().endswith('.parquet') else pd.read_csv(path,usecols=columns)
    except (ValueError, KeyError) as e:
        raise ValueError(f'{path}: required columns {columns}; {e}') from e


def user_data(a):
    """Load pre-split data and detect exact row or unit overlap."""
    groups=json.loads(Path(a.groups).read_text()); features=[str(f) for fs in groups.values() for f in fs]
    if a.target in features or a.unit_id in features or a.unit_id==a.target: raise ValueError('target and unit ID must not be features')
    paths=[a.train,a.validation,a.test]; digests=[sha256(p) for p in paths]
    if len(set(digests))!=3: raise ValueError('identical split files forbidden')
    splits=[]; hashes=[]; units=[]
    for p in paths:
        df=read_table(p,features+[a.target]+([a.unit_id] if a.unit_id else [])); X=df[features].to_numpy(np.float32); y=df[a.target].to_numpy()
        # Hash canonical model input + target, independent of input file formatting.
        h=pd.util.hash_pandas_object(pd.DataFrame(X),index=False).to_numpy() ^ pd.util.hash_pandas_object(pd.Series(y),index=False).to_numpy()
        hashes.append(np.unique(h)); splits.append((X,y))
        if a.unit_id:
            ids=df[a.unit_id];
            if ids.isna().any() or (a.scope=='iid' and ids.duplicated().any()): raise ValueError('IID requires unique nonmissing unit IDs within each split')
            units.append(set(ids.astype(str)))
    overlap=[int(np.intersect1d(hashes[i],hashes[j],assume_unique=True).size) for i,j in ((0,1),(0,2),(1,2))]
    if units and any(units[i]&units[j] for i,j in ((0,1),(0,2),(1,2))): raise ValueError('unit ID overlap across splits')
    if any(overlap) and not a.allow_duplicate_rows: raise ValueError(f'exact input/target row hash overlap {overlap}; investigate leakage or explicitly allow naturally duplicated values')
    if a.scope=='iid' and (not a.unit_id or not a.sampling_note or not a.sampling_note.strip()): raise ValueError('IID mode requires --unit-id and --sampling-note; these document but cannot prove independence')
    return splits,features,groups,{'kind':'user supplied','files':[{'path':p,'sha256':h} for p,h in zip(paths,digests)],'overlap_unique_row_hashes':overlap,'duplicate_rows_allowed':a.allow_duplicate_rows,'unit_id':a.unit_id,'sampling_note':a.sampling_note}


def main(argv=None):
    """Parse commands; return explicit nonzero status on expected input errors."""
    p=argparse.ArgumentParser(description=__doc__); s=p.add_subparsers(dest='command',required=True)
    for name in ['benchmark','fit']:
        q=s.add_parser(name); q.add_argument('--out',required=True); q.add_argument('--epsilon',type=float,default=.01); q.add_argument('--alpha',type=float,default=.05); q.add_argument('--seed',type=int,default=7); q.add_argument('--threads',type=int,default=2); q.add_argument('--scope',choices=['finite','iid'],default='finite'); q.add_argument('--method',choices=['exact','bernstein','hoeffding']); q.add_argument('--quick',action='store_true'); q.add_argument('--strong',action='store_true',help='Include XGBoost and LightGBM reference/candidate configurations'); q.add_argument('--costs',help='JSON file mapping feature groups to positive acquisition costs'); q.add_argument('--horizon',type=float,default=1.); q.add_argument('--max-trials',type=int); q.add_argument('--margin-fraction',type=float,default=.5)
        if name=='benchmark':
            q.add_argument('--dataset',choices=['covertype','taxi','diamonds','power','smoke'],required=True); q.add_argument('--cache',default='data_cache'); q.add_argument('--months',type=int,choices=[3,4,5,6],default=3)
        else:
            for key in ['train','validation','test','target','groups']: q.add_argument('--'+key,required=True)
            q.add_argument('--unit-id'); q.add_argument('--sampling-note'); q.add_argument('--allow-duplicate-rows',action='store_true'); q.add_argument('--task',choices=['classification','regression'],default='classification'); q.add_argument('--loss-scale',type=float)
    q=s.add_parser('predict'); q.add_argument('--model',required=True); q.add_argument('--input',required=True); q.add_argument('--out',required=True)
    q=s.add_parser('batch-plan'); q.add_argument('--batch',required=True); q.add_argument('--unit-id',required=True); q.add_argument('--stratum'); q.add_argument('--reference',required=True); q.add_argument('--candidate',required=True); q.add_argument('--out',required=True); q.add_argument('--sample-size',type=int,required=True); q.add_argument('--epsilon',type=float,default=.01); q.add_argument('--alpha',type=float,default=.05); q.add_argument('--seed',type=int)
    q=s.add_parser('batch-audit')
    for key in ['plan','batch','reference','candidate','labels','target','out']: q.add_argument('--'+key,required=True)
    q=s.add_parser('lock',help='freeze predictions before labelling'); q.add_argument('--predictions',required=True); q.add_argument('--unit-id',required=True); q.add_argument('--reference',required=True,help='column with trusted predictions'); q.add_argument('--candidates',nargs='+',required=True,help='columns, safest first'); q.add_argument('--strata'); q.add_argument('--classes',nargs='+',help='true classes no model predicts'); q.add_argument('--epsilon',type=float,default=.01); q.add_argument('--alpha',type=float,default=.05); q.add_argument('--seed',type=int); q.add_argument('--out',required=True)
    q=s.add_parser('certify',help='audit with the labels collected so far'); q.add_argument('--lock',required=True); q.add_argument('--labels'); q.add_argument('--target'); q.add_argument('--request',type=int,default=200); q.add_argument('--out')
    a=p.parse_args(argv)
    try:
        if a.command=='lock':
            workflow.lock(a.predictions,a.unit_id,a.reference,a.candidates,a.out,strata=a.strata,epsilon=a.epsilon,alpha=a.alpha,seed=a.seed,classes=a.classes); print(f'Locked in {a.out}. Now run: certify --lock {a.out}'); return
        if a.command=='certify':
            if a.labels and not a.target: raise ValueError('--target is required with --labels')
            r=workflow.audit(a.lock,a.labels,a.target,request=a.request)
            if a.out: Path(a.out).write_text(json.dumps(r,indent=2))
            print(json.dumps({k:r[k] for k in ('status','certified_candidate','labels_bought','ids_to_label_next')},indent=2)); return
        if a.command=='batch-plan':
            make_plan(a.batch,a.unit_id,a.stratum,a.reference,a.candidate,a.out,a.sample_size,a.epsilon,a.alpha,a.seed); return
        if a.command=='batch-audit':
            print(json.dumps(finish_plan(a.plan,a.batch,a.reference,a.candidate,a.labels,a.target,a.out),indent=2)); return
        if a.command=='predict':
            if Path(a.out).exists(): raise FileExistsError(f'output exists: {a.out}')
            obj=joblib.load(a.model); X=read_table(a.input,obj['features']).loc[:,obj['features']].to_numpy(np.float32)
            if np.isinf(X).any(): raise ValueError('infinite prediction feature values')
            if not len(X): raise ValueError('empty prediction input')
            if not obj['uses_reduced_model']: print('NOTICE: using full reference, not a certified reduced model.',file=sys.stderr)
            elif obj['decision']!='ACCEPT': print('WARNING: experimental candidate; population non-inferiority not established.',file=sys.stderr)
            pred,_=predict(obj['model'],X,list(range(X.shape[1]))); pd.DataFrame({'prediction':pred}).to_csv(a.out,index=False); return
        if Path(a.out).exists(): raise FileExistsError(f'output exists: {a.out}')
        if a.command=='benchmark':
            if a.scope=='iid': raise ValueError('built-in datasets do not establish population independence')
            splits,features,groups,source=benchmark(a.dataset,a.cache,a.months,a.seed); task='classification'; scale=1.
        else:
            task=a.task; scale=a.loss_scale if task=='regression' else 1.
            if scale is None: raise ValueError('regression requires prespecified --loss-scale')
            splits,features,groups,source=user_data(a)
        r=search(splits,features,groups,a.out,epsilon=a.epsilon,alpha=a.alpha,seed=a.seed,threads=a.threads,scope=a.scope,method=a.method or ('exact' if task=='classification' else 'bernstein'),quick=a.quick,source=source,costs=json.loads(Path(a.costs).read_text()) if a.costs else None,horizon=a.horizon,margin_fraction=a.margin_fraction,task=task,loss_scale=scale,max_trials=a.max_trials,strong=a.strong)
        print(json.dumps({k:r[k] for k in ('audit','ratios_reference_over_candidate','ratios_same_configuration_over_candidate')},indent=2))
    except (ValueError, OSError, ImportError, KeyError) as e:
        p.exit(2,f'Error: {e}\n')
