"""Deterministic validation search, measured costs, and locked final audit."""
import json, math, platform, tempfile, time, threading, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn, joblib, psutil
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier, SGDRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from threadpoolctl import threadpool_limits
from .audit import paired_audit, audit_differences


def save_json(path, obj):
    """Strict JSON, rejecting accidental nonfinite or NumPy-only values."""
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')


class EncodedClassifier:
    """Encode arbitrary class labels for libraries requiring contiguous indices."""
    def __init__(self, estimator):
        self.estimator=estimator
    def fit(self, X, y):
        self.encoder=LabelEncoder().fit(y)
        self.estimator.fit(X,self.encoder.transform(y))
        return self
    def predict(self, X):
        return self.encoder.inverse_transform(self.estimator.predict(X).astype(int))


def estimator(kind, seed, task, threads=2):
    """Comparable model configurations; hyperparameters selected on validation."""
    family, param=kind.split(':')
    if family=='xgb':
        from xgboost import XGBClassifier, XGBRegressor
        cls=XGBClassifier if task=='classification' else XGBRegressor
        est=cls(n_estimators=int(param),max_depth=6,learning_rate=.1,tree_method='hist',random_state=seed,n_jobs=threads)
        return EncodedClassifier(est) if task=='classification' else est
    if family=='lgb':
        from lightgbm import LGBMClassifier, LGBMRegressor
        cls=LGBMClassifier if task=='classification' else LGBMRegressor
        return cls(n_estimators=int(param),num_leaves=31,learning_rate=.1,random_state=seed,n_jobs=threads,verbosity=-1)
    if family=='hist':
        cls=HistGradientBoostingClassifier if task=='classification' else HistGradientBoostingRegressor
        return cls(max_iter=int(param),max_leaf_nodes=31 if param=='64' else 63,early_stopping=True,random_state=seed)
    cls=SGDClassifier if task=='classification' else SGDRegressor
    kw={'loss':'log_loss'} if task=='classification' else {'loss':'huber'}
    return make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),cls(alpha=float(param),max_iter=1000,tol=1e-4,random_state=seed,**kw))


def fit_measured(est,X,y,idx,cols):
    """Separate materialisation from fitting and sample process RSS."""
    proc=psutil.Process(); rss0=proc.memory_info().rss; peak=[rss0]; stop=threading.Event()
    def sample():
        while not stop.wait(.01): peak[0]=max(peak[0],proc.memory_info().rss)
    th=threading.Thread(target=sample,daemon=True); th.start()
    try:
        start=time.perf_counter(); xx=X[np.ix_(idx,cols)]; yy=y[idx]; copy=time.perf_counter()-start
        start=time.perf_counter(); est.fit(xx,yy); fit=time.perf_counter()-start
    finally:
        peak[0]=max(peak[0],proc.memory_info().rss); stop.set(); th.join()
    return dict(copy_seconds=copy,fit_seconds=fit,fit_start_rss_bytes=rss0,fit_sampled_peak_rss_bytes=peak[0])


def predict(est,X,cols):
    """Batch prediction including feature extraction time."""
    start=time.perf_counter(); p=np.concatenate([est.predict(X[i:i+65536,cols]) for i in range(0,len(X),65536)])
    return p,time.perf_counter()-start


def loss(y,p,task,scale):
    """Classification error or prespecified clipped absolute error in [0,1]."""
    return (p!=y).astype(float) if task=='classification' else np.minimum(np.abs(p-y)/scale,1.)


def masks_for(y,classes):
    """Class-conditional audits; regression currently overall only."""
    return {f'class:{c}':y==c for c in classes}


def risk(y,p,classes,task,scale):
    """Balanced classification risk or mean clipped absolute regression risk."""
    d=loss(y,p,task,scale)
    return float(np.mean([d[y==c].mean() for c in classes])) if len(classes) else float(d.mean())


def validate(splits,features,groups,task):
    """Validate schema and class support before expensive model fitting."""
    if not features or len(set(features))!=len(features) or not groups or any(not v for v in groups.values()): raise ValueError('unique features and nonempty groups required')
    if sorted(f for v in groups.values() for f in v)!=sorted(features): raise ValueError('groups must partition features')
    for X,y in splits:
        if X.ndim!=2 or y.ndim!=1 or X.shape!=(len(y),len(features)) or not len(y) or np.isinf(X).any() or pd.isna(y).any(): raise ValueError('invalid data')
        if task=='regression' and not np.isfinite(y.astype(float)).all(): raise ValueError('finite numeric regression targets required')
    classes=np.unique(splits[0][1]) if task=='classification' else []
    if task=='classification' and (len(classes)<2 or any(not np.array_equal(np.unique(y),classes) for X,y in splits[1:])): raise ValueError('all splits must contain the same >=2 classes')
    return classes


def search(splits,features,groups,out,*,epsilon=.01,alpha=.05,seed=7,threads=2,scope='finite',method='exact',quick=False,source=None,costs=None,horizon=1.,margin_fraction=.5,task='classification',loss_scale=1.,max_trials=None,strong=False):
    """Search a finite candidate grid; publish output atomically after audit.

    The objective is prospective feature acquisition cost over training plus
    horizon inference records. Measured CPU/memory are reported, not conflated.
    """
    if not 0<epsilon<=1 or not 0<alpha<1 or threads<1 or not 0<=margin_fraction<=1 or not math.isfinite(horizon) or horizon<0 or not math.isfinite(loss_scale) or loss_scale<=0: raise ValueError('invalid search options')
    if task not in ('classification','regression') or scope not in ('iid','finite') or method not in ('exact','bernstein','hoeffding') or (task=='regression' and method=='exact'): raise ValueError('invalid task/audit method')
    features=list(map(str,features)); classes=validate(splits,features,groups,task)
    costs={g:1. for g in groups} if costs is None else costs
    if set(costs)!=set(groups) or any(not math.isfinite(float(v)) or float(v)<=0 for v in costs.values()): raise ValueError('positive finite cost for every group required')
    costs={g:float(v) for g,v in costs.items()}; out=Path(out).resolve()
    if out.exists(): raise FileExistsError(f'Output exists: {out}; choose a new directory')
    out.parent.mkdir(parents=True,exist_ok=True)
    (X,y),(V,z),(T,w)=splits; full=tuple(range(len(features))); rng=np.random.default_rng(seed); order=rng.permutation(len(y))
    masks={'full':full}
    for g,fs in groups.items():
        masks[f'only:{g}']=tuple(j for j,f in enumerate(features) if f in fs)
        masks[f'without:{g}']=tuple(j for j,f in enumerate(features) if f not in fs)
    unique={};
    for name,cols in masks.items():
        if cols and cols not in unique: unique[cols]=name
    kinds=['linear:0.0001','hist:64'] if quick else ['linear:0.0001','linear:0.001','hist:64','hist:160']
    if strong: kinds += ['xgb:100','lgb:100'] if quick else ['xgb:100','xgb:300','lgb:100','lgb:300']
    fractions=[.1,.5,1.] if quick else [.01,.05,.2,.5,1.]
    def cost(cols,n):
        names={features[j] for j in cols}; per=sum(costs[g] for g,fs in groups.items() if names.intersection(fs)); return per,(n+horizon)*per
    trials=[]; refs={}; candidate=None; candidate_model=None; start=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='.frontier-',dir=out.parent) as temp, threadpool_limits(limits=threads):
        tmp=Path(temp); work=tmp/'result'; work.mkdir()
        def trial(cols,n,kind):
            idx=order[:n]
            if task=='classification' and len(np.unique(y[idx]))!=len(classes): return None
            est=estimator(kind,seed,task,threads); measures=fit_measured(est,X,y,idx,list(cols)); p,lat=predict(est,V,list(cols)); per,total=cost(cols,n)
            file=tmp/'size.joblib'; joblib.dump(est,file); size=file.stat().st_size
            row=dict(id=len(trials),mask=unique[cols],features=[features[j] for j in cols],n_train=n,cells=n*len(cols),kind=kind,family=kind.split(':')[0],feature_cost_per_row=per,prospective_cost=total,validation_risk=risk(z,p,classes,task,loss_scale),validation_predict_seconds=lat,model_bytes=size,**measures)
            trials.append(row); return row,est,p
        for kind in kinds:
            row,est,p=trial(full,len(y),kind); refs[kind]=(row,est,p)
        base,bmodel,bp=min(refs.values(),key=lambda x:(x[0]['validation_risk'],x[0]['kind']))
        plans=[(cols,math.ceil(frac*len(y)),kind) for cols in unique for frac in fractions for kind in kinds if not (cols==full and frac==1.)]
        plans=sorted(set(plans),key=lambda x:(cost(x[0],x[1])[1],x[1]*len(x[0]),x[2],x[0]))
        if max_trials is not None:
            if max_trials<1: raise ValueError('max_trials must be positive')
            plans=plans[:max_trials]
        # Evaluate cost-sorted candidates. Once a feasible cost level is complete,
        # no untested higher-cost candidate can improve the declared objective.
        for cols,n,kind in plans:
            if cost(cols,n)[1]>=base['prospective_cost']: continue
            if candidate is not None and cost(cols,n)[1]>candidate['prospective_cost']: break
            result=trial(cols,n,kind)
            if result is None: continue
            row,est,p=result; d=loss(z,p,task,loss_scale)-loss(z,bp,task,loss_scale)
            aa=audit_differences(d,masks_for(z,classes),epsilon*margin_fraction,alpha,'finite',method)
            row['validation_no_harm']=aa['observed_pass']; row['validation_worst_delta']=max(r['delta'] for r in aa['groups'])
            if aa['observed_pass'] and (candidate is None or (row['prospective_cost'],row['cells'],row['validation_risk'],row['kind'],row['id'])<(candidate['prospective_cost'],candidate['cells'],candidate['validation_risk'],candidate['kind'],candidate['id'])):
                candidate,candidate_model=row,est
        found=candidate is not None
        if not found: candidate,candidate_model=base,bmodel
        cols=[features.index(f) for f in candidate['features']]; same=refs[candidate['kind']][0]
        lock=dict(reference=base,candidate=candidate,same_configuration_full_reference=same,source=source,epsilon=epsilon,alpha=alpha,scope=scope,method=method,seed=seed,task=task,loss_scale=loss_scale,costs=costs,horizon=horizon,margin_fraction=margin_fraction,discovery_seconds=time.perf_counter()-start,planned_candidate_trials=len(plans),completed_trials=len(trials),strong=strong,selection='cost-ordered finite grid; stop above first validation-feasible cost level; deterministic tie-breaks')
        save_json(work/'selection_lock.json',lock)
        btest,bt=predict(bmodel,T,list(full)); ctest,ct=predict(candidate_model,T,cols)
        d=loss(w,ctest,task,loss_scale)-loss(w,btest,task,loss_scale)
        audit=audit_differences(d,masks_for(w,classes),epsilon,alpha,scope,method)
        if not found: audit.update(decision='USE_BASELINE',reason='No lower-cost validation-feasible candidate found.')
        def ratios(r): return {k:r[k]/max(candidate[k],1e-12) for k in ('n_train','cells','prospective_cost','fit_seconds','model_bytes')}
        report={**lock,'audit':audit,'reduced_configuration_found':found,'test_rows':len(w),'reference_test_risk':risk(w,btest,classes,task,loss_scale),'candidate_test_risk':risk(w,ctest,classes,task,loss_scale),'test_predict_seconds':{'reference':bt,'candidate':ct},'ratios_reference_over_candidate':ratios(base),'ratios_same_configuration_over_candidate':ratios(same),'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'platform':platform.platform(),'threads':threads},'trials':trials}
        audit['fixed_holdout_status']='PASS' if audit['observed_pass'] else 'FAIL'
        use=audit['decision']=='ACCEPT';
        for row,est,name in [(base,bmodel,'reference'),(candidate,candidate_model,'candidate'),(candidate if use else base,candidate_model if use else bmodel,'recommended')]:
            joblib.dump({'model':est,'features':row['features'],'decision':audit['decision'],'role':name,'uses_reduced_model':bool(found and row is candidate),'task':task},work/f'{name}.joblib')
        save_json(work/'report.json',report); frame=pd.DataFrame(trials); frame['features']=frame['features'].map(json.dumps); frame.to_csv(work/'frontier.csv',index=False)
        pd.DataFrame({'truth':w,'reference':btest,'candidate':ctest,'loss_difference':d}).to_csv(work/'paired_predictions.csv.gz',index=False,compression='gzip')
        if out.exists(): raise FileExistsError(f'Output exists: {out}')
        work.rename(out)
    return report
