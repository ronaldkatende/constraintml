"""Actual reference acquisition counts from replay of real data and measured flight CPU time."""
from run_v1 import *
from constraintml_frontier.lazy import audit_lazy_ladder
from field_study import timed
from threadpoolctl import threadpool_limits


def main():
    rows=[]
    with threadpool_limits(limits=1):
        for name in ('adult','diamonds','flights'):
            for seed in range(1,6):
                d=prepare(name,seed); y=d['y']; ref=d['ref_test']
                meta=d['meta']; c0,c1=meta['cheap_cost'],meta['extra_cost']
                plan=plan_ladder(d['y_val'],d['cheap_val'],d['conf_val'],d['ref_val'],epsilon=EPS)
                tau=[r['tau'] for r in plan]
                pred,conf=d['cheap_test'],d['conf_test']
                order=priority_order(len(y),1000+seed)
                def run(read):
                    return audit_lazy_ladder(pred,conf,tau,read,LabelStore(lambda i:y[i]),order)
                res=run(lambda x:ref[x])
                p=res['predictions']; n=len(y)
                row=dict(dataset=name,seed=seed,batch=n,rung=res['certified_rung'],
                         delta=np.mean(p!=y)-np.mean(ref!=y),labels=res['labels_bought'],
                         audit_references=res['audit_reference_count'],total_references=res['total_reference_count'],
                         deferrals=res['deferrals'],saved_feature_units=c1/(c0+c1)*(1-res['total_reference_count']/n))
                if name=='flights':
                    # Refit same models and measure actual expensive model evaluations on demand.
                    X,yy,(tr,va,te),cheap,extra,_=DATASETS[name](seed)
                    cm=fit(X.iloc[tr],yy[tr],cheap,seed)
                    rm=fit(X.iloc[tr],yy[tr],cheap+extra,seed)
                    def read(idx):return rm.predict(X.iloc[te[idx]][cheap+extra].to_numpy())
                    def lazy():
                        pr=cm.predict_proba(X.iloc[te][cheap].to_numpy())
                        return audit_lazy_ladder(cm.classes_[pr.argmax(1)],pr.max(1),tau,read,
                                                LabelStore(lambda i:yy[te[i]]),order)
                    live=lazy()
                    assert np.array_equal(p,live['predictions'])
                    row['full_cpu_s']=timed(lambda:read(np.arange(n)),3)
                    row['lazy_cpu_s']=timed(lazy,3)
                rows.append(row);print(row,flush=True)
    pd.DataFrame(rows).to_csv(Path(__file__).resolve().parents[1]/'results/lazy_study.csv',index=False)


if __name__=='__main__':main()
