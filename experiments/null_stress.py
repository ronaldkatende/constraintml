"""Independent calculation of exact false-rejection probabilities on small finite pools.

Every ternary population of size eight, with every ordering weighted by its true
probability, at the sharp null and a stricter alternative null threshold.
"""
from itertools import product
from pathlib import Path
import math
import numpy as np
import pandas as pd
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from constraintml_frontier.certify import FinitePoolBet


def main():
    n=8
    paths=np.array(list(product((-1,0,1),repeat=n)),float)
    f=np.array([.01,.02,.05,.1,.2,.3,.45,.6,.75,.9])
    rows=[]
    for neg in range(n+1):
        for zero in range(n-neg+1):
            pos=n-neg-zero
            P=paths[((paths==-1).sum(1)==neg)&((paths==0).sum(1)==zero)]
            for offset in (0.,.5,1.):
                threshold=pos-neg-offset
                S=np.column_stack([np.zeros(len(P)),P.cumsum(1)])
                m=(threshold-S[:,:-1])/(n-np.arange(n))
                valid=(m>-1)&(m<1)
                den=np.where(valid,1-m,1)
                factors=1+f*np.where(valid,(m-P)/den,0)[:,:,None]
                wealth=np.cumprod(factors,axis=1).mean(2)
                impossible=(S[:,1:]+n-np.arange(1,n+1)<threshold-1e-9)
                for alpha in (.05,.1,.2):
                    reject=(wealth>=1/alpha).any(1)|impossible.any(1)
                    rate=reject.mean()
                    assert rate<=alpha+1e-12
                    # Spot-check a production calculation on a complete trajectory.
                    b=FinitePoolBet(n,threshold)
                    for d in P[0]:b.update(d)
                    assert (b.p_value<=alpha)==bool(reject[0])
                    rows.append(dict(negative=neg,zero=zero,positive=pos,threshold=threshold,alpha=alpha,
                                     paths=len(P),false_rejection_rate=rate))
    d=pd.DataFrame(rows)
    d.to_csv(ROOT/'results/null_stress.csv',index=False)
    print(d.groupby('alpha').false_rejection_rate.max())


if __name__=='__main__':main()
