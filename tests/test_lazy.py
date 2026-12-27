import numpy as np
from constraintml_frontier.lazy import audit_lazy_ladder
from constraintml_frontier.disagreement import LabelStore, priority_order


def test_lazy_saves_and_uses_labels_only_on_disagreement():
    N=2000
    y=np.arange(N)%2
    cheap=y.copy(); ref=y.copy()
    queried=[]
    def get(ids):
        queried.extend(ids)
        return ref[ids]
    result=audit_lazy_ladder(cheap,np.ones(N),[.9],get,LabelStore(lambda i:y[i]),priority_order(N,2),chunk=32)
    assert result['certified_rung']==0
    assert 0 < result['total_reference_count'] < N
    assert result['labels_bought']==0
    assert len(set(queried))==len(queried)==result['total_reference_count']
    assert np.array_equal(result['predictions'],y)


def test_lazy_falls_back_and_never_uses_unacquired_reference():
    y=np.arange(2000)%2
    res=audit_lazy_ladder(1-y,np.ones(len(y)),[.5],lambda ids:y[ids],
                          LabelStore(lambda i:y[i]),priority_order(len(y),1))
    assert res['certified_rung']==-1
    assert res['total_reference_count']==len(y)
    assert np.array_equal(res['predictions'],y)


def test_reference_strings_are_not_truncated():
    y=np.array(["yes"]*100)
    r=audit_lazy_ladder(np.array(["n"]*100),np.zeros(100),[.5],lambda ids:y[ids],
                         LabelStore(lambda i:y[i]),priority_order(100,1))
    assert np.array_equal(r['predictions'],y)
