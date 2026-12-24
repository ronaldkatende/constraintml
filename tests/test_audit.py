import numpy as np
import pytest
from scipy.stats import binom
from constraintml_frontier.audit import paired_upper, audit_differences, paired_audit

@pytest.mark.parametrize('n',[20,100,550,1000])
def test_zero_discordance(n):
    assert paired_upper(0,0,n,.05)==pytest.approx(1-(.05/3)**(1/n))

def test_accept_small_rare_class():
    y=np.repeat([0,1],550); p=y.copy()
    assert paired_audit(y,p,p,[0,1],scope='iid')['decision']=='ACCEPT'
    assert paired_audit(y,p,p,[0,1],scope='iid',method='hoeffding')['decision']=='ABSTAIN'
    assert paired_audit(y,p,p,[0,1],scope='finite')['decision']=='ABSTAIN'

def test_harm_and_missing():
    y=np.repeat([0,1],1000); p=y.copy(); p[y==1]=0
    assert paired_audit(y,p,y,[0,1],scope='iid')['decision']=='USE_BASELINE'
    assert paired_audit(y,y,y,[0,1,2],scope='iid')['decision']=='ABSTAIN'

def test_coverage_exact_enumeration():
    # Enumerate multinomial probabilities via K then H|K. Numerical check,
    # not the proof. Include null, harmful, beneficial and low-discordance cases.
    for n in (10,30,60):
        grid=[(h,k-h,paired_upper(h,k-h,n,.05)) for k in range(n+1) for h in range(k+1)]
        for q in (0,.01,.05,.2,.5,1):
            for theta in (0,.1,.5,.7,.9,1):
                delta=q*(2*theta-1)
                miss=sum(binom.pmf(h+b,n,q)*binom.pmf(h,h+b,theta) for h,b,u in grid if u+1e-14<delta)
                assert miss<=.05+1e-12

def test_regression_bound():
    assert audit_differences(np.zeros(5000),{},.01,.05,'iid','bernstein')['decision']=='ACCEPT'
    with pytest.raises(ValueError): audit_differences([.1],{},.01,.05,'iid','exact')
