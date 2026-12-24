import json
import numpy as np
import pandas as pd
import pytest
import joblib
from constraintml_frontier.engine import search
from constraintml_frontier.cli import main


def data(seed=7):
    rng=np.random.default_rng(seed); splits=[]
    for n in (2400,1200,1800):
        X=rng.normal(size=(n,3)).astype(np.float32); y=(X[:,0]>0).astype(int); X[::101,2]=np.nan; splits.append((X,y))
    return splits


def test_engine(tmp_path):
    args=(data(),[np.str_('signal'),'n1','n2'],{'all':['signal'],'other':['n1','n2']})
    a=search(*args,tmp_path/'a',quick=True,epsilon=.05,scope='iid'); b=search(*args,tmp_path/'b',quick=True,epsilon=.05,scope='iid')
    assert a['candidate']['features']==b['candidate']['features']
    assert a['candidate']['kind']==b['candidate']['kind']
    assert a['candidate']['n_train']==b['candidate']['n_train']
    assert a['reduced_configuration_found']
    assert a['audit']['decision']=='ACCEPT'
    assert joblib.load(tmp_path/'a/recommended.joblib')['uses_reduced_model']
    assert all(isinstance(json.loads(x),list) for x in pd.read_csv(tmp_path/'a/frontier.csv').features)
    assert a['candidate']['copy_seconds']>=0
    assert a['same_configuration_full_reference']['kind']==a['candidate']['kind']
    with pytest.raises(FileExistsError): search(*args,tmp_path/'a',quick=True)


def test_early_class(tmp_path):
    s=data(); s[2]=(s[2][0],np.full(len(s[2][1]),3))
    with pytest.raises(ValueError): search(s,['a','b','c'],{'all':['a','b','c']},tmp_path/'bad',quick=True)
    assert not (tmp_path/'bad').exists()


def test_cli(tmp_path):
    files=[]
    for i,(X,y) in enumerate(data()):
        df=pd.DataFrame(X,columns=['a','b','c']); df['label']=np.where(y,'yes','no'); df['id']=[f'{i}-{j}' for j in range(len(y))]; f=tmp_path/f'{i}.csv'; df.to_csv(f,index=False); files.append(f)
    groups=tmp_path/'groups.json'; groups.write_text('{"all":["a"],"noise":["b","c"]}')
    args=['fit','--train',str(files[0]),'--validation',str(files[1]),'--test',str(files[2]),'--groups',str(groups),'--target','label','--out',str(tmp_path/'run'),'--quick','--epsilon','.05']
    main(args)
    main(['predict','--model',str(tmp_path/'run/recommended.joblib'),'--input',str(files[2]),'--out',str(tmp_path/'pred.csv')]); assert len(pd.read_csv(tmp_path/'pred.csv'))==1800
    with pytest.raises(SystemExit): main(args)
    bad=tmp_path/'bad.csv'; pd.DataFrame({'a':[1]}).to_csv(bad,index=False)
    with pytest.raises(SystemExit): main(['predict','--model',str(tmp_path/'run/reference.joblib'),'--input',str(bad),'--out',str(tmp_path/'badpred.csv')])
    df=pd.read_csv(files[0]); df.iloc[:100].to_csv(files[2],index=False)
    args[args.index('--out')+1]=str(tmp_path/'overlap')
    with pytest.raises(SystemExit): main(args)
    assert not (tmp_path/'overlap').exists()


def test_regression_engine(tmp_path):
    rng=np.random.default_rng(11); splits=[]
    for n in (1500,500,500):
        X=rng.normal(size=(n,2)).astype(np.float32); y=2*X[:,0]+.1*rng.normal(size=n); splits.append((X,y))
    r=search(splits,['a','b'],{'signal':['a'],'other':['b']},tmp_path/'reg',quick=True,task='regression',method='bernstein',loss_scale=5,epsilon=.05)
    assert r['task']=='regression' and len(r['audit']['groups'])==1
    assert r['audit']['decision'] in ('ABSTAIN','USE_BASELINE')
