"""Real dataset adapters; provenance and split design travel with each run."""
import hashlib, urllib.request, shutil
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_covtype, load_breast_cancer
from sklearn.model_selection import train_test_split

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()

def download(url,path):
    """HTTPS download with timeout, atomic publication and recorded digest."""
    if not url.startswith('https://'): raise ValueError('HTTPS required')
    path=Path(path); tmp=path.with_suffix('.part')
    try:
        with urllib.request.urlopen(url,timeout=90) as r, tmp.open('wb') as f:
            if not r.geturl().startswith('https://'): raise ValueError('HTTPS redirect required')
            shutil.copyfileobj(r,f,1048576)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)

def taxi(cache,months):
    import pyarrow.parquet as pq
    cache=Path(cache); cache.mkdir(parents=True,exist_ok=True)
    feats=['hour_sin','hour_cos','day_sin','day_cos','pickup_zone']
    groups={'time_of_day':feats[:2],'day_of_week':feats[2:4],'origin':feats[4:]}; sources=[]; parts=[]
    cols=['tpep_pickup_datetime','tpep_dropoff_datetime','PULocationID']
    for m in range(1,months+1):
        name=f'yellow_tripdata_2024-{m:02d}.parquet'; path=cache/name; url='https://d37ci6vzurychx.cloudfront.net/trip-data/'+name
        if not path.exists():
            tmp=path.with_suffix('.part'); download(url, path)
        pf=pq.ParquetFile(path); chunks=[]; labels=[]; lo=pd.Timestamp(2024,m,1); hi=lo+pd.offsets.MonthBegin(1)
        for b in pf.iter_batches(batch_size=131072,columns=cols):
            d=b.to_pandas(); a=pd.to_datetime(d[cols[0]]); e=pd.to_datetime(d[cols[1]]); duration=(e-a).dt.total_seconds()/60
            keep=(a>=lo)&(a<hi)&(e<hi)&duration.between(1,180)&d[cols[2]].between(1,265)
            a=a[keep]; h=2*np.pi*(a.dt.hour+a.dt.minute/60)/24; day=2*np.pi*a.dt.dayofweek/7
            chunks.append(np.column_stack([np.sin(h),np.cos(h),np.sin(day),np.cos(day),d.loc[keep,cols[2]]]).astype(np.float32)); labels.append((duration[keep]>=30).to_numpy(np.int8))
        X=np.concatenate(chunks); y=np.concatenate(labels); parts.append((X,y)); sources.append(dict(url=url,sha256=sha256(path),raw_rows=pf.metadata.num_rows,retained_rows=len(y)))
    train=(np.concatenate([x for x,y in parts[:-2]]),np.concatenate([y for x,y in parts[:-2]])) if months>3 else parts[0]
    return [train,parts[-2],parts[-1]],feats,groups,{'kind':'NYC TLC yellow taxi 2024 chronological monthly split','files':sources,'target':'trip duration >=30 min, restricted to completed 1–180 minute trips; pickup time and origin only; actual destination excluded','zone_encoding':'numeric identifier; not a geographical distance'}



def split_random(X,y,seed):
    """Stratified random split, descriptive unless independence is justified."""
    a,b=train_test_split(np.arange(len(y)),test_size=.4,stratify=y,random_state=seed)
    v,t=train_test_split(b,test_size=.5,stratify=y[b],random_state=seed+1)
    return [(X[i],y[i]) for i in (a,v,t)]

def benchmark(dataset,cache,months,seed):
    """Return arrays, feature groups, and an explicit provenance record."""
    if dataset=='taxi': return taxi(cache,months)
    if dataset=='power': return power(cache)
    if dataset=='diamonds':
        from importlib.resources import files
        path=files('plotnine').joinpath('data/diamonds.csv')
        with path.open('rb') as f: d=pd.read_csv(f)
        for col,order in {'cut':['Fair','Good','Very Good','Premium','Ideal'],'color':list('JIHGFED'),'clarity':['I1','SI2','SI1','VS2','VS1','VVS2','VVS1','IF']}.items():
            d[col]=pd.Categorical(d[col],categories=order,ordered=True).codes
        features=['carat','cut','color','clarity','depth','table','x','y','z']
        groups={'weight':['carat'],'grading':['cut','color','clarity'],'geometry':features[4:]}
        X=d[features].to_numpy(np.float32); y=(d.price>=5000).to_numpy(int)
        source={'kind':'ggplot2 diamonds via plotnine','rows':len(y),'url':'https://ggplot2.tidyverse.org/reference/diamonds.html','target':'price >= USD 5000','sha256_arrays':hashlib.sha256(X.tobytes()+y.tobytes()).hexdigest(),'split':'random stratified; population independence not established'}
        return split_random(X,y,seed),features,groups,source
    data=fetch_covtype(data_home=cache) if dataset=='covertype' else load_breast_cancer()
    X=data.data.astype(np.float32); y=data.target; features=list(map(str,data.feature_names))
    groups={'terrain':features[:10],'wilderness':features[10:14],'soil':features[14:]} if dataset=='covertype' else {'mean':features[:10],'error':features[10:20],'worst':features[20:]}
    return split_random(X,y,seed),features,groups,{'kind':dataset,'rows':len(y),'split':'random stratified; independence not established','sha256_arrays':hashlib.sha256(X.tobytes()+y.tobytes()).hexdigest()}


def power_arrays(d):
    """Construct causal 15-minute high-load prediction from minute records."""
    d=d.copy(); t=pd.to_datetime(d['Date']+' '+d['Time'],format='%d/%m/%Y %H:%M:%S')
    d.index=t; d=d.sort_index();
    if d.index.has_duplicates: raise ValueError('duplicate minute timestamps')
    d=d.asfreq('min'); power=d['Global_active_power'].astype(float)
    hour=2*np.pi*(d.index.hour+d.index.minute/60)/24
    frame=pd.DataFrame({'hour_sin':np.sin(hour),'hour_cos':np.cos(hour),'weekend':(d.index.dayofweek>=5).astype(int),'power_now':power,'power_lag15':power.shift(15),'power_lag60':power.shift(60),'voltage':d['Voltage'],'reactive':d['Global_reactive_power'],'sub1':d['Sub_metering_1'],'sub2':d['Sub_metering_2'],'sub3':d['Sub_metering_3']},index=d.index)
    future=power.shift(-15); features=list(frame.columns); groups={'calendar':features[:3],'power_history':features[3:6],'electrical':features[6:8],'submeters':features[8:]}
    # Each split's current and target timestamp stay inside its own time block.
    boundaries=[0,int(.6*len(d)),int(.8*len(d)),len(d)]; splits=[]
    for a,b in zip(boundaries,boundaries[1:]):
        f=frame.iloc[a+60:b-15]; target=future.iloc[a+60:b-15]; keep=target.notna() & f.power_now.notna(); splits.append((f.loc[keep].to_numpy(np.float32),(target[keep]>=2.).to_numpy(int)))
    return splits,features,groups


def power(cache):
    """Download the UCI metering data and retain chronological provenance."""
    import zipfile
    cache=Path(cache); cache.mkdir(parents=True,exist_ok=True); path=cache/'household_power.zip'
    url='https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip'
    if not path.exists(): download(url,path)
    with zipfile.ZipFile(path) as z:
        files=[n for n in z.namelist() if n.endswith('household_power_consumption.txt')]
        if len(files)!=1: raise ValueError('unexpected UCI archive contents')
        with z.open(files[0]) as f: d=pd.read_csv(f,sep=';',na_values=['?'],low_memory=False)
    splits,features,groups=power_arrays(d)
    return splits,features,groups,{'kind':'UCI household electricity','url':url,'sha256':sha256(path),'raw_rows':len(d),'retained_rows':[len(y) for X,y in splits],'target':'Global_active_power >=2 kW, 15 minutes ahead','split':'chronological 60/20/20 with 60-minute leading and 15-minute trailing purge per block','scope':'one household, not a representative power grid'}
