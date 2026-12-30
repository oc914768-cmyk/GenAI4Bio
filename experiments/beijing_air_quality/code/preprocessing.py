"""Run with the unmodified GenAI4Bio root on PYTHONPATH."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import hashlib,json
import pandas as pd, numpy as np
from anndata import AnnData
from Dataloader import load_paired_h5ad,preprocess_pair,build_gene_folds,build_fold_data
base=Path(__file__).resolve().parent
raw=base/'raw/uci501.zip'
assert hashlib.sha256(raw.read_bytes()).hexdigest()=='b04da438b2f331ac0ffd45aebdfec0d20d2367feb5f6948c4b1f7ce1191e33c4'
with ZipFile(raw) as z:
    with ZipFile(BytesIO(z.read('PRSA2017_Data_20130301-20170228.zip'))) as inner:
        frames=[pd.read_csv(inner.open(n)) for n in sorted(inner.namelist()) if n.endswith('.csv') and not n.startswith('__')]
d=pd.concat(frames,ignore_index=True)
d['time']=pd.to_datetime(d[['year','month','day','hour']])
assert len(frames)==12 and len(d)==420768 and not d.duplicated(['station','time']).any()
sites=sorted(d.station.unique())
domains={'source':sites[:8],'target':sites[8:]}
out=base/'data'
out.mkdir(exist_ok=True)
d['domain']=np.where(d.station.isin(domains['source']),'source','target')
d['kept']=d.notna().all(axis=1)
audit=d.groupby(['domain','station']).agg(raw=('station','size'),complete=('kept','sum'))
audit['excluded']=audit.raw-audit.complete
audit.to_csv(out/'site_counts.csv')
d.isna().sum().rename('missing').to_csv(out/'missing.csv')
print(audit)
d=d[d.kept].copy()
directions='N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW'.split()
angle=d.wd.map(dict(zip(directions,np.arange(16))))*np.pi/8
d['wd_sin']=np.sin(angle)
d['wd_cos']=np.cos(angle)
# Constants fixed before training; no target-dependent scaling.
offset={'TEMP':50,'PRES':-900,'DEWP':60,'wd_sin':1,'wd_cos':1}
scale={'PM2.5':50,'PM10':80,'CO':1000,'TEMP':60,'NO2':50,'PRES':100,'SO2':15,'DEWP':60,'RAIN':1,'wd_sin':1,'wd_cos':1,'O3':50,'WSPM':2}
order=list(scale)
missing=['NO2','SO2','O3']
info={'domains':domains,'order':order,'add':offset,'divide':scale,'hidden':missing,'direction_order':directions,'seed':0,'n_splits':5,'fold':1}
(out/'preprocessing.json').write_text(json.dumps(info,indent=2))
for domain in domains:
    q=d[d.domain==domain].sort_values(['station','time'])
    ident=q.station+'_'+q.time.dt.strftime('%Y%m%d%H')
    obs=pd.DataFrame({'station':q.station.values,'time':q.time.dt.strftime('%Y-%m-%d %H:%M').values},index=ident.to_numpy())
    X=np.stack([(q[k].values+offset.get(k,0))/scale[k] for k in order],axis=1).astype('float32')
    assert np.isfinite(X).all() and X.min()>=0 and obs.index.is_unique
    a=AnnData(X,obs=obs,var=pd.DataFrame(index=order))
    a.write_h5ad(out/(domain+'.h5ad'),compression='gzip')
    if domain=='target':
        q[missing].set_axis(obs.index).to_csv(out/'target_truth.csv.gz',index_label='id')
s,t=load_paired_h5ad(out/'source.h5ad',out/'target.h5ad')
f=build_gene_folds(s.var_names,n_splits=5,random_state=0)[0]
assert list(f.test_genes)==missing
p=preprocess_pair(s,t,method='stdiff')
fold=build_fold_data(p,f,method='stdiff')
assert (fold.spatial_condition[:,f.test_indices]==-1).all()
t.X[:,f.test_indices]=0
f2=build_fold_data(preprocess_pair(s,t,method='stdiff'),f,method='stdiff')
assert np.array_equal(fold.spatial_condition,f2.spatial_condition)
print(s.shape,t.shape,f,'Target blanking test passed')
