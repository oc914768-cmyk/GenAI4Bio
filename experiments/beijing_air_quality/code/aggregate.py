from pathlib import Path
import pandas as pd, numpy as np, os, json, hashlib
root=Path(__file__).resolve().parent/os.environ.get('MODE','sampled')
cfg=json.loads((root/'config.json').read_text())
def read(key,n):
    t=pd.read_csv(root/(key+'.csv'))
    assert len(t)==n, (key,len(t))
    return t
n=len(cfg["experiment_B_seeds"])
g=read('gates',10*(n+3))
assert not g.duplicated(['task','model','run','fold']).any()
assert set(g.num_noise_samples)=={cfg['draws']}
for task,s in read('samples',cfg['max_spots']*2).groupby('task'):
    assert s['index'].nunique()==cfg['max_spots']
read('features',26)
read('seeds',10*n)
p=read('paired',370)
keys=['task','model','case','alpha']
assert not p.duplicated(keys+['fold']).any()
assert set(p[p.task=='ConditionLabel']['case'])==set('ABCDEF')
assert set(p[p.task=='ConditionLabel'].alpha)=={0,.25,.5,.75,1,1.25}
cols=['MMD2_base','MMD2_cal','G_dyn_per_gene','MSE_base','MSE_cal','d_MSE']
assert np.isfinite(p[cols]).all().all()
np.testing.assert_allclose(p.MSE_cal-p.MSE_base,p.d_MSE,atol=1e-10)
np.testing.assert_allclose(p.loc[p.alpha==0,['G_dyn_per_gene','d_MSE']],0,atol=1e-8)
group=p.groupby(keys)
assert len(group)==74 and (group.size()==5).all()
t=group[cols].mean()
t['passed_folds']=group.passed.sum()
t['mse_change_pct']=100*t.d_MSE/t.MSE_base
t['improved_folds']=group.d_MSE.apply(lambda x: int((x < -1e-10).sum()))
t['nonzero_folds']=group.delta.apply(lambda x: int((x.abs()>1e-10).sum()))
t.to_csv(root/'five_fold.csv')
print('five_fold',len(t),hashlib.sha256((root/'five_fold.csv').read_bytes()).hexdigest())
print(t.reset_index().query('alpha == 1').to_string(index=False))
