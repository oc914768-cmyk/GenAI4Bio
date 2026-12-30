from pathlib import Path
import pandas as pd, numpy as np, json, hashlib, os, sys
base=Path(__file__).resolve().parent/os.environ.get("MODE","sampled")
read=lambda p:json.loads(p.read_text())
cfg=read(base/'config.json')
def collect():
    gates=[]; measurements=[]; paths=[]; sample=[]; features=[]
    for task in ['ExperimentB','ConditionLabel']:
        ix0=None
        for model in ['source_flow','stdiff']:
            r=base/task/model
            ids=['source']+[f'target{seed}' for seed in (cfg['experiment_B_seeds'] if task=='ExperimentB' else [1212])]
            for name in ids:
                d=r/name
                per=read(d/(('target_validation_performance' if name!='source' else 'stdiff_performance' if model=='stdiff' else 'source_flow_performance')+'.json'))
                assert len(per)==5
                for f,g in per.items():
                    gates.append(dict(task=task,model=model,run=name,fold=int(f[-2:]),**{k:g.get(k) for k in ['passed','relative_mse','median_SPCC','num_noise_samples','num_validation_spots']}))
            for f in range(1,6):
                if task=='ExperimentB':
                    folds=[('real',1.,r/'eval'/str(f))]
                else:
                    folds=[(case,a,r/'sweep'/case/f'alpha{a}'/f'fold{f}') for case in 'ABCDEF' for a in (0.,.25,.5,.75,1.,1.25)]
                for case,a,folder in folds:
                    sm=read(folder/'summary.json');dg=read(folder/'translation_diagnostics.json')
                    assert sm['missing_genes']==cfg['folds'][str(f)]
                    for k,h in sm['report_hashes'].items():
                        assert hashlib.sha256((folder/k).read_bytes()).hexdigest()==h
                    ix=sm['evaluated_spot_indices']
                    if ix0 is None:ix0=ix
                    assert ix0==ix and len(ix)==cfg['max_spots'] and set(ix)<=set(sm['target_split']['test'])
                    assert len(set(sum(sm['target_split'].values(),[])))==sum(map(len,sm['target_split'].values()))
                    g=sm['paired_completion']
                    m=dg['observed_test_mmd_squared']
                    info=dict(task=task,model=model,fold=f,case=case,alpha=a,passed=all(v['passed'] for v in gates if v['task']==task and v['model']==model and v['fold']==f))
                    u=dict(**info,delta=sm['calibration']['selected_delta'],MMD2_base=m['base'],MMD2_cal=m['calibrated'])
                    u.update({k:v['mean'] for k,v in sm['path_across_target_seeds'].items()})
                    for k,v in g.items():
                        u[k+'_base']=v['base_mean'];u[k+'_cal']=v['calibrated_mean'];u['d_'+k]=v['delta']
                    for k,v in dg['by_k'][-1]['arms'].items():u['mse_'+k]=v['paired_completion']['MSE']['calibrated_mean']
                    for k,v in dg.get('preclip_model_mse',{}).items():u['raw_'+k]=v
                    measurements.append(u)
                    if task=='ExperimentB':
                        for file,ls in [('path_by_seed',paths),('gene_metrics',features)]:
                            for item in pd.read_csv(folder/(file+'.csv')).to_dict('records'):ls.append({**info,**item})
        sample.extend(dict(task=task,index=i) for i in ix0)
    for key,rows in [('paired',measurements),('gates',gates),('seeds',paths),('features',features),('samples',sample)]:
        file=base/(key+'.csv')
        pd.DataFrame(rows).to_csv(file,index=False)
        print(key,len(rows),hashlib.sha256(file.read_bytes()).hexdigest())
if __name__=='__main__':collect()
