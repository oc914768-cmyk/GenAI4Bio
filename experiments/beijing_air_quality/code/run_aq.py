"""Run from the same folder as upstream/ and aq/ (containing the original AQ H5ADs and flow_protocol.json)."""
from pathlib import Path
import sys, os, hashlib, time, importlib, json, contextlib, traceback, csv
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/'upstream'))
import torch, numpy as np, pandas as pd
import Dataloader as D
data=here/'aq'
p=json.loads((data/'flow_protocol.json').read_text())
sha=lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(data/'source.h5ad')==p['source'] and sha(data/'target.h5ad')==json.loads((data/'flow_evaluation.json').read_text())['target']
D.DATASET_FILES['dataset_aq']=(Path('source.h5ad'),Path('target.h5ad'))
def semantic(genes,*,n_splits=5,random_state=0):
    assert n_splits==5 and list(genes)==p['features']
    out=[]
    for f,g in p['folds'].items():
        te=np.array([list(genes).index(x) for x in g],dtype=np.int64)
        tr=np.setdiff1d(np.arange(len(genes)),te)
        out.append(D.GeneFold(int(f),tr,te,tuple(np.asarray(genes)[tr]),tuple(g)))
    assert sorted(np.concatenate([o.test_indices for o in out]))==list(range(13))
    return out
D.build_gene_folds=semantic
import training as st,source_flow_training as flow,experiment_b as B,prepare_observed_calibration as cal
C=importlib.import_module('Condition&LabelDomainShift')
mode=os.getenv('MODE','pilot')
pilot=mode.startswith('pilot')
gpu='cuda:0' if torch.cuda.is_available() else 'cpu'
out=here/mode
out.mkdir(exist_ok=True)
epochs=1 if pilot else 10
ode=4 if pilot else 150
draws=4 if pilot else 16
spots=4 if pilot else 32
gate=128 if pilot else 512
fit=128 if pilot else 1024
seeds=[1212] if pilot else [1212,1213,1214]
common=['--device',gpu,'--no-progress']
diag=['--allow-failed-performance'] if pilot else []
cfg=dict(mode=mode,device=gpu,epochs=epochs,ode=ode,steps=ode*4,draws=draws,max_spots=spots,validation_rows=gate,max_fit_rows=fit,experiment_B_seeds=seeds,controlled_seeds=[1212],folds=p['folds'],split_seed=0,model_seed=1202,commit='9ece6d2aee367a32a4763605ee999fc83a54bee6')
def save(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str))
if (out/'config.json').exists():assert json.loads((out/'config.json').read_text())==cfg
save(out/'config.json',cfg)
def log(*args):
    print(time.strftime('%H:%M:%S'),*args,flush=True)
def call(mod,*args):
    cmd=[mod.__name__+'.py',*map(str,args)]
    log(*cmd[:3],*cmd[-2:])
    prev=sys.argv
    with open(out/'run.log','a') as fp,contextlib.redirect_stdout(fp),contextlib.redirect_stderr(fp):
        print(cmd,flush=True)
        try:
            sys.argv=cmd
            mod.main()
        finally:sys.argv=prev
def rows(n):
    return np.sort(np.random.default_rng(1202).choice(n,min(gate,n),replace=False))
orig_sd=st._stdiff_performance
def sd_gate(model,x,c,mu,f,mask,names,genes,settings,device,loss):
    ix=rows(len(x))
    return orig_sd(model,x[ix],c[ix],mu,f,mask,np.asarray(names)[ix],genes,settings,device,loss)
st._stdiff_performance=sd_gate
orig_fl=flow.evaluate_flow_imputation
def fl_gate(model,x,c,**kw):
    ix=rows(len(x))
    kw['spot_names']=np.asarray(kw['spot_names'])[ix].tolist()
    return orig_fl(model,x[ix],c[ix],**kw)
flow.evaluate_flow_imputation=fl_gate
def prep():
    base=data
    if pilot:
        base=out/'inputs'
        base.mkdir(exist_ok=True)
        for role,k in [('source',256),('target',256)]:
            path=base/(role+'.h5ad')
            if path.exists():continue
            a=D.read_h5ad(data/path.name)
            rng=np.random.default_rng(1202)
            idx=np.concatenate([rng.choice(ix,k,replace=False) for ix in a.obs.groupby('station',observed=True).indices.values()])
            a[np.sort(idx)].copy().write_h5ad(path)
    if not (out/'split/split.json').is_file():
        call(C,'split','--sc-path',base/'source.h5ad','--output-dir',out/'split','--seed',0)
    return base
def run(task,method,base):
    r=out/task/method
    source=r/'source'
    sd=method=='stdiff'
    b=task=='ExperimentB'
    targets={s:r/f'target{s}' for s in (seeds if b else [1212])}
    paths=['--sc-path',base/'source.h5ad','--spatial-path',base/'target.h5ad']
    params=['--dataset','dataset_aq','--epochs',epochs,'--batch-size',p['train_batch'],'--hidden-size',32,'--depth',2,'--heads',2,'--learning-rate',0.001,'--validation-batch-size',512,'--validation-num-noise-samples',draws,*common,*diag]
    if sd:params+=['--method','stdiff','--steps',4*ode,'--no-plots']
    else:params+=['--flow-mode','missing-only','--validation-max-samples',300000,'--validation-ode-steps',ode,'--amp','off','--mlp-ratio',2,'--checkpoint-every',epochs]
    for seed,where in [(1202,source),*targets.items()]:
        extra=[] if where==source else ['--training-domain','target',*(['--source-run-dir',source] if sd else [])]
        if (where/'done.json').exists():continue
        log('TRAIN',task,method,seed)
        try:
            call(st if sd else flow,*params,*paths,*extra,'--model-seed',seed,'--output-dir',where)
        except RuntimeError as exc:
            if 'gate failed for folds' not in str(exc):raise
            log('GATE FAILED',str(exc))
        assert len(list((where/'checkpoints').glob('fold_*.pt')))==5
        records=json.loads((where/'gene_folds.json').read_text())
        assert [v['test_genes'] for v in records]==list(p['folds'].values())
        save(where/'done.json',cfg)
    failures=[]
    for where in [source,*targets.values()]:
        name=('stdiff_performance' if sd else 'source_flow_performance') if where==source else 'target_validation_performance'
        gates=json.loads((where/(name+'.json')).read_text())
        assert len(gates)==5
        failures.extend([(where.name,k) for k,v in gates.items() if not v['passed']])
    save(r/'failed_gates.json',failures)
    if failures:log('Diagnostic only',failures)
    refs=['--source-run-dir',source]+sum([['--target-run-dir',t] for t in targets.values()],[])
    sampling=['--num-times',2 if pilot else 8,'--fit-samples',draws,'--evaluation-samples',draws,'--rff-features',2 if pilot else 32,'--ode-steps',ode,'--batch-size',2*draws,'--max-spots',spots,'--seed',1202,*common,*(['--allow-failed-performance'] if failures or pilot else [])]
    if b:
        summary=[]
        for fold in range(1,6):
            e=r/'eval'/str(fold)
            c=r/'fit'/str(fold)
            summary.extend(['--fold-dir',e])
            args=[*refs,*paths,*sampling,'--fold',fold]
            call(B,'evaluate',*args,'--check-only')
            if not (c/'calibration.json').is_file():
                call(cal,'--source-run-dir',source,'--target-run-dir',targets[1212],*paths,'--fold',fold,'--calibration-method','translation','--seed',1212,'--device',gpu,'--max-fit-rows',fit,'--output-dir',c)
            call(B,'evaluate',*args,'--calibration-dir',c,'--translation-diagnostics','--resume-spots',r/'resume'/str(fold),'--output-dir',e)
        call(B,'summarize',*summary,'--output-dir',r/'summary')
    else:
        call(C,'evaluate','--split-dir',base,*refs,*sampling,'--max-fit-rows',fit,'--sweep','--output-dir',r/'sweep')
    log('DONE',task,method)
# Use the original AQ MLP expansion, which is not exposed on the stDiff CLI.
train_sd=st.train_experiment
def train_model(*a,**kw):
    kw['train_params']['mlp_ratio']=2.0
    return train_sd(*a,**kw)
st.train_experiment=train_model
# Use a fixed subset of the held-out source observations for the quadratic MMD calculation.
diag_orig=B._translation_observed_diagnostics
def mmd_sample(src,selected,ob,band,delta):
    ix=np.sort(np.random.default_rng(1212).choice(len(ob),min(len(ob),fit),replace=False))
    return diag_orig(src,selected,ob[ix],band,delta)
B._translation_observed_diagnostics=mmd_sample
import batch_aq
if __name__=='__main__':
    base=prep()
    for task,d in [('ExperimentB',base),('ConditionLabel',out/'split')]:
        for method in ['source_flow','stdiff']:
            if os.getenv('ONLY') and os.getenv('ONLY')!=method:continue
            run(task,method,d)
