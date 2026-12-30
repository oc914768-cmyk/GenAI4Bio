from pathlib import Path
# Load the AQ fold registration before upstream modules bind build_gene_folds.
import run_aq as app
from stdiff_protocol import completed_stdiff_epoch
calibration = app.cal
src = Path(calibration.__file__)
code = src.read_text()
old = 'source.get("epoch") != experiment["settings"]["epochs"]'
assert code.count(old) == 1
new = '(not completed_stdiff_epoch(source, experiment["settings"]["epochs"]) if source["method"] == "stdiff" else ' + old + ')'
calibration.completed_stdiff_epoch = completed_stdiff_epoch
exec(compile(code.replace(old, new), str(src), "exec"), vars(calibration))
app.C.prepare = calibration.prepare
assert app.cal is calibration and app.C.prepare is calibration.prepare
# Run one original training fold at a time to make completed folds reusable.
import os, zipfile, json, time
backup=Path(os.environ['AQ_BACKUP'])
def sync():
    if not backup.parent.is_dir():return
    staging=backup.with_suffix('.pending')
    with zipfile.ZipFile(staging,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for f in app.out.rglob('*'):
            if not f.is_file() or f.name=='run.log': continue
            parts=f.relative_to(app.out).parts
            if 'resume' in parts or any(p.startswith('.') for p in parts):continue
            z.write(f,f.relative_to(app.here))
    os.replace(staging,backup)
    app.log('Saved',backup.name)
call=app.call
def resume_call(mod,*args):
    if mod not in (app.st,app.flow):
        val=call(mod,*args)
        if mod==app.B and '--calibration-dir' in args:sync()
        return val
    run=Path(args[args.index('--output-dir')+1])
    for fold in range(1,6):
        marker=run/f'completed_{fold}.json'
        cp=run/'checkpoints'/f'fold_{fold:02d}.pt'
        if marker.is_file():
            assert app.sha(cp)==json.loads(marker.read_text())['sha256']
            continue
        app.log('Start fold',fold,run.relative_to(app.out))
        try:
            call(mod,*args,'--fold',fold,'--allow-existing')
        except RuntimeError as e:
            if 'gate failed for folds' not in str(e):raise
            app.log('Diagnostic',str(e))
        checkpoint=app.torch.load(cp,map_location='cpu',weights_only=False)
        assert checkpoint.get('training_status','complete')=='complete' and checkpoint['fold']==fold
        if mod==app.st: assert completed_stdiff_epoch(checkpoint,app.epochs)
        app.save(marker,{'sha256':app.sha(cp)})
        app.log('Completed',len(list(app.out.rglob('completed_*.json'))),'/60')
        sync()
app.call=resume_call
if __name__ == '__main__':
    base = app.prep()
    for task, data in [('ExperimentB', base), ('ConditionLabel', app.out/'split')]:
        for model in ['source_flow', 'stdiff']:
            exp = app.out / task / model
            done = exp / ('summary/summary.json' if task == 'ExperimentB' else 'sweep/five_fold.csv')
            if done.is_file():
                app.log("Reuse",task,model)
                continue
            app.run(task,model,data)
            sync()
    import collect
    collect.collect()
