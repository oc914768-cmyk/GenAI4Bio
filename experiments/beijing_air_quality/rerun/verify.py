"""Verify the CPU rerun archives using the standard library. Never unpickle models."""
from pathlib import Path
from zipfile import ZipFile, is_zipfile
from io import BytesIO
import csv
import hashlib
import json
import sys

from export_folds import inventory, TABLES

def require(condition, label):
    if not condition:
        raise ValueError(label)

def audit(root, partial=False):
    root = Path(root)
    expected = list(inventory())
    files = sorted((root / 'weights').glob('*.zip'))
    require(0 < len(files) <= len(expected), 'No checkpoints or excess archives')
    runtime = (root / 'runtime.json').read_bytes()
    require(json.loads(runtime)['gpu'] == 'CPU', 'Unexpected runtime')
    seen = {}
    for path in files:
        idx = int(path.name[:2])
        require(1 <= idx <= len(expected) and idx not in seen, path)
        run, fold = expected[idx-1]
        require(path.name == f'{idx:02d}_{"_".join(run.parts)}_fold{fold}.zip', path)
        folder = run.as_posix()
        with ZipFile(path) as z:
            require(z.testzip() is None, path)
            require(z.read('runtime.json') == runtime, 'Mixed runtimes')
            config = json.loads(z.read('config.json'))
            require(config['device'] == 'cpu' and config['epochs'] == 10 and config['max_spots'] == 32, 'Configuration mismatch')
            name = f'{folder}/checkpoints/fold_{fold:02d}.pt'
            raw = z.read(name)
            digest = hashlib.sha256(raw).hexdigest()
            require(digest == json.loads(z.read(f'{folder}/completed_{fold}.json'))['sha256'], name)
            require(is_zipfile(BytesIO(raw)), name)
            with ZipFile(BytesIO(raw)) as model:
                require(model.testzip() is None and any(p.endswith('/data.pkl') for p in model.namelist()), name)
            seen[idx] = (path.name,hashlib.sha256(path.read_bytes()).hexdigest(),digest)
    print('Verified model checkpoints:', len(seen), '/', len(expected))
    if partial:
        return
    require(len(seen) == len(expected), 'Missing folds')
    for table,count in {**TABLES,'checkpoints':60}.items():
        with (root / (table+'.csv')).open(newline='') as f:
            rows = list(csv.DictReader(f))
        require(len(rows) == count, table)
        if table == 'checkpoints':
            require([(r['archive'],r['archive_sha256'],r['sha256']) for r in rows] == [seen[k] for k in sorted(seen)],table)
        if table == 'paired':
            keys={(r['task'],r['model'],r['case'],float(r['alpha']),int(r['fold'])) for r in rows}
            wanted={(t,m,c,a,f) for t in ['ExperimentB','ConditionLabel'] for m in ['source_flow','stdiff']
                    for c in (['real'] if t=='ExperimentB' else 'ABCDEF')
                    for a in ([1.] if t=='ExperimentB' else [0,.25,.5,.75,1.,1.25]) for f in range(1,6)}
            require(keys == wanted,'Incomplete paired evaluation')
    print('Verified results and checkpoint manifest.')

if __name__ == '__main__':
    audit(Path(__file__).resolve().parent/'cpu_20261230', '--partial' in sys.argv)
