"""Export independent, verified AQ checkpoints without loading pickle data."""
import csv
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

TABLES = {'five_fold': 74, 'paired': 370, 'features': 26,
          'seeds': 30, 'gates': 60, 'samples': 64}
BASE = Path(__file__).resolve().parent
ROOT = BASE / 'sampled'
OUT = BASE / 'exports'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory():
    for task in ('ExperimentB', 'ConditionLabel'):
        for method in ('source_flow', 'stdiff'):
            runs = ['source', 'target1212']
            if task == 'ExperimentB':
                runs.extend(['target1213', 'target1214'])
            for run in runs:
                for fold in range(1, 6):
                    yield Path(task, method, run), fold


def checkpoint(root, run, fold):
    marker = root / run / f'completed_{fold}.json'
    weights = root / run / 'checkpoints' / f'fold_{fold:02d}.pt'
    digest = json.loads(marker.read_text())['sha256']
    if sha(weights) != digest:
        raise ValueError(f'Invalid checkpoint: {weights}')
    return weights, marker


def pack(destination, paths):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix('.tmp')
    with ZipFile(temp, 'w', compression=ZIP_DEFLATED, compresslevel=3) as z:
        for path in paths:
            z.write(path, path.relative_to(ROOT))
    with ZipFile(temp) as z:
        if z.testzip() is not None:
            raise IOError(temp)
        for path in paths:
            if hashlib.sha256(z.read(path.relative_to(ROOT).as_posix())).hexdigest() != sha(path):
                raise IOError(path)
    os.replace(temp, destination)


def publish():
    if json.loads((ROOT / 'config.json').read_text())['device'] not in ('cpu','cuda:0'):
        raise RuntimeError('Unknown device')
    for i, (run, fold) in enumerate(inventory(), 1):
        part = OUT / f'{i:02d}_{run.parent.parent.name}_{run.parent.name}_{run.name}_fold{fold}.zip'
        if part.is_file() or not (ROOT / run / f'completed_{fold}.json').is_file():
            continue
        weights, marker = checkpoint(ROOT, run, fold)
        metadata = sorted((ROOT / run).glob('*.json'))
        history = ROOT / run / 'train_history.csv'
        files = [weights, marker, ROOT / 'config.json', ROOT / 'runtime.json']
        files.extend(p for p in metadata if not p.name.startswith('completed_'))
        if history.exists():
            files.append(history)
        pack(part, files)
        print('EXPORTED', part.name, sha(part), flush=True)


def finalize():
    publish()
    rows = []
    for i, (run, fold) in enumerate(inventory(), 1):
        weights, _ = checkpoint(ROOT, run, fold)
        part, = OUT.glob(f'{i:02d}_*.zip')
        with ZipFile(part) as z:
            if z.testzip() or hashlib.sha256(z.read(weights.relative_to(ROOT).as_posix())).hexdigest() != sha(weights):
                raise ValueError(part)
        rows.append([run.as_posix(), fold, weights.relative_to(ROOT).as_posix(),
                     sha(weights), part.name, sha(part)])
    files = []
    for table, count in TABLES.items():
        path = ROOT / (table + '.csv')
        with path.open(newline='') as stream:
            if len(list(csv.DictReader(stream))) != count:
                raise ValueError(path)
        files.append(path)
    manifest = ROOT / 'checkpoints.csv'
    with manifest.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['run', 'fold', 'path', 'sha256', 'archive', 'archive_sha256'])
        writer.writerows(rows)
    files += [manifest, ROOT / 'config.json', ROOT / 'runtime.json', ROOT / 'split/split.json']
    for method in ('source_flow', 'stdiff'):
        for name in ('by_fold.csv', 'five_fold.csv'):
            path = ROOT / 'ConditionLabel' / method / 'sweep' / name
            if path.exists():
                files.append(path)
    pack(OUT / 'results.zip', files)
    with (OUT / 'SHA256SUMS').open('w') as f:
        for path in sorted(OUT.glob('*.zip')):
            print(sha(path), path.name, sep='  ', file=f)
    print('Verified 60 checkpoints and six CSV tables.', flush=True)


if __name__ == '__main__':
    finalize()
