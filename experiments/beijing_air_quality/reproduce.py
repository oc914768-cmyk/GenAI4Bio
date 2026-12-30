"""Verify the AQ archive and stage the original run without editing the project root."""
import argparse
import csv
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / 'inputs/AQ_9ece6d2.zip'
PARTS = [ROOT / f'archive/CPU_partial_8_of_60.zip.part{i:02d}' for i in range(3)]
WORK = ROOT / 'work'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify():
    for line in (ROOT / 'SHA256SUMS').read_text().splitlines():
        expected, name = line.split('  ', 1)
        if digest((ROOT / name).read_bytes()) != expected:
            raise ValueError(f'Checksum mismatch: {name}')
    raw = b''.join(part.read_bytes() for part in PARTS)
    if digest(raw) != '7ed4ccb52ec399da1fccddaac7ad6c7dd60ff661fde278743cc74ecc004456f8':
        raise ValueError('Reassembled archive failed verification')
    with ZipFile(INPUT) as data, ZipFile(BytesIO(raw)) as checkpoint:
        for z in (data, checkpoint):
            if z.testzip() or any(Path(p).is_absolute() or '..' in Path(p).parts for p in z.namelist()):
                raise ValueError(f'Invalid archive: {z.filename}')
        for script in ['run_aq.py', 'collect.py', 'batch_aq.py', 'aq/preprocessing.py']:
            if data.read(script) != (ROOT / 'code' / Path(script).name).read_bytes():
                raise ValueError(script)
        for domain, protocol in [('source', 'flow_protocol'), ('target', 'flow_evaluation')]:
            expected = json.loads(data.read(f'aq/{protocol}.json'))[domain]
            if digest(data.read(f'aq/{domain}.h5ad')) != expected:
                raise ValueError(domain)
            split = json.loads(checkpoint.read('sampled/split/split.json'))[domain]
            if digest(checkpoint.read(f'sampled/split/{domain}.h5ad')) != split['sha256']:
                raise ValueError(f'Split mismatch: {domain}')
        with (ROOT / 'archive/checkpoint_validation.csv').open() as f:
            rows = list(csv.DictReader(f))
        if len(rows) != 8 or len({(r['run'], r['fold']) for r in rows}) != 8:
            raise ValueError('Invalid checkpoint inventory')
        for r in rows:
            prefix = "sampled/ExperimentB/source_flow/" + r['run']
            fold = int(r['fold'])
            sha = digest(checkpoint.read(f'{prefix}/checkpoints/fold_{fold:02d}.pt'))
            if sha != r['sha256'] or sha != json.loads(checkpoint.read(f'{prefix}/completed_{fold}.json'))['sha256']:
                raise ValueError(f'{prefix} {fold}')
    print('Verified files, original inputs, controlled split and 8 archived checkpoints.')
    return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('verify', 'prepare', 'run'), nargs='?', default='verify')
    args = parser.parse_args()
    raw = verify()
    if args.action == 'verify':
        return
    WORK.mkdir(exist_ok=True)
    backup = WORK / 'CPU_partial_8_of_60.zip'
    if not backup.exists():
        backup.write_bytes(raw)
    elif backup.read_bytes() != raw:
        raise ValueError(f'Existing backup differs: {backup}')
    with ZipFile(INPUT) as z:
        for entry in z.namelist():
            path = WORK / entry
            if path.exists():
                if path.read_bytes() != z.read(entry):
                    raise ValueError(f'Existing file differs: {path}')
            else:
                z.extract(entry, WORK)
    for name in ('patch.py', 'aggregate.py'):
        path = WORK / name
        if path.exists() and path.read_bytes() != (ROOT / 'code' / name).read_bytes():
            raise ValueError(f'Existing file differs: {path}')
        shutil.copyfile(ROOT / 'code' / name, path)
    if args.action == 'prepare':
        print('Staged historical code and data in', WORK)
        return
    # Keep output on local disk. The original backup hook is disabled without a Drive folder.
    env = dict(os.environ, MODE='sampled', OPENBLAS_NUM_THREADS='1',
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
               AQ_BACKUP=str(WORK / 'no_drive' / 'backup.zip'))
    for script in ('patch.py', 'aggregate.py'):
        subprocess.run([sys.executable, '-u', script], cwd=WORK, env=env, check=True)
    print('Generated tables in', WORK / 'sampled')


if __name__ == '__main__':
    main()
