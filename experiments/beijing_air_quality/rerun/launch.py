"""Run from the root of a fresh Colab experiment directory."""
import os
import json
import subprocess
import sys
from pathlib import Path
import torch

root = Path(__file__).resolve().parent
os.chdir(root)
os.environ.update(MODE='sampled', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
out = root / 'sampled'
out.mkdir(exist_ok=True)
runtime = {'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', 'torch': str(torch.__version__),
           'cuda': torch.version.cuda, 'python': sys.version, 'experiment': '9ece6d2'}
info = out / 'runtime.json'
if info.exists() and json.loads(info.read_text()) != runtime:
    raise RuntimeError('Runtime changed. Use a fresh working directory.')
info.write_text(json.dumps(runtime, indent=2))
print(runtime, flush=True)
# Use the original training/evaluation commands, replacing just the backup hook.
source = Path('patch.py').read_text()
start = source.index("backup=Path(os.environ['AQ_BACKUP'])")
stop = source.index('call=app.call', start)
Path('train_aq.py').write_text(source[:start] + 'from export_folds import publish as sync\n' + source[stop:])
for script in ('train_aq.py', 'aggregate.py', 'export_folds.py'):
    code = subprocess.call([sys.executable, '-u', script])
    if code:
        sys.exit(code)
