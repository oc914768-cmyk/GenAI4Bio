import os,shutil
from pathlib import Path
root=Path("sampled")
folder=Path(os.environ['AQ_BACKUP']).parent
if folder.is_dir():
    for name in ['paired','features','samples','seeds','gates','five_fold']:
        f=root/(name+'.csv')
        shutil.copyfile(f,folder/f.name)
    print('Saved 6 CSVs to Drive')
