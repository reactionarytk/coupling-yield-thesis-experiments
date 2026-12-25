"""Resume missing 999-tree fits on CPU, distributing only unfinished folds."""
import sys,os,json
from pathlib import Path
from fps import H,D,run
work=[(n,k) for k in json.loads((D/'splits.json').read_text()) if not k.startswith('B80') for n in ['DRFP','RXNFP'] if not (H/(n+'_'+k+'.npz')).exists()]
# A claim is local-only. Remove stale markers after confirming all processes have stopped.
for n,k in work:
    f=H/(n+'_'+k+'.claim')
    try:f.touch(exist_ok=False)
    except FileExistsError:continue
    try:
        os.environ['JOB']=k
        print('begin',n,k,flush=True)
        run(n,0,1)
    finally:f.unlink()

