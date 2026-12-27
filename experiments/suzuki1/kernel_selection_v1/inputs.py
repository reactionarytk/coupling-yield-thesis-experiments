"""Load frozen cohorts, split checks and precomputed row-only chemistry."""
import sys,os,json,hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
O=Path(os.environ['KS_RUN']).resolve()
assert D.parents[2] not in O.parents
sys.path[:0]=[str(D.parent/n) for n in ['transfer_decision_v2','role_site_feature_selection','code']]
import fit_td as td
from fit_td import checks,st,gm,ids,digest,read
from chemistry import NAMES
P=read(D/'protocol.json')
audit=read(D/'audit.json')
assert all(audit['checks'].values()) and audit['views']==digest(O/'views.npz')
assert td.sign==td.read(td.D/'lock.json')['signature']
assert audit['source']==digest(D/'prepare.py')
with np.load(O/'views.npz') as f:
    assert np.array_equal(f['ids'],ids)
    Z,F,atom=f['z'],np.unpackbits(f['fp'],axis=-1),f['atom']
groups={f'G{1+s+2*g}':tuple(range(s*23+l,s*23+r)) for s in range(2) for g,(l,r) in enumerate([(0,7),(7,18),(18,23)])}
groups.update(G7=(46,),G8=(47,))
def sha(*x):return hashlib.sha256(''.join(x).encode()).hexdigest()
base=sha(td.sign,digest(td.src/'splits.json'),digest(D/'protocol.json'),digest(D/'audit.json'),digest(Path(__file__)))
def save(file,r):
    tmp=file.with_suffix('.part')
    tmp.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,indent=1,default=lambda x:x.item()),'utf8')
    tmp.replace(file)
splits=['recipe','product_scaffold','boryl_unseen','leaving_unseen','block','random']
keys=[p+'_'+str(i) for p in splits for i in range(1,6)]
assert set(keys)==set(td.spl)
