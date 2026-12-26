"""Reconstruct training boundaries only. No test labels exported here."""
import hashlib,os,json,sys
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
V=D.parent/'reaxys_bench_v1'
sys.path.insert(0,str(D.parent/'transfer_decision_v2'))
import fit_td as td
P=Path(os.environ['BENCH']).resolve()
O=Path(os.environ['STOP_OUT']).resolve()
assert D.parents[2] not in O.parents and P!=O
O.mkdir(exist_ok=True,parents=True)
cfg=json.loads((D/'protocol.json').read_text())
h=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
ix=lambda x:hashlib.sha256(np.array(x,dtype='<i8').tobytes()).hexdigest()
old=json.loads((V/'splits.json').read_text())
rec={'parent_sha256':h(V/'splits.json'),'clean_folds':h(td.src/'splits.json'),'protocol':h(D/'protocol.json'),'features':h(P/'features.npy'),'data':h(P/'data.npz'),'parts':{}}
with np.load(P/'data.npz') as raw:
 assert np.array_equal(raw['ids'],td.ids) and np.array_equal(raw['y'],td.y) and np.array_equal(raw['keep'],td.co.keep)
for group in cfg['protocols']:
 for i in range(1,6):
  key=group+'_'+str(i)
  file=P/f'part_{key}.npz'
  with np.load(file) as d:a,b,g=d['a'],d['b'],d['g']
  assert td.gm.sha(td.ids[a])==old[key]['fit'] and td.gm.sha(td.ids[b])==old[key]['test']
  if group=='B80':
   cal=np.array([],dtype=int)
   cv=[(a[~np.isin(a,v)],v) for v in np.array_split(a,4)]
   assert np.array_equal(np.sort(np.r_[a,b]),np.flatnonzero(td.co.keep))
  else:
   u,cal,v,groups,cv=td.checks(key)
   assert np.array_equal(a,u) and np.array_equal(b,v) and np.array_equal(g,groups[v])
  assert len(a)==old[key]['n_train'] and len(b)==old[key]['n_test']
  assert not set(a)&(set(cal)|set(b)) and len(cv)==4 and sorted(np.concatenate([v for u,v in cv]))==sorted(a)
  assert all(not(set(u)&set(v)) and sorted(np.r_[u,v])==sorted(a) for u,v in cv)
  rec['parts'][key]=dict(fit=len(a),test=len(b),cal=len(cal),part=h(file),dev_id=ix(td.ids[a]),test_id=ix(td.ids[b]),cal_id=ix(td.ids[cal]),inner=[[ix(td.ids[u]),ix(td.ids[v])] for u,v in cv])
  save=dict(a=a,b=b,cal=cal)
  for j,(u,v) in enumerate(cv):save['u'+str(j)]=u;save['v'+str(j)]=v
  np.savez(O/('cv_'+key+'.npz'),**save)
(D/'audit.json').write_text(json.dumps(rec,indent=1)+'\n',encoding='utf-8',**({} if sys.version_info<(3,10) else dict(newline='\n')))
print('verified',len(rec['parts']),'outer training boundaries and',4*len(rec['parts']),'inner splits')
