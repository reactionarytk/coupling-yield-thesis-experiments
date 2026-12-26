"""Back up only completed tasks, check every restored member, then replay actual checkpoints."""
import sys,json,zipfile,os,hashlib,tempfile
from pathlib import Path
import numpy as np
O=Path(os.environ['STOP_OUT']).resolve();H=Path(os.environ['BENCH']).resolve()
A=O.parent/'backup';A.mkdir(exist_ok=True);phase=sys.argv[1]
P=A/(phase+'_private.zip')
def digest(x):return hashlib.sha256(x.read_bytes()).hexdigest()
def backup():
 assert not P.exists(),P
 paths={};matches=[]
 for f in O.glob('cv_*.npz'):paths['private/'+f.name]=f
 for lock in sorted(O.glob('*.json')):
  out=lock.with_suffix('.npz')
  if not out.exists():continue
  j=json.loads(lock.read_text());matches.append(out)
  for f in [lock,out]+[O/(lock.stem+f'_cv{i}.npz') for i in range(4)]:paths['private/'+f.name]=f
 for f in [H/'data.npz',H/'features.npy',H.parent/'refs/regressor.py']:
  paths['parent/'+f.relative_to(H.parent).as_posix()]=f
 seen={k:digest(v) for k,v in paths.items()}
 with zipfile.ZipFile(P.with_suffix('.partial'),'w',zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
  for k,v in paths.items():archive.write(v,k)
 P.with_suffix('.partial').replace(P)
 (A/(phase+'_private.json')).write_text(json.dumps(dict(archive=str(P),sha256=digest(P),members=seen,completed=len(matches),restore=str(O.parent),source=str(H.parent),verified=False),indent=1),encoding='utf8')
def verify():
 manifest=A/(phase+'_private.json')
 z=json.loads(manifest.read_text());assert z['sha256']==digest(P)
 with tempfile.TemporaryDirectory(dir=A) as t:
  folder=Path(t)
  with zipfile.ZipFile(P) as archive:
   assert sorted(archive.namelist())==sorted(z['members'])
   for k,v in z['members'].items():
    path=Path(archive.extract(k,folder));assert digest(path)==v
  os.environ['BENCH']=str(folder/'parent/private')
  import train as se
  se.init()
  checkpoints=[]
  for name in ['coarseLig','papercoarseLig','fine','paperfine','coarse','papercoarse','fineLig','paperfineLig']:
   pair=folder/'private'/(name+'_recipe_1.npz')
   if not pair.exists():continue
   if name.startswith('paper'):se.g.paper();x=se.b.design(name[5:])
   else:se.b.makeModel=se.original;x=se.b.design(name)
   with np.load(pair) as w:
    m=se.build(x)
    for label,k in [('p',int(w['e'])),('p30',30)]:
     m.set_weights([w[f'w{k}_{i}'] for i in range(6)])
     predicted=m(x[w['b']],training=False).numpy().ravel()*100
     diff=float(np.max(np.abs(w[label]-predicted)))
     assert diff<1e-4
     checkpoints.append([name,k,diff])
  assert checkpoints
 z.update(verified=True,replay=checkpoints)
 manifest.write_text(json.dumps(z,indent=1),encoding='utf8')
 print(z['completed'],len(z['members']),'verified',len(checkpoints),'replayed',z['sha256'])
if __name__=='__main__':
 if not P.exists():backup()
 verify()
