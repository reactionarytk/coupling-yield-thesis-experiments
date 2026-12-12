"""Incremental private snapshots. Run from root of the private experiment, outside Git."""
import json,hashlib,zipfile,os,sys,io,shutil,tempfile,subprocess
from pathlib import Path
from datetime import datetime
def filehash(p):
 h=hashlib.sha256()
 with p.open('rb') as r:
  for b in iter(lambda:r.read(1048576),b''):h.update(b)
 return h.hexdigest()
def snapshot(name,patterns):
 target=Path('backup')/('LB2_'+name+'_private.zip')
 assert not target.exists()
 source=Path('private');meta={}
 for j in sorted(target.parent.glob('LB2_*_private.json'),key=lambda p:p.stat().st_mtime):
  item=json.loads(j.read_text())
  if (target.parent/item['archive']).exists():meta.update(item['members'])
 files=sorted(set(p for pattern in patterns for p in source.glob(pattern) if p.is_file()))
 m={}
 with zipfile.ZipFile(target.with_suffix('.part'),'w',zipfile.ZIP_DEFLATED,compresslevel=1) as out:
  for f in files:
   key=f.as_posix()
   if f.suffix not in ['.pt','.pkl','.json','.npz','.log']:raise ValueError(key)
   b=f.read_bytes();sig=hashlib.sha256(b).hexdigest()
   if meta.get(key,{}).get('sha256')==sig:continue
   m[key]={'bytes':len(b),'sha256':sig}
   out.writestr(key,b);del b
  out.writestr('manifest.json',json.dumps(m,indent=2))
 target.with_suffix('.part').replace(target)
 verify(target)
 r=dict(archive=target.name,sha256=filehash(target),size=target.stat().st_size,members=m,restored=True,relative_root='benchmark_v2',predecessors=sorted(f.name for f in target.parent.glob('LB2_*_private.json')))
 target.with_suffix('.json').write_text(json.dumps(r,indent=2))
 print(target,len(m),r['sha256'],r['size'])
def verify(target):
 with zipfile.ZipFile(target) as z,tempfile.TemporaryDirectory(dir=target.parent) as d:
  manifest=json.loads(z.read('manifest.json'))
  for n,meta in manifest.items():
   assert n.startswith('private/') and '..' not in Path(n).parts
   f=Path(z.extract(n,d))
   assert f.stat().st_size==meta['bytes'] and filehash(f)==meta['sha256']
   f.unlink()
if __name__=='__main__':
 if sys.argv[1]=='verify':verify(Path(sys.argv[2]))
 else:snapshot(sys.argv[1],sys.argv[2:] or ['*.pt','tok_*.pkl','graph.pkl'])
