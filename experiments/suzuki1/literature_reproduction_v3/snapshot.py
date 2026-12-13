"""Save only to the authorized Windows private backup folder, not the Git tree."""
from audit import *
import zipfile,io
tag,*patterns=sys.argv[1:]
root=Path('backup/lb3')
f=root/(tag+'_private.zip')
assert not f.exists()
members={}
with zipfile.ZipFile(f.with_suffix('.tmp'),'x',zipfile.ZIP_STORED) as z:
 for a in patterns:
  files=list(D.glob(a));assert files
  for path in files:
   key=path.as_posix()
   b=path.read_bytes()
   assert key.startswith('private/lb3/') and key not in members
   z.writestr(key,b)
   members[key]=dict(sha256=sha(b),bytes=len(b))
 z.writestr('manifest.json',json.dumps(members))
f.with_suffix('.tmp').replace(f)
with zipfile.ZipFile(f) as z:
 assert z.testzip() is None
 for key,m in members.items():
  b=z.read(key);assert len(b)==m['bytes'] and sha(b)==m['sha256']
  if key.endswith('.pt'):
   state=ck(io.BytesIO(b));m.update(epoch=state['epoch'],updates=state['updates'])
   assert state['sch']['last_epoch']==state['updates']
  elif key.endswith('.npz'):
   r=np.load(io.BytesIO(b));assert (key.endswith('/random_ids.npz') and len(r.files)>0 and all(np.isfinite(r[k]).all() for k in r.files)) or np.isfinite(r['pred']).all()
item=dict(archive=str(f),restore_under='benchmark_v2',members=members,sha256=hashfile(f),readback=True)
f.with_suffix('.json').write_text(json.dumps(item,indent=2))
r=load(H/'recovery_manifest.json')
r.setdefault('private_backups',{})[tag]=item
save('recovery_manifest.json',r)
print(tag,len(members),item['sha256'])

