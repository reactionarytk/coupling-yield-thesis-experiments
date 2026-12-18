"""Create a new private checkpoint, read back each member and record only a receipt publicly."""
import hashlib,os,sys,zipfile,json
from pathlib import Path
out=Path(os.environ['BY_OUT']).resolve()
backup=out.parent/'backup'
here=Path(__file__).resolve().parent
assert here.parents[2] not in backup.parents and here.parents[2] not in out.parents
stage=sys.argv[1]
dest=backup/('private_'+stage+'.zip')
backup.mkdir(parents=True,exist_ok=True)
digest=lambda b:hashlib.sha256(b).hexdigest()
files=sorted(p for p in out.rglob('*') if p.is_file() and p.suffix!='.temp')
manifest={p.relative_to(out).as_posix():digest(p.read_bytes()) for p in files}
with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_STORED) as z:
 for p in files:z.write(p,p.relative_to(out).as_posix())
 z.writestr('sha256.json',json.dumps(manifest,indent=1))
with zipfile.ZipFile(dest) as z:
 assert z.testzip() is None
 for name,sha in manifest.items():assert digest(z.read(name))==sha
receipt=dict(stage=stage,private_location='BY_OUT/../backup/'+dest.name,members=len(manifest),sha256=digest(dest.read_bytes()),readback='all members verified',base='PG_SOURCE: authorized RSAY p0 archive, molecule cache and PG_OUT geometry')
(here/('receipt_'+stage+'.json')).write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
print(receipt)

