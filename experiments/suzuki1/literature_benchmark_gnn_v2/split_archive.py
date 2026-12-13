"""Optional file-size fallback for private archives, paired with reassemble.rebuild()."""
from pathlib import Path
from archive import filehash
import zipfile,sys,hashlib,json,math
def split(tag,size=42_000_000):
 base=Path('backup');src=base/f'LB2_{tag}_private.zip';cfg=json.loads(src.with_suffix('.json').read_text())
 assert cfg['restored'] and filehash(src)==cfg['sha256']
 total=math.ceil(src.stat().st_size/size)
 assert total<100
 with src.open('rb') as f:
  for i in range(total):
   chunk=f.read(size)
   info=dict(archive=src.name,sha256=cfg['sha256'],part=i,parts=total,part_hash=hashlib.sha256(chunk).hexdigest())
   name=base/f'LB2_{tag}_part{i:02}.zip'
   if name.exists():
    with zipfile.ZipFile(name) as z:assert z.read('chunk')==chunk and json.loads(z.read('index.json'))==info
   else:
    with zipfile.ZipFile(name,'x') as z:
     z.writestr('chunk',chunk)
     z.writestr('index.json',json.dumps(info))
 print(tag,total)
if __name__=='__main__':split(sys.argv[1])

