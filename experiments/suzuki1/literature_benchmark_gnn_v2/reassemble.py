"""Read back and verify a private training checkpoint split across small zip files."""
from archive import Path,verify,filehash,json,zipfile,hashlib
def rebuild(prefix,src=Path('backup/restore')):
 parts=sorted(src.glob(prefix+'_part*.zip'))
 info=[]
 for p in parts:
  with zipfile.ZipFile(p) as z:
   meta=json.loads(z.read('index.json'));data=z.read('chunk')
   assert meta['part']==len(info) and hashlib.sha256(data).hexdigest()==meta['part_hash']
   info.append(meta)
 assert len(info)==info[0]['parts'] and len({r['sha256'] for r in info})==1
 name=info[0]['archive']
 assert name==Path(name).name and name.endswith('_private.zip')
 out=src/name
 if not out.exists():
  with out.with_suffix('.buffer').open('wb') as f:
   for part in parts:
    with zipfile.ZipFile(part) as z:f.write(z.read('chunk'))
  assert filehash(out.with_suffix('.buffer'))==info[0]['sha256']
  out.with_suffix('.buffer').replace(out)
 assert filehash(out)==info[0]['sha256'];verify(out)
 r=dict(archive=name,sha256=filehash(out),parts=[dict(file=p.name,sha256=filehash(p)) for p in parts],restored=True)
 out.with_suffix('.verified.json').write_text(json.dumps(r,indent=2))
 print(name,r['sha256'])
if __name__=='__main__':rebuild('LB2_Y1train')
