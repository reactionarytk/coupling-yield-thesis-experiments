"""Verify release downloaded under backup/restore, including the patch against the base tree."""
from pathlib import Path
from archive import verify, filehash
import tempfile,zipfile,subprocess,sys,io,json
def git(*args):
 return subprocess.check_output(['git',*args]).decode().strip()
def check(p):
 with zipfile.ZipFile(p) as src,tempfile.TemporaryDirectory(dir=p.parent) as tmp:
  tmp=Path(tmp).resolve()
  if 'manifest.json' in src.namelist():
   verify(p)
   return {'sha256':filehash(p),'members':len(src.namelist())-1,'byte_restore':True}
  name=p.stem[4:]
  for ext in ['.bundle','.patch']:
   src.extract(name+ext,tmp)
  pack=tmp/(name+'.bundle')
  git('-C','repo','bundle','verify',pack)
  target=git('bundle','list-heads',pack).split()[0]
  base='86a6f20b5f1666df7454233ad126121b9fe8601f'
  targetdir=tmp/'base'
  targetdir.mkdir()
  def blob(commit,f):return subprocess.check_output(['git','-C','repo','show',commit+':'+f])
  path='docs/当前论文进度.md'
  (targetdir/'docs').mkdir()
  (targetdir/path).write_bytes(blob(base,path))
  git('-C',targetdir,'-c','core.autocrlf=false','apply','--whitespace=nowarn','--no-index','--binary',tmp/(name+'.patch'))
  with zipfile.ZipFile(io.BytesIO(src.read(name+'_public.zip'))) as pub:
   n=0
   for f in pub.namelist():
    if f.endswith('/'):continue
    restored=(targetdir/f).read_bytes()
    assert restored==blob(target,f),f
    exported=pub.read(f)
    assert restored==exported or (b'\0' not in restored and restored.replace(b'\r\n',b'\n')==exported.replace(b'\r\n',b'\n')),f
    n+=1
  return {'sha256':filehash(p),'commit':target,'restored_files':n,'patch_matches_git':True,'zip_matches_allow_checkout_eol':True}
if __name__=='__main__':
 for a in sys.argv[1:]:
  p=Path('backup/restore')/a
  r=check(p)
  p.with_suffix('.verified.json').write_text(json.dumps(r,indent=2))
  print(p.name,r)
