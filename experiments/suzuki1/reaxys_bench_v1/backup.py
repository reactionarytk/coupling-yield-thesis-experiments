"""Private checkpoint export, verification by extraction, public outputs remain separate."""
import os,sys,hashlib,zipfile,json,tempfile,subprocess
from pathlib import Path
H=Path(os.environ['BENCH']).resolve()
root=H.parent
A=root/'backup'
stage=sys.argv[1]
target=A/(stage+'_private.zip')
def sha(p):
    d=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(1024*1024),b''):d.update(x)
    return d.hexdigest()
def want(f):
    if f.suffix in ('.part','.log','.claim'):return False
    if stage=='P1':return f.name.startswith(('part_','fine','coarse','legacy','data.','features.','private.csv'))
    if stage=='P2':return f.name.startswith(('rea43','Rea','RF023_','Common_','bank_','qm_'))
    return True
members=[p for p in H.iterdir() if p.is_file() and want(p)]+list((root/'refs').glob('*'))
if stage=='Final':members+=list(root.glob('*.log'))
manifest={p.relative_to(root).as_posix():sha(p) for p in members}
with zipfile.ZipFile(target.with_suffix('.part'),'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    for p,n in zip(members,manifest):z.write(p,n)
target.with_suffix('.part').replace(target)
with tempfile.TemporaryDirectory(dir=A) as tmp:
    with zipfile.ZipFile(target) as z:
        assert sorted(z.namelist())==sorted(manifest)
        for name,h in manifest.items():
            path=Path(z.extract(name,tmp));assert sha(path)==h
            path.unlink()
meta=dict(archive=str(target),hash=sha(target),verified=len(manifest),files=manifest,restore=str(root),requires='original TD2 private upstreams in 524; see README')
(A/(stage+'_private.json')).write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
print(meta['verified'],meta['hash'])
