from pathlib import Path
import subprocess,sys,zipfile,io,hashlib,tempfile,os,json
base='0e48138fde515acd6f1f42335b306ffaf9da007b'
h='experiments/suzuki1/literature_reproduction_v3'
tag,note=sys.argv[1:];root=Path('backup/lb3').resolve();target=root/(tag+'.zip')
def run(*a):return subprocess.check_output(['git','-C','v3',*a])
br=run('branch','--show-current').decode().strip()
assert br=='research/suzuki1-literature-reproduction-v3' and not target.exists()
for name in [h+'/README.md','docs/当前论文进度.md']:
 with (Path('v3')/name).open('a',encoding='utf8') as f:f.write('\n\nLB3 '+tag+'　'+note+'\n')
run('add','--',h,'docs/当前论文进度.md')
for n in run('-c','core.quotepath=false','diff','--cached','--name-only').decode().splitlines():
 assert Path(n).suffix in ['.md','.csv','.py','.json','.png'] and (n.startswith(h+'/') or n=='docs/当前论文进度.md')
run('commit','-m','LB3 '+tag)
sha=run('rev-parse','HEAD').decode().strip()
print(sha,flush=True)
pack=root/(tag+'.bundle')
run('bundle','create',str(pack),base+'..HEAD')
run('bundle','verify',str(pack))
patch=run('diff','--binary',base,sha)
pub=run('archive','--format=zip',sha,h,'docs/当前论文进度.md')
with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED) as z:
 z.write(pack,pack.name);z.writestr(tag+'.patch',patch);z.writestr('public.zip',pub)
with tempfile.TemporaryDirectory(dir=root) as tmp,zipfile.ZipFile(target) as z:
 assert z.testzip() is None
 b=z.extract(pack.name,tmp)
 assert run('bundle','list-heads',b).split()[0].decode()==sha
 with zipfile.ZipFile(io.BytesIO(z.read('public.zip'))) as q:
  assert q.testzip() is None
  for s in q.namelist():
   if s.endswith('/'):continue
   raw=run('show',sha+':'+s)
   assert raw==q.read(s) or raw.replace(b'\r\n',b'\n')==q.read(s).replace(b'\r\n',b'\n')
 run('apply','--reverse','--check',z.extract(tag+'.patch',tmp))
result=dict(sha=sha,archive=target.name,sha256=hashlib.sha256(target.read_bytes()).hexdigest(),base=base,restore_verified=True,pushed=False)
try:
 subprocess.run(['git','-C','v3','push','origin','HEAD:refs/heads/'+br],check=True,timeout=25)
 result['pushed']=run('ls-remote','--heads','origin','refs/heads/'+br).split()[0].decode()==sha
except Exception as e:print(str(e))
target.with_suffix('.json').write_text(json.dumps(result,indent=2))
print(result)
