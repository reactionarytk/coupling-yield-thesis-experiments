"""Lightweight private second copy for finished outer predictions. Never discard original optimizer files."""
import torch,os,json,io,zipfile,sys,shutil
from archive import verify,filehash,Path,hashlib
from data import plans,ids,sha
def export(tag):
 dest=Path('backup')/('LB2_'+tag+'_private.zip')
 if dest.exists():
  meta=json.loads(dest.with_suffix('.json').read_text());assert filehash(dest)==meta['sha256'];return
 prev=sorted(dest.parent.glob('LB2_*_private.json'),key=lambda f:f.stat().st_mtime)
 stored=set()
 for p in prev:
  r=json.loads(p.read_text())
  if (dest.parent/r['archive']).exists():stored.update(r['members'])
 states={};sources={}
 tmp=dest.with_suffix('.part')
 with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as out:
  for p in sorted(Path('private').glob('*.pt')):
   if not (p.name.endswith('_0.pt') or p.name.startswith('small_') or p.name.startswith('Y1_product_scaffold_1_1')):continue
   key='private/finished/'+p.name
   if key in stored:continue
   z=torch.load(p,map_location='cpu',weights_only=False)
   if not z['done']:continue
   if p.name.endswith('_0.pt'):
    k=p.stem.split('_',1)[1][:-2];assert list(z['idx'])==list(plans[k][2])
   if shutil.disk_usage('.').free<1200*1024**2:raise RuntimeError('Reserve 1.2 GiB for live training, secondary copy deferred')
   # Finished runs keep the fitted predictor, not a second copy of the Adam moments.
   omit={'opt','sch','lr','cpu','cuda','np','rng','random','best_state'}
   if p.name.startswith('small_'):omit.add('net')
   saved={k:v for k,v in z.items() if k not in omit}
   f=io.BytesIO();torch.save(saved,f);data=f.getvalue()
   r=torch.load(io.BytesIO(data),map_location='cpu',weights_only=False)
   assert r['done'] and (r['pred']==z['pred']).all()
   states[key]={'bytes':len(data),'sha256':sha(data)}
   sources[key]=filehash(p)
   out.writestr(key,data)
  out.writestr('manifest.json',json.dumps(states,indent=2))
 tmp.replace(dest);verify(dest)
 item=dict(archive=dest.name,sha256=filehash(dest),size=dest.stat().st_size,members=states,source_hashes=sources,restored=True,relative_root='benchmark_v2',predecessors=[v.name for v in prev],kind='finished inference only. Primary full checkpoints stay under private/. No optimizer replacement.')
 dest.with_suffix('.json').write_text(json.dumps(item,indent=2))
 print(dest,len(states),item['size'])
if __name__=='__main__':export(sys.argv[1])
