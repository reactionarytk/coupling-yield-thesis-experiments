"""Check the signed bytes from the independently read-back archives and record aggregate progress."""
from score import *
from archive import filehash
import io,platform,zipfile,importlib.metadata as md
def main():
 verify()
 m=read(H/'recovery_manifest.json')
 m['cloud_cpu']=[]
 for t in ['Cloud28','CPUstart','DevCPU','CPUResult']:
  f=Path('backup')/('LB2_'+t+'_private.json')
  data=read(f)
  z=Path('backup/restore')/data['archive']
  r=read(z.with_suffix('.verified.json'))
  assert filehash(z)==data['sha256']==r['sha256'] and r['byte_restore']
  data.update(relative_root='lb2',readback=r)
  m['cloud_cpu'].append(data)
  if t not in ['DevCPU','CPUResult']:continue
  with zipfile.ZipFile(z) as src:
   for n,v in data['members'].items():
    if not n.endswith('.pt'):continue
    raw=src.read(n)
    assert sha(raw)==v['sha256']
    obj=ck(io.BytesIO(raw))
    v.update(epochs=len(obj['hist']),done=obj['done'])
    if n.startswith('private/cpuN0/'):
     key=Path(n).stem[3:-2];j=int(Path(n).stem[-1]);assert j in range(1,5)
     a,b=plans[key][-1][j-1]
     assert obj['sig']==sha([digest(H/'protocol.json'),digest(H/'gn.py'),digest(H/'cpu_gnan.py'),digest(H/'gn_lowmem.py'),ids[a].tolist(),ids[b].tolist(),500])
     assert np.array_equal(obj['idx'],b) and all(s in obj for s in ['net','best_state','opt','sch','cpu','random','np'])
     v.update(selected_epoch=obj['ep'],signature=obj['sig'])
    print(n,v['epochs'],v['done'])
 m['cpu_restore']='Extract into lb2 in listed order, on a clean destination. Trusted private checkpoints only. Restore historical RSAY, RSGT and SCAY inputs and author code separately. Keep CPU and Windows paths separate.'
 save('recovery_manifest.json',m)
 save('cpu_environment.json',dict(python=platform.python_version(),torch=torch.__version__,cuda=torch.cuda.is_available(),packages={k:md.version(k) for k in ['transformers','tokenizers','dgl','torchdata','numpy','rdkit','pandas']},torch_threads={'GNAN':1,'Y0':4},cpu_affinity=len(os.sched_getaffinity(0))))
if __name__=='__main__':main()

