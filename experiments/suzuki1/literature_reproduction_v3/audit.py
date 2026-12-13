import os,sys,json,hashlib,subprocess,platform,shutil,random,importlib.metadata as md
from pathlib import Path
for key in ['HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_HUB_DISABLE_TELEMETRY','OTEL_SDK_DISABLED','DO_NOT_TRACK','WANDB_DISABLED']:os.environ[key]='1'
os.environ['WANDB_MODE']='disabled'
def local_only(e,args):
 if e in ('socket.connect','socket.sendto','socket.getaddrinfo','socket.gethostbyname'):raise PermissionError('Offline task')
sys.addaudithook(local_only)
import torch, numpy as np
H=Path(__file__).resolve().parent
D=Path('private/lb3')
old=H.parent/'literature_benchmark_gnn_v2'
def sha(b):return hashlib.sha256(b).hexdigest()
def hashfile(p):return sha(Path(p).read_bytes())
def load(f):return json.loads(Path(f).read_text(encoding='utf-8-sig'))
def save(f,v):
 p=H/f;p.with_suffix('.tmp').write_text(json.dumps(v,indent=2,ensure_ascii=False,default=str),encoding='utf8');p.with_suffix('.tmp').replace(p)
def git(d,*args):return subprocess.check_output(['git','-C',d,*args]).decode().strip()
def ck(p):return torch.load(p,weights_only=False,map_location='cpu')
def start():
 import psutil
 torch.manual_seed(524)
 g=torch.randn(100,100,device='cuda');assert torch.isfinite(g@g).all()
 env=dict(python=platform.python_version(),packages={n:md.version(n) for n in ['torch','dgl','rdkit','transformers','tokenizers','numpy','scikit-learn']},cpu=platform.processor(),cores=psutil.cpu_count(),ram=psutil.virtual_memory().total,free_disk=shutil.disk_usage('.').free,gpu=torch.cuda.get_device_name(),gpu_free_total=torch.cuda.mem_get_info(),driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader']).decode().strip(),CUDA=torch.version.cuda,matmul=True,network='local files only; Python socket audit hook; external telemetry disabled in task, no host-wide guarantee')
 save('environment.json',env);print(env,flush=True)
 refs={'gnan':'070fc4540999265f389ee9c08ae21c5a32057e09','bert':'d9e6b87ce1b881978490d68bfc00021e3b48127a'}
 for d,t in refs.items():assert git(d,'rev-parse','HEAD')==t and not git(d,'status','--porcelain','--untracked-files=no')
 src=load(old/'pretrained_manifest.json')
 for key,v in src['files'].items():assert hashfile(Path('private')/key)==v
 for key,v in src['author_scripts'].items():assert hashfile(Path('private/y_auth')/key)==v
 paths=['model.py','run.py','dataset.py','util.py','data/get_data.py']
 manifest={'source':refs,'base':'0e48138fde515acd6f1f42335b306ffaf9da007b','windows':git('repo','rev-parse','489c499'),'bundle_sha256':hashfile('backup/Y0fold1.bundle'),'pretrained':src,'author_code':{s:hashfile(Path('gnan')/s) for s in paths},'resume':{},'splits':[]}
 assert git('repo','bundle','list-heads','../backup/Y0fold1.bundle').split()[0]==manifest['windows']
 for i in range(10):
  f=Path(f'gnan/data/split/dataset_2_{i}.npz');z=np.load(f,allow_pickle=False)
  x=z['rxn'];y=z['yld']
  assert x.shape==(5760,7) and y.shape==(5760,) and y.min()==0 and y.max()==100
  assert [len(set(c)) for c in x.T]==[7,4,1,12,8,4,1]
  assert len(set(map(tuple,x[:4032,:2])))==len(set(map(tuple,x[:,:2])))==15
  assert len(set(map(tuple,x)))==5760
  w=Path(f'gnan/model/model_2_{i}_4032.pt')
  model=ck(w)
  assert np.isclose(y[:4032].mean(),model['y_mean']) and np.isclose(y[:4032].std(),model['y_std'])
  manifest['splits'].append(dict(id=i,input=hashfile(f),weights=hashfile(w),train=sha(x[:4032].tobytes()),test=sha(x[4032:].tobytes()),disjoint=True))
 for p in sorted(Path('private').glob('*_product_scaffold_*_0.pt')):
  if p.name[:2] not in ['Y1','Y0','N0']:continue
  o=ck(p);gn=p.name.startswith('N0')
  assert all(k in o for k in ['opt','cpu','cuda','np','random','hist','sch' if gn else 'lr','net' if gn else 'model'])
  manifest['resume'][p.name]=dict(sha256=hashfile(p),epochs=len(o['hist']),done=o['done'],pred=o['pred'] is not None,signature=o['sig' if gn else 'signature'],optimizer_steps=int(next(iter(o['opt']['state'].values()))['step']),scheduler=o['sch' if gn else 'lr']['last_epoch'])
  del o
 save('recovery_manifest.json',manifest)
 save('leakage_checks.json',dict(author_train=4032,test=1728,unique_reactions=5760,split_count=10,fit_only_normalization=True,suzuki1='No Suzuki1 validation or test response used to train or tune HTE. Historical frozen checkpoints inventoried only.'))
 print('ok',len(manifest['resume']),flush=True)
if __name__=='__main__':start()
