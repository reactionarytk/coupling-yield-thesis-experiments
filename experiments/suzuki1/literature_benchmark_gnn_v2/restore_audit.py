from data import *
import tarfile,zipfile
reg=read(H.parent/'rsgt_yield_v1/recovery_manifest.json')
checks={}
for arc in reg['archives']:
 f=D/arc['archive']
 if not f.exists():continue
 assert digest(f)==arc['sha256']
 with tarfile.open(f) as z:
  assert len(z.getmembers())-1==arc['members']
  for m in z.getmembers()[1:]:
   assert m.isfile() and m.name.startswith('private/rsgt/') and '..' not in m.name
   if '/xyz/' in m.name: continue
   dest=Path(m.name);dest.parent.mkdir(exist_ok=True,parents=True)
   b=z.extractfile(m).read()
   if not dest.exists():dest.write_bytes(b)
   assert digest(dest)==sha(b)
 checks[f.name]=arc
save('recovery_manifest.json',dict(original=checks,RSAY='RSAY/p0/input.pkl + p5; see ../rsay_v1/recovery.json',reference='private/rsgt',checkpoint='private/N0_* and private/Y* outside repository, see separate backup receipts'))
wheel=next(D.glob('rxnfp*.whl'))
with zipfile.ZipFile(wheel) as w:
 wfiles=[n for n in w.namelist() if 'bert_pretrained/' in n or n.endswith('tokenization.py')]
 for n in wfiles: assert sha(w.read(n))==digest(D/n)
save('pretrained_manifest.json',dict(wheel=wheel.name,source='https://pypi.org/project/rxnfp/0.1.0/',package_license='MIT per metadata; no separate redistribution of weights',overlap='unknown',sha256=digest(wheel),files={n:digest(D/n) for n in wfiles},author_scripts={n.name:digest(n) for n in (D/'y_auth').iterdir()}))
import torch
f=next((D/'rsgt/runs/seed524').glob('*.pt'))
print(list(torch.load(f,weights_only=False,map_location='cpu')))
print(type(pickle.load(open(D/'rsgt/tensors.pkl','rb'))))
