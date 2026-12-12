"""Optional independent development bank. Publish only complete checkpoints, without overwriting."""
import small as s,os,torch
from pathlib import Path
s.verify()
j=int(s.sys.argv[1]);assert 1<=j<=4
root=s.D
pending=root/f'bank{j}'
pending.mkdir(exist_ok=True)
ds=s.plain(s.dataset('product_scaffold_1',j))
s.D=pending
for mode in ['F2','G0','G1','G-FFN','F4','F5','F-FFN']:
 name=f'small_{j}_{mode}.pt'
 if (root/name).exists():continue
 s.fit_small(ds,mode,j)
 c=torch.load(pending/name,map_location='cpu',weights_only=False)
 assert c['done'] and c['sig']==s.sha([s.ids[ds[3]].tolist(),s.ids[ds[4]].tolist(),s.C,mode,s.digest(s.H/'small.py'),s.digest(s.H/'capacity.py')])
 try:
  if os.name=='nt':os.rename(pending/name,root/name)
  else:os.link(pending/name,root/name)
 except FileExistsError:print('primary worker already owns',name)
