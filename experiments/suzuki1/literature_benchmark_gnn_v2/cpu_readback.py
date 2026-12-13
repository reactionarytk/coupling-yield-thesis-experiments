"""Rebuild both models from trusted restored copies. Refuse unknown checkpoint bytes."""
from pathlib import Path
import os,sys,zipfile,io,hashlib
os.environ['YDEVICE']='cpu'
import yield_train as t
from score import *
from archive import filehash
def validate(tag,sub,drop):
 f=Path('backup/restore')/('LB2_'+tag+'_private.zip')
 expected=read(Path('backup')/f.with_suffix('.json').name)
 assert filehash(f)==expected['sha256']
 key='product_scaffold_1'
 item=f'private/{sub}/Y0_{key}_1.pt'
 with zipfile.ZipFile(f) as zz:
  content=zz.read(item)
  assert hashlib.sha256(content).hexdigest()==expected['members'][item]['sha256']
  obj=ck(io.BytesIO(content))
 del content
 if sub=='cpuN0':raise ValueError(sub)
 assert obj['augment']['dropout']==drop and obj['done']
 assert obj['opt']['state'] and obj['lr']['last_epoch']==1390 and len(obj['hist'])==10
 assert all(k in obj for k in ['cpu','random','np','best','signature','augment'])
 a,b=plans[key][4][0];assert np.array_equal(b,obj['idx'])
 assert obj['signature']==sha([digest(H/'yield_train.py'),digest(H/'yield_input.py'),obj['augment'],ids[a].tolist(),ids[b].tolist(),digest(t.B/'pytorch_model.bin')])
 t.config=obj['augment']
 net=t.init();net.load_state_dict(obj['model'],strict=True)
 _,_,val,ix,_,_=t.generate(key,1,'Y0')
 assert np.array_equal(ix,b)
 vec=t.infer(net,val,*obj['stats'])
 diff=float(np.max(abs(vec-obj['pred'])))
 print(sub,len(vec),diff,flush=True)
 assert diff<.001
 return dict(archive=f.name,n=len(vec),signature=obj['signature'],max_abs_difference=diff,optimizer_steps=obj['lr']['last_epoch'],checkpoint_sha256=expected['members'][item]['sha256'])
if __name__=='__main__':
 verify()
 q=[validate('DevCPU','Yprobe_cpu',.1),validate('CPUResult','Ycontrol_cpu',.7987)]
 save('cpu_readback.json',q)

