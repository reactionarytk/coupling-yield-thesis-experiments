"""Controlled width/epoch replay from pinned source. CPU to avoid pressure on the two literature runs."""
from data import *
import torch,torch.nn as nn,time,types,random,math
import torch.nn.functional as F
from sklearn.metrics import r2_score
R=H.parent/'rsgt_yield_v1'
for f in [H.parents[2]/'scripts',H.parent/'rsay_v1',H.parent/'code',H.parent/'role_site_feature_selection']:sys.path.insert(0,str(f))
from phase2_inputs import condition_matrices
torch.set_num_threads(2)
def original(d):
 code=(R/'network.py').read_text(encoding='utf8')
 code=code.replace('from tensors import *','import numpy as np').replace("CONFIG=json.loads(Path('model_config.yaml').read_text())","CONFIG={}")
 for a,b in [('d=32','d='+str(d)),('block(128 if self.simple else 192','block(3*d+32 if self.simple else 5*d+32'),('4,8).transpose','4,'+str(d//4)+').transpose'),('/(8**.5)','/('+str(d//4)+'**.5)')]:
  assert a in code;code=code.replace(a,b)
 scope={};exec(compile(code,'network_width','exec'),scope)
 return scope['Net'],scope['pack']
def dataset(k,j):
 a,c,b,g,bank=plans[k];a,b=bank[j-1]
 flags=load(f'p0/roles/{k}-{j}.pkl');assert flags[:2]==(sha(ids[a].tolist()),sha(ids[b].tolist()))
 tr,te,_=condition_matrices(rows,a,b,True)
 x=np.vstack((tr.toarray(),te.toarray()))
 s=tr.shape[1]-8;t=x[:,s:s+2];u=t[:len(a)][x[:len(a),s+2:s+4].sum(1)==0]
 t[:]=(t-u.mean(0))/u.std(0).clip(min=.01);t[x[:,s+2:s+4].sum(1)>0]=0
 tensors=pickle.load(open(D/'rsgt/tensors.pkl','rb'))
 print('verified',sum(int(z[10][-1]) for z in tensors),len(tensors))
 _,pack=original(32)
 def batch(iii,xx):
  perm=np.argsort([tensors[t][0].sum() for t in iii],kind='stable')
  batches=[]
  for h in range(0,len(iii),64):
   loc=perm[h:h+64];ii=iii[loc]
   bt=pack([tensors[t] for t in ii],xx[loc],flags[2][ii])
   batches.append((ii,bt))
  return batches
 return x.shape[1],batch(a,x[:len(a)]),batch(b,x[len(a):]),a,b
def run(ds,mode,d,epochs,j):
 nc,tr,va,a,b=ds
 torch.manual_seed(524);np.random.seed(524);random.seed(524)
 model=original(d)[0](nc,mode)
 opt=torch.optim.AdamW(model.parameters(),lr=.001,foreach=True)
 sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
 f=D/f'capacity_{j}_{mode}_{d}_{epochs}.pt'
 sign=sha([ids[a].tolist(),ids[b].tolist(),digest(__file__),digest(R/'network.py'),mode,d,epochs])
 hist=[];best=1e9;ep=0;state=None;pred=None
 if f.exists():
  z=torch.load(f,map_location='cpu',weights_only=False);assert z['signature']==sign
  if z['done']:return
  for m,k in [(model,'net'),(opt,'opt'),(sch,'sch')]:m.load_state_dict(z[k])
  torch.set_rng_state(z['rng']);hist,best,ep,state,pred=[z[k] for k in ['hist','best','ep','state','pred']]
 target=torch.tensor(y/100,dtype=torch.float32)
 for e in range(len(hist)+1,epochs+1):
  model.train();start=time.time();norm=[];total=0
  for h in torch.randperm(len(tr)):
   ii,bt=tr[h];opt.zero_grad(set_to_none=True);pr=model(bt)
   loss=F.smooth_l1_loss(pr,target[ii],beta=.1);loss.backward()
   norm.append(float(nn.utils.clip_grad_norm_(model.parameters(),2,error_if_nonfinite=True)))
   opt.step();total+=float((pr.detach()-target[ii]).abs().sum())*100
  sch.step();model.eval();out=np.zeros(len(y))
  with torch.no_grad():
   for ii,bt in va:out[ii]=model(bt).numpy()*100
  err=out[b]-y[b];val=float(abs(err).mean())
  if val<best:
   best=val;ep=e;state={k:p.detach().clone() for k,p in model.state_dict().items()};pred=out[b]
  hist.append(dict(epoch=e,train=total/len(a),val=val,rmse=np.mean(err**2)**.5,r2=r2_score(y[b],out[b]),norm=max(norm),prediction_sd=np.std(out[b]),seconds=time.time()-start))
  done=e==epochs or (epochs==100 and e-ep>=15)
  tmp=f.with_suffix('.tmp')
  torch.save(dict(net=model.state_dict(),opt=opt.state_dict(),sch=sch.state_dict(),rng=torch.get_rng_state(),hist=hist,best=best,ep=ep,state=state,idx=b,pred=pred,last=out[b],done=done,signature=sign,n_params=sum(p.numel() for p in model.parameters())),tmp);tmp.replace(f)
  if e%5==0 or done or e==1:print(mode,d,epochs,e,round(val,4),ep,round(time.time()-start,2),flush=True)
  if done:return
if __name__=='__main__':
 verify()
 for j in range(1,int(sys.argv[1])+1):
  ds=dataset('product_scaffold_1',j)
  for w,e in [(32,16),(128,16),(32,100),(128,100)]:
   for mode in ['M3','M4']:run(ds,mode,w,e,j)
