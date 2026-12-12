from gn_lowmem import g,NNConv,lowmem
from gn import *
from torch import nn
import pandas as pd
sys.path.insert(0,str(H.parent/'code'))
from phase2_inputs import condition_matrices
def setup(net,a,b):
 global design
 ta,tb,_=condition_matrices(rows,a,b,True)
 data=np.vstack([ta.toarray(),tb.toarray()])
 ix=data.shape[1]-8
 missing=data[:,ix+2:ix+4].sum(1)>0
 temp=data[:,ix:ix+2]
 observed=temp[:len(a)][~missing[:len(a)]]
 temp[:]=(temp-observed.mean(0))/observed.std(0).clip(min=.01)
 temp[missing]=0
 assert np.isfinite(data).all()
 design=torch.full((len(rows),data.shape[1]),float('nan'),device='cuda')
 design[np.r_[a,b]]=torch.tensor(data,dtype=torch.float32,device='cuda')
 with torch.random.fork_rng():
  net.condition=nn.Sequential(nn.Linear(data.shape[1],32),nn.SiLU(),nn.Linear(32,1024,bias=False)).cuda()
  nn.init.zeros_(net.condition[-1].weight)
def shift(net,idx):
 x=forward(net,inputs(idx),len(idx))
 return torch.cat([x[:,:,:-4]+net.condition(design[idx])[:,None],x[:,:,-4:]],dim=-1)
@torch.no_grad()
def predict(net,ii,nmc,mu,sd):
 net.eval();net.predict.train()
 vv=[]
 for j in range(0,len(ii),128):
  idx=ii[j:j+128];x=shift(net,idx)
  pred=net.predict(x.unsqueeze(0).expand(nmc,-1,-1,-1))[...,0].sum(-1).mean(0)
  vv.extend((mu+sd*pred).clamp(0,100).cpu().tolist())
 return np.array(vv)
def parity(net):
 net.eval()
 i=[0,1,2,3]
 gs=[graph_batch([graphs[fields[j][k]] for j in i]) for k in range(5)]
 with torch.no_grad():
  a=net(gs[:4],torch.eye(4,device='cuda'),gs[4]); b=net.predict(forward(net,inputs(i),len(i)))
  d=float((a-b).abs().max());assert d<1e-4,d
 print('parity max',d,flush=True);return d
def fit(k,j,epochs=500):
 a,_,b,group,bank=plans[k]
 if j:a,b=bank[j-1]
 assert not set(group[a])&set(group[b])
 seed=524;random.seed(seed);torch.manual_seed(seed);np.random.seed(seed)
 net=reactionMPNN(49,10,4).cuda()
 setup(net,a,b)
 step=len(a)//128
 opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.05)
 lr=torch.optim.lr_scheduler
 sch=lr.SequentialLR(opt,[lr.LinearLR(opt,start_factor=.01,total_iters=10*step),lr.CosineAnnealingLR(opt,T_max=490*step,eta_min=1e-5)],[10*step])
 mu,sd=y[a].mean(),y[a].std()
 target=torch.tensor((y-mu)/sd,dtype=torch.float32,device='cuda')
 dest=D/('N2_'+k+'_'+str(j)+'.pt')
 sig=sha([digest(H/'protocol.json'),digest(__file__),digest(H/"n2_protocol.json"),digest(H/"gn.py"),digest(H/"gn_lowmem.py"),digest(H.parent/"code/phase2_inputs.py"),ids[a].tolist(),ids[b].tolist(),epochs])
 hist=[];best=1e9;ep=0;state=None
 delta=parity(net)
 assert j and k=="product_scaffold_1"
 if dest.exists():
  z=torch.load(dest,map_location='cpu',weights_only=False);assert z['sig']==sig
  if z['done']:return z['ep']
  for module,key in [(net,'net'),(opt,'opt'),(sch,'sch')]:module.load_state_dict(z[key])
  torch.set_rng_state(z['cpu']);torch.cuda.set_rng_state(z['cuda']);np.random.set_state(z['np']);random.setstate(z['random'])
  hist,best,ep,state=z['hist'],z['best'],z['ep'],z['best_state']
 for it in range(len(hist)+1,epochs+1):
  t=time.time();net.train();errors=[];norms=[]
  for idx in np.random.permutation(a)[:step*128].reshape(step,128):
   opt.zero_grad(set_to_none=True);out=net.predict(shift(net,idx))
   loss=lossfn(out,target[idx]);loss.backward()
   norms.append(torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True))
   opt.step();sch.step();errors.append((out[:,:,0].detach().sum(1)-target[idx]).abs().mean())
  train=float(torch.stack(errors).mean())*sd
  pred=predict(net,b,5,mu,sd) if j else None
  mae=float(abs(pred-y[b]).mean()) if j else None
  if not j or mae<best:
   best=mae;ep=it;state={n:p.detach().cpu().clone() for n,p in net.state_dict().items()}
  hist.append(dict(epoch=it,train=train,val=mae,norm=float(torch.stack(norms).mean()),seconds=time.time()-t))
  done=it==epochs or (j and it-ep>=15)
  if done:
   net.load_state_dict(state);pred=predict(net,b,30,mu,sd)
  tmp=dest.with_suffix('.tmp')
  torch.save(dict(sig=sig,net=net.state_dict(),opt=opt.state_dict(),sch=sch.state_dict(),hist=hist,best=best,ep=ep,best_state=state,cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),np=np.random.get_state(),random=random.getstate(),idx=b,pred=pred,done=bool(done),parity=delta,augment=None,stats=(mu,sd),n_params=sum(p.numel() for p in net.parameters())),tmp);tmp.replace(dest)
  if it==1 or it%5==0 or done:print(k,j,it,round(train,4),mae,round(time.time()-t,2),done,flush=True)
  if done:return ep
if __name__=='__main__':
 verify();k='product_scaffold_1';g.graphs=g.cache();NNConv.forward=lowmem
 table=[]
 for j in read(H/'n2_protocol.json')['banks']:
  fit(k,j)
  scores={}
  for code in ['N0','N2']:
   q=torch.load(D/f'{code}_{k}_{j}.pt',map_location='cpu',weights_only=False)
   assert q['done'] and np.array_equal(q['idx'],plans[k][4][j-1][1])
   scores[code]=np.mean(np.abs(q['pred']-y[q['idx']]))
  table.append(dict(model='N2',scope='first scaffold development',bank=j,**scores,gain=scores['N0']-scores['N2'],best_epoch=q['ep'],epochs=len(q['hist'])))
  pd.DataFrame(table).to_csv(H/'n2_development.csv',index=False)
