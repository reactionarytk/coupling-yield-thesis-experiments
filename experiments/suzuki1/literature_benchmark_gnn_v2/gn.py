"""Author GNAN with equivalent disjoint batches. No alterations to the component scorer."""
from data import *
import torch,dgl,random,time,io,contextlib
from functools import lru_cache
import torch.nn.functional as F
torch.set_num_threads(1)
sys.path.insert(0,str(Path('author_gnan').resolve()))
from model import reactionMPNN
from importlib.util import spec_from_file_location,module_from_spec
s=spec_from_file_location('feats','author_gnan/data/get_data.py');feat=module_from_spec(s);s.loader.exec_module(feat)
def cache():
 gnverify()
 out=D/'graph.pkl'
 if not out.exists():
  with contextlib.redirect_stdout(io.StringIO()):
   g={m:feat.smi_to_graph(m) for m in sorted({v for f in fields for v in f})}
  pickle.dump(g,open(out.with_suffix('.tmp'),'wb'));out.with_suffix('.tmp').replace(out)
 return pickle.load(open(out,'rb'))
def graph_batch(gs):
 sz=np.array([t['n_node'] for t in gs]);off=sz.cumsum()-sz
 ne=np.array([len(t['src']) for t in gs]);off=np.repeat(off,ne)
 ij=[torch.from_numpy(np.concatenate([g[k] for g in gs]).astype('int64')+off) for k in ['src','dst']]
 g=dgl.graph(tuple(ij),num_nodes=int(sz.sum()));g.set_batch_num_nodes(torch.from_numpy(sz));g.set_batch_num_edges(torch.from_numpy(ne))
 for name,k in [('node_feats','ndata'),('edge_feats','edata')]:(g.ndata if k=='ndata' else g.edata)[name]=torch.from_numpy(np.concatenate([t[k] for t in gs])).float()
 return g.to('cuda')
def inputs(ii):return graph_batch([graphs[m] for i in ii for m in fields[i]])
def forward(net,g,n):
 h=net.mpnn(g).reshape(n,5,-1)
 r=h[:,:4];c=net.embed(torch.cat([r.mean(1),h[:,4]],1))
 return torch.cat([r-c[:,None],torch.eye(4,device='cuda').expand(n,-1,-1)],2)
def lossfn(out,t):
 a=out[:,:,0];e=(a.sum(1)-t).square();l=(out[:,:,1].exp().sum(1)+1e-10).log()
 return .9*e.mean()+.1*(e*(-l).exp()+l).mean()+a.mean(0).square().sum()+.01*torch.triu(torch.corrcoef(a.T),diagonal=1).square().sum()+.01*(t.square()*a.square().sum(1)/a.var(1,correction=0)).mean()
@torch.no_grad()
def predict(net,ii,nmc,mu,sd):
 net.eval();net.predict.train()
 vv=[]
 for j in range(0,len(ii),128):
  idx=ii[j:j+128];x=forward(net,inputs(idx),len(idx))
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
 step=len(a)//128
 opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.05)
 lr=torch.optim.lr_scheduler
 sch=lr.SequentialLR(opt,[lr.LinearLR(opt,start_factor=.01,total_iters=10*step),lr.CosineAnnealingLR(opt,T_max=490*step,eta_min=1e-5)],[10*step])
 mu,sd=y[a].mean(),y[a].std()
 target=torch.tensor((y-mu)/sd,dtype=torch.float32,device='cuda')
 dest=D/('N0_'+k+'_'+str(j)+'.pt')
 sig=sha([digest(H/'protocol.json'),digest(__file__),ids[a].tolist(),ids[b].tolist(),epochs])
 hist=[];best=1e9;ep=0;state=None
 delta=parity(net)
 if dest.exists():
  z=torch.load(dest,map_location='cpu',weights_only=False);assert z['sig']==sig
  if z['done']:return z['ep']
  for module,key in [(net,'net'),(opt,'opt'),(sch,'sch')]:module.load_state_dict(z[key])
  torch.set_rng_state(z['cpu']);torch.cuda.set_rng_state(z['cuda']);np.random.set_state(z['np']);random.setstate(z['random'])
  hist,best,ep,state=z['hist'],z['best'],z['ep'],z['best_state']
 for it in range(len(hist)+1,epochs+1):
  t=time.time();net.train();errors=[];norms=[]
  for idx in np.random.permutation(a)[:step*128].reshape(step,128):
   opt.zero_grad(set_to_none=True);out=net.predict(forward(net,inputs(idx),len(idx)))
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
 verify();graphs=cache();print('graphs',len(graphs))
 for k in list(plans)[:int(sys.argv[1])]:
  es=[fit(k,j) for j in range(1,5)]
  fit(k,0,int(np.median(es)+.5))
