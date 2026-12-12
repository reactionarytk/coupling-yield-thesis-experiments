"""P4/P5 development. Main and control have identical parameter counts."""
from capacity import *
C=read(H/'small_config.json')
def block(dim,out):return nn.Sequential(nn.Linear(dim,out),nn.LayerNorm(out),nn.SiLU(),nn.Dropout(.12))
class GINE(nn.Module):
 def __init__(self,d):
  super().__init__()
  self.eps=nn.Parameter(torch.zeros(1))
  self.update=nn.Sequential(nn.Linear(d,d),nn.SiLU(),nn.Linear(d,d))
  self.norm=nn.LayerNorm(d)
 def forward(self,h,edge,w):
  i,j=edge
  a=h.new_zeros(h.shape).index_add_(0,i,F.relu(h[j]+w))
  return self.norm(h+self.update((1+self.eps)*h+a))
class Joint(nn.Module):
 def __init__(self,nc,mode):
  super().__init__()
  d=C['width'];size=64
  self.condition=block(nc,64)
  self.graph=mode!='F2'
  self.fp=mode.startswith('F')
  self.att=mode in ['G1','F5']
  self.ff=mode.endswith('FFN')
  if self.fp:
   self.struct=nn.Sequential(block(3072,256),block(256,d));size+=d
  if self.graph:
   self.node=nn.Linear(24,d);self.edge=nn.Linear(7,d)
   self.layers=nn.ModuleList(GINE(d) for _ in range(3));size+=3*d
   if self.att or self.ff:self.norm=nn.LayerNorm(d)
   if self.att:self.cross=nn.MultiheadAttention(d,4,batch_first=True)
   if self.ff:
    self.transform=nn.Sequential(nn.Linear(d,2*d),nn.SiLU(),nn.Linear(2*d,d))
    self.gain=nn.Parameter(torch.ones(d))
  self.head=nn.Sequential(block(size,128),nn.Linear(128,1))
 def forward(self,b):
  n=len(b['cond']);out=[self.condition(b['cond'])]
  if self.fp:out.append(self.struct(b['fp']))
  if self.graph:
   h=self.node(b['x']);w=self.edge(b['bond'])
   for layer in self.layers:h=layer(h,b['e'],w)
   mol=h.new_zeros(3*n,h.size(1)).index_add_(0,b['gi'],h)/b['den']
   prod=mol[2::3]
   if self.att or self.ff:
    p=h[b['q']]
    if self.att:
     r=h[b['k']];u=self.cross(p,r,r,key_padding_mask=b['pad'],need_weights=False)[0]
    else:u=self.transform(p)*self.gain
    mask=b['prod'][:,:,None]
    prod=(self.norm(p+u)*mask).sum(1)/mask.sum(1)
   out.extend([mol[0::3],mol[1::3],prod])
  return torch.sigmoid(self.head(torch.cat(out,1)).flatten())
def plain(ds):
 nc,tr,va,a,b=ds
 for ii,x in tr+va:
  for item in list(x):
   if item not in ['cond','x','e','bond','gi','den','q','k','prod','pad']:del x[item]
  x['x']=x['x'][:,:24].contiguous()
  x['bond']=x['bond'][:,:7].contiguous()
  x['fp']=torch.from_numpy(whole[ii].toarray()).float()
  assert torch.all(x['gi'][x['q']][x['prod']]%3==2)
  ar=torch.arange(len(ii))[:,None]
  for tag,m in [('q',x['prod']),('k',~x['pad'])]:
   assert torch.all((x['gi'][x[tag]]//3==ar)|~m)
 return ds
def fit_small(ds,mode,j):
 nc,tr,va,a,b=ds;seed=C['seed']
 torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
 model=Joint(nc,mode)
 opt=torch.optim.AdamW(model.parameters(),lr=C['lr'],weight_decay=C['adamw_decay'],foreach=True)
 sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,C['epochs'])
 dest=D/f'small_{j}_{mode}.pt'
 sig=sha([ids[a].tolist(),ids[b].tolist(),C,mode,digest(__file__),digest(H/'capacity.py')])
 hist=[];ep=0;best=1e9;pred=None;state=None
 if dest.exists():
  q=torch.load(dest,weights_only=False,map_location='cpu');assert q['sig']==sig
  if q['done']:return
  for m,k in [(model,'net'),(opt,'opt'),(sch,'sch')]:m.load_state_dict(q[k])
  torch.set_rng_state(q['rng']);hist,ep,best,pred,state=(q[k] for k in ['hist','ep','best','pred','state'])
 target=torch.tensor(y/100,dtype=torch.float32)
 for it in range(len(hist)+1,C['epochs']+1):
  start=time.time();model.train();total=0;norm=[]
  for k in torch.randperm(len(tr)):
   ii,x=tr[k];opt.zero_grad(set_to_none=True);p=model(x)
   loss=F.smooth_l1_loss(p,target[ii],beta=.1);loss.backward()
   norm.append(float(nn.utils.clip_grad_norm_(model.parameters(),2,error_if_nonfinite=True)))
   opt.step();total+=float(abs(p.detach()-target[ii]).sum())*100
  sch.step();model.eval();out=np.zeros(len(y))
  with torch.no_grad():
   for ii,x in va:out[ii]=model(x).numpy()*100
  score=float(abs(out[b]-y[b]).mean())
  if score<best:
   ep=it;best=score;pred=out[b];state={k:v.detach().clone() for k,v in model.state_dict().items()}
  done=it==C['epochs'] or it-ep>=C['patience']
  hist.append(dict(epoch=it,train=total/len(a),val=score,seconds=time.time()-start,norm=max(norm)))
  tmp=dest.with_suffix('.tmp')
  torch.save(dict(sig=sig,idx=b,hist=hist,best=best,ep=ep,pred=pred,net=model.state_dict(),opt=opt.state_dict(),sch=sch.state_dict(),state=state,rng=torch.get_rng_state(),done=done,n_params=sum(p.numel() for p in model.parameters())),tmp);tmp.replace(dest)
  if it%5==0 or it==1 or done:print(j,mode,it,score,best,ep,done,flush=True)
  if done:return
if __name__=='__main__':
 verify()
 for j in range(1,int(sys.argv[1])+1):
  ds=plain(dataset('product_scaffold_1',j))
  for m in ['F2','G0','G1','G-FFN','F4','F5','F-FFN']:fit_small(ds,m,j)
  del ds
