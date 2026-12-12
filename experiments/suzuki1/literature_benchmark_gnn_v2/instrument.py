"""Development-only engineering probes. Never fit or alter a checkpoint."""
from capacity import *
from score import ck,put
verify()
nc,tr,va,a,b=dataset('product_scaffold_1',1)
probes=[];groups=[]
for mode in ['M3','M4']:
 for d,epochs in [(32,16),(128,100)]:
  torch.manual_seed(524); model=original(d)[0](nc,mode)
  init={n:p.detach().clone() for n,p in model.named_parameters()}
  z=ck(D/f'capacity_1_{mode}_{d}_{epochs}.pt')
  assert z['done'] and np.array_equal(z['idx'],b)
  model.load_state_dict(z['net' if epochs==16 else 'state']);model.eval()
  ii,bt=tr[len(tr)//2];hidden=[];messages=[]
  def stats(m,args,out):
   gi=bt['gi'];mu=out.new_zeros(len(bt['den']),d).index_add_(0,gi,out)/bt['den']
   hidden.append(float((out-mu[gi]).square().mean().detach()))
  def scale(m,args):
   x=args[0].detach()
   messages.append([float(t.norm(dim=1).mean()) for t in [x[:,d:d+16],x[:,d+16:]]])
  hooks=[m.register_forward_hook(stats) for m in [model.atom,*model.layers]]
  hooks.extend(l.update.register_forward_pre_hook(scale) for l in model.layers)
  pr=model(bt);F.smooth_l1_loss(pr,torch.tensor(y[ii]/100,dtype=pr.dtype),beta=.1).backward()
  for h in hooks:h.remove()
  for name,m in model.named_children():
   grad=sum(float(p.grad.square().sum()) for p in m.parameters() if p.grad is not None)**.5
   diff=sum(float((p.detach()-init[name+'.'+n]).square().sum()) for n,p in m.named_parameters())**.5
   groups.append(dict(mode=mode,d=d,component=name,gradient=grad,weight_change=diff))
  out=np.zeros(len(y));shift=[];datt=[];zero=[];nr=[];nnodes=[];ns=[];bias=[]
  with torch.no_grad():
   t=time.perf_counter()
   for jj,bb in va:out[jj]=model(bb).numpy()*100
   runtime=time.perf_counter()-t
   mx=np.abs(out[b]-z['last' if epochs==16 else 'pred']).max()
   assert mx<.001
   if mode=='M4':
    for jj,bb in va:
     p,att=model(bb,True);r,ref=model(dict(bb,bias=torch.zeros_like(bb['bias'])),True)
     a1=bb['valid'].flatten().bool()
     shift.extend((p[a1]-r[a1]).abs().numpy()*100)
     q=bb['prod']&a1[:,None]
     datt.extend(((att-ref).abs().sum(-1).mean(1)/2)[q].numpy())
     zero.append(float((att*bb['pad'][:,None,None,:]).abs().max()))
     nr.extend((~bb['pad']).sum(1).numpy());nnodes.extend(bb['prod'].sum(1).numpy())
     ns.append(bb['s'].shape[1]);bias.extend((bb['bias'].masked_fill(bb['pad'][:,None,:],-torch.inf).amax(2)-bb['bias'].masked_fill(bb['pad'][:,None,:],torch.inf).amin(2))[q].numpy())
     assert torch.allclose(att.sum(-1),torch.ones_like(att.sum(-1)),atol=1e-5)
  met=dict(model=mode,d=d,epochs=epochs,n=len(b),validation_sd=y[b].std(),pred_sd=out[b].std(),near_limits=np.mean((out[b]<1)|(out[b]>99)),forward_s=runtime,restore_error=mx,**{'within_graph_var_'+str(i):v for i,v in enumerate(hidden)},bond_norm=np.mean(messages,0)[0],space_norm=np.mean(messages,0)[1])
  if mode=='M4':
   met.update(reactant_atoms_min=min(nr),product_atoms_min=min(nnodes),spatial_edges_per_reaction=sum(ns)/len(b),prior_nonconstant=np.mean(np.array(bias)>0),max_padding=max(zero),mean_attention_tv=np.mean(datt),affected_n=len(shift),mean_abs_shift_pp=np.mean(shift))
  probes.append(met)
put('engineering_probes',probes);put('component_probes',groups)
