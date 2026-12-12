"""Memory equivalent of the author's NNConv(sum, edge_func=Linear). See memory_check.json.
Reassociate sum over source features with linear combination of edge channels, including intercept.
Use original gn.fit and unchanged resume signatures. Do not use for other convolutions."""
import gn as g
from data import *
from dgl.nn.pytorch import NNConv
import torch
from torch import nn
from types import MethodType
def lowmem(self,graph,x,e):
 assert self.res_fc is None and isinstance(self.edge_func,nn.Linear)
 src,dst=graph.edges(order='eid')
 # Each edge-feature channel, including affine bias, weights the source atom vector.
 w=self.edge_func
 phi=torch.cat([e,torch.ones_like(e[:,:1])],1)
 coeff=torch.cat([w.weight.T,w.bias[None]],0).reshape(-1,x.shape[1])
 msg=phi[:,:,None]*x[src,None,:]
 accum=msg.new_zeros(len(x),msg.size(1),msg.size(2)).index_add_(0,dst,msg)
 return accum.flatten(1)@coeff+self.bias
def check():
 torch.manual_seed(524)
 model=g.reactionMPNN(49,10,4).cuda()
 orig=NNConv.forward
 idx=plans['product_scaffold_1'][4][0][0][:16]
 batch=g.inputs(idx)
 target=torch.linspace(-1,1,len(idx),device='cuda')
 def trial(func):
  NNConv.forward=func
  torch.manual_seed(524);model.zero_grad(set_to_none=True)
  out=model.predict(g.forward(model,batch,len(idx)))
  loss=g.lossfn(out,target)
  loss.backward()
  return out.detach(),loss.detach(),torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
 try:
  a,b,c=trial(orig);d,e,f=trial(lowmem)
  err=dict(max_output=float(abs(a-d).max()),loss_abs=float(abs(b-e)),gradient_rel=float((c-f).norm()/c.norm()),device=torch.cuda.get_device_name(),formula='sum_j x_j (b + sum_k e_jk W_k) = (sum_j x_j)b + sum_k (sum_j e_jk x_j) W_k')
  print(err,flush=True)
  assert err['max_output']<1.e-4 and err['gradient_rel']<1.e-3
  save('memory_check.json',err)
 finally:NNConv.forward=orig
if __name__=='__main__':
 verify();g.graphs=g.cache();check()
 NNConv.forward=lowmem
 torch.cuda.empty_cache()
 for k in list(plans)[:int(sys.argv[1])]:
  es=[g.fit(k,j) for j in range(1,5)]
  g.fit(k,0,int(np.median(es)+.5))
