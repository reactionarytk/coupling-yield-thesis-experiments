"""Public Perera only. Use the verified author's graph tensors, model and evaluation.
Shared encoder has no batch norm/dropout. Evaluate each distinct molecule once per optimizer step.
"""
from audit import *
import time,inspect,types,io
import pandas as pd
sys.path.insert(0,str(Path('gnan').resolve()))
import model as M,dgl
from dataset import GraphDataset
from util import collate_reaction_graphs
from sklearn.metrics import r2_score
torch.set_num_threads(1)
root=Path('gnan')
man=load(H/'recovery_manifest.json')
for s,h in man['author_code'].items():assert hashfile(root/s)==h
def seed(i=524):
 torch.manual_seed(i);random.seed(i);np.random.seed(i)
def prepare(j):
 global graph,lookup,y,mu,sd,split,glist
 split=man['splits'][j]
 f=root/f'data/split/dataset_2_{j}.npz'
 assert hashfile(f)==split['input']
 z=np.load(f);y=z['yld'];mu=y[:4032].mean();sd=y[:4032].std()
 r=z['rxn'];cols=[i for i in range(6) if len(set(r[:,i]))>1]
 assert cols==[0,1,3,4,5]
 db=np.load(root/f'data/molgraph_dataset_2_{j}.npz',allow_pickle=True)
 assert np.allclose(y,db['yld'])
 rm=db['rmol'];pm=db['pmol']
 unique={};glist=[];rows=[]
 for i,line in enumerate(r):
  ids=[]
  for k in cols+[6]:
   s=line[k]
   if s not in unique:
    unique[s]=len(glist)
    g=pm[i] if k==6 else rm[i,k]
    glist.append(GraphDataset.to_graph(None,g))
   ids.append(unique[s])
  rows.append(ids)
 graph=dgl.batch(glist).to('cuda')
 lookup=torch.tensor(rows,dtype=torch.long,device='cuda')
def net():return M.reactionMPNN(49,10,5).cuda()
def mapped(self,indices,identity,prod=None):
 emb=self.mpnn(graph)[indices]
 a=emb[:,:5];c=self.embed(torch.cat([a.mean(1),emb[:,5]],1))
 x=torch.cat([a-c[:,None],identity.expand(len(a),-1,-1)],2)
 return self.predict(x.transpose(0,1).contiguous()).permute(1,0,2)
def parity(nn):
 count=12
 gs=[dgl.batch([glist[int(k)] for k in col]).to('cuda') for col in lookup[:count].cpu().T]
 eye=torch.eye(5,device='cuda')
 def test(fn):
  seed();nn.train();nn.zero_grad(set_to_none=True)
  v=fn()
  v.square().mean().backward()
  return v.detach(),torch.cat([p.grad.flatten() for p in nn.parameters()])
 a,b=test(lambda:nn(gs[:5],eye,gs[5]))
 x,z=test(lambda:mapped(nn,lookup[:count],eye))
 d=float((x-a).abs().max());g=float((z-b).norm()/b.norm())
 point=float((x[:,:,0].sum(1)-a[:,:,0].sum(1)).abs().max())*sd; print('parity',d,g,point,flush=True); assert d<.005 and g<.001 and point<.01,(d,g,point)
 return dict(max_abs=d,grad_rel=g,point_pp=point)
def stats(j,arm,pred):
 t=y[4032:];v=np.clip(pred,0,100);assert v.shape==t.shape and np.isfinite(v).all()
 e=v-t
 return dict(split=j,model=arm,n=len(t),MAE=np.abs(e).mean(),RMSE=np.sqrt(np.mean(e**2)),R2=r2_score(t,v),Bias=e.mean(),pred_sd=v.std(),target_sd=t.std())
@torch.no_grad()
def infer(nn,j,arm):
 nn.eval();M.MC_dropout(nn)
 h=nn.mpnn(graph)
 old=nn.mpnn.forward
 nn.mpnn.forward=lambda _:h
 nn.forward=types.MethodType(mapped,nn)
 class Batches:
  def __iter__(self):
   for i in range(4032,5760,128):
    sub=lookup[i:i+128]
    yield (*sub[:,:5].T,sub[:,5],None)
 def cached(self,rmols,eye,prod):
  return mapped(self,torch.stack([*rmols,prod],1),eye)
 nn.forward=types.MethodType(cached,nn)
 pred,_,_=M.inference(nn,torch.device('cuda'),Batches(),mu,sd,30)
 nn.mpnn.forward=old;nn.forward=types.MethodType(mapped,nn)
 f=D/f'{arm}_{j}.npz'
 np.savez_compressed(f,pred=pred,idx=np.arange(4032,5760),data_sha=split['input'])
 assert np.array_equal(np.load(f)['pred'],pred)
 return stats(j,arm,pred)
def replay():
 data=[];meta=[]
 for j in range(10):
  prepare(j);seed()
  f=root/f'model/model_2_{j}_4032.pt';assert hashfile(f)==split['weights']
  o=ck(f);nn=net();nn.load_state_dict(o['net'],strict=True)
  p=parity(nn);meta.append(dict(split=j,**p));seed()
  r=infer(nn,j,'GNAN_author_weights');print(j,r['MAE'],p,flush=True)
  data.append(r)
  cols=pd.read_csv(root/f'result/output_2_{j}_4032.csv',header=None)
  assert np.allclose(cols.iloc[:,-1].values,y)
  data.append(stats(j,'GNAN_published_contributions',cols.iloc[4032:,-2].to_numpy()))
 pd.DataFrame(data).to_csv(H/'perera_reproduction_metrics.csv',index=False)
 save('encoder_parity.json',meta)
 print(pd.DataFrame(data).groupby('model')[['MAE','RMSE','R2']].agg(['mean',lambda x:x.std(ddof=0)]).to_string())
if __name__=='__main__':replay()

