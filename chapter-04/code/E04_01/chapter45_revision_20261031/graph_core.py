"""Train-only selection and serializable role-graph prediction for Chapters 4/5."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(k,'1')
from pathlib import Path
import sys, json, time, hashlib, math
import numpy as np
import torch
from torch import nn
import dgl
from sklearn.model_selection import train_test_split, GroupShuffleSplit

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'chapter4_role_model_20261009'))
from data import load_dataset, official_split, group_arrays, metrics, SOURCE
from han_gin_from_scratch import reaction_graph_data, HanGIN
from role_graph_model import RoleGraphYieldModel, set_mc_dropout
from run_role_graph_inner import build_role_inputs
from model import centered_loss
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=True
DEVICE=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

class CompactRoleGraph(nn.Module):
    """Smaller shared GINE; remove the constant product; separate condition mean."""
    def __init__(self,n_molecules,condition_sizes,gated=True):
        super().__init__();self.gated=gated
        self.encoder=HanGIN(hidden=128,readout_dim=128,depth=3,dropout=.1)
        def projection():return nn.Sequential(nn.Linear(128,64),nn.LayerNorm(64),nn.ReLU())
        self.project_b=projection();self.project_l=projection();self.project_ctx=projection()
        self.condition_embeddings=nn.ModuleList([nn.Embedding(int(n),16,padding_idx=0) for n in condition_sizes])
        cd=16*len(condition_sizes)
        self.film_b=nn.Linear(cd,64);self.film_l=nn.Linear(cd,64)
        self.condition_head=nn.Sequential(nn.Linear(cd,64),nn.SiLU(),nn.Linear(64,1))
        self.predictor=nn.Sequential(nn.Linear(64*4+cd,128),nn.PReLU(),nn.Dropout(.15),
                                     nn.Linear(128,64),nn.PReLU(),nn.Dropout(.1),nn.Linear(64,2))
    def forward(self,graph,incidence,product_ids,bids,lids,conditions,rows):
        z=self.encoder(graph)
        b=self.project_b(z[bids[rows]]);l=self.project_l(z[lids[rows]])
        ctx=self.project_ctx(incidence[rows]@z-z[bids[rows]]-z[lids[rows]])
        cond=torch.cat([e(conditions[rows,j]) for j,e in enumerate(self.condition_embeddings)],-1)
        if self.gated:
            b=b*(1+.25*torch.tanh(self.film_b(cond)))
            l=l*(1+.25*torch.tanh(self.film_l(cond)))
        out=self.predictor(torch.cat([b,l,b*l,ctx,cond],-1))
        return out[:,0]+self.condition_head(cond).squeeze(-1),out[:,1]

def build_model(name,nmol,sizes):
    if name=='original':return RoleGraphYieldModel(nmol,sizes)
    if name in ('compact','no_aux','no_gate'):
        return CompactRoleGraph(nmol,sizes,gated=name!='no_gate')
    raise ValueError(name)

class Bundle:
    def __init__(self):
        self.data=load_dataset();graphs,inc,pids,rxns=reaction_graph_data(self.data,SOURCE)
        bids,lids,_,_=build_role_inputs(self.data,rxns,len(graphs))
        self.nmol=len(graphs);self.graph=dgl.batch(graphs).to(DEVICE)
        self.inc=torch.tensor(inc,device=DEVICE);self.pids=torch.tensor(pids,device=DEVICE)
        self.bids=torch.tensor(bids,device=DEVICE);self.lids=torch.tensor(lids,device=DEVICE)
        self.y=torch.tensor(self.data['y'],device=DEVICE)
        self.values=self.data['cond'][self.data['c']].astype(str)
        self.hashes=self.data['source_hashes']
    def vocab(self,fit,vocab=None):
        if vocab is None:
            vocab=[{x:i+1 for i,x in enumerate(sorted(set(self.values[fit,j])))} for j in range(self.values.shape[1])]
        ids=np.column_stack([[v.get(x,0) for x in self.values[:,j]] for j,v in enumerate(vocab)])
        return torch.tensor(ids,dtype=torch.long,device=DEVICE),[len(v)+1 for v in vocab],vocab
    def call(self,model,cond,rows):
        return model(self.graph,self.inc,self.pids,self.bids,self.lids,cond,rows)

def predict(bundle,model,cond,rows,mean,std,passes=30,seed=1701):
    rows=torch.tensor(rows,dtype=torch.long,device=DEVICE)
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    if passes>1:set_mc_dropout(model)
    else:model.eval()
    with torch.no_grad():
        p=torch.stack([bundle.call(model,cond,rows)[0] for _ in range(passes)]).mean(0)
    model.eval()
    return p.cpu().numpy().astype(float)*std+mean

def fit(bundle,fit_rows,name,seed,path,val_rows=None,epochs=None,max_epochs=900,train_guard=False):
    """No outer labels used. All fit rows are updated in every full-batch step."""
    path=Path(path)
    if path.exists():
        cp=torch.load(path,map_location='cpu',weights_only=False)
        assert cp['model_name']==name and cp['seed']==seed
        assert cp['fit_rows']==list(map(int,fit_rows))
        cond,sizes,_=bundle.vocab(fit_rows,cp['vocab'])
        m=build_model(name,bundle.nmol,sizes).to(DEVICE);m.load_state_dict(cp['state'])
        return m,cond,cp
    fit_rows=np.asarray(fit_rows);rows=torch.tensor(fit_rows,dtype=torch.long,device=DEVICE)
    assert val_rows is None or not(set(fit_rows)&set(val_rows))
    torch.manual_seed(seed);np.random.seed(seed);torch.cuda.manual_seed_all(seed)
    cond,sizes,vocab=bundle.vocab(fit_rows)
    m=build_model(name,bundle.nmol,sizes).to(DEVICE)
    mean=float(bundle.data['y'][fit_rows].mean());std=max(float(bundle.data['y'][fit_rows].std()),1e-6)
    labels=(bundle.y[rows]-mean)/std
    groups=[torch.tensor(group_arrays(bundle.data,fit_rows,r),dtype=torch.long,device=DEVICE) for r in ('b','l')]
    opt=torch.optim.Adam(m.parameters(),lr=.0008,weight_decay=1e-5)
    total=epochs if epochs is not None else max_epochs
    # Same fixed learning-rate rule for every candidate; stopping uses inner/public validation only.
    sched=torch.optim.lr_scheduler.MultiStepLR(opt,milestones=[600,800],gamma=.3)
    best=float('inf');best_state=None;best_epoch=0;stale=0;history=[];start=time.perf_counter()
    for epoch in range(1,total+1):
        m.train();mu,lv=bundle.call(m,cond,rows);e=mu-labels
        loss=.9*e.square().mean()+.1*(e.square()*torch.exp(-lv.clamp(-6,4))+lv.clamp(-6,4)).mean()
        aux=0 if name=='no_aux' else .05*min(1.,max(0.,(epoch-60)/120))
        if aux:loss=loss+aux*sum(centered_loss(e,g) for g in groups)
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();sched.step()
        if val_rows is not None and (epoch%20==0 or epoch==total):
            p=predict(bundle,m,cond,val_rows,mean,std,passes=1)
            score=metrics(bundle.data['y'][val_rows],p)['mae']
            history.append(dict(epoch=epoch,val_mae=score))
            if score<best-1e-4:
                best=score;best_epoch=epoch;stale=0
                best_state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
            else:stale+=1
            if stale>=12:break
        elif train_guard and (epoch%20==0 or epoch==total):
            # Preserve the training RNG trajectory: evaluation is deterministic
            # and does not call predict(), which resets the MC random seed.
            m.eval()
            with torch.no_grad():
                training_mse=float((bundle.call(m,cond,rows)[0]-labels).square().mean().item())
            history.append(dict(epoch=epoch,training_mse=training_mse))
            if training_mse<best:
                best=training_mse;best_epoch=epoch
                best_state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
    if val_rows is not None:m.load_state_dict(best_state)
    elif train_guard:m.load_state_dict(best_state)
    else:best_epoch=total;best_state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
    cp=dict(state=best_state,model_name=name,seed=seed,epochs=best_epoch,fit_rows=list(map(int,fit_rows)),
            validation_rows=list(map(int,val_rows)) if val_rows is not None else [],
            mean=mean,std=std,vocab=vocab,parameters=sum(p.numel() for p in m.parameters()),
            seconds=time.perf_counter()-start,history=history,source_hashes=bundle.hashes,
            training_budget=total,train_guard=train_guard,guard_criterion='deterministic training MSE' if train_guard else None,
            target='UV area fraction; report errors in percentage points',all_fit_rows_updated=True)
    path.parent.mkdir(parents=True,exist_ok=True);torch.save(cp,path)
    dump(path.with_suffix('.json'),{k:v for k,v in cp.items() if k!='state'})
    return m,cond,cp

def inner_split(data,train,seed,role=None):
    train=np.asarray(train)
    if role:
        a,b=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed).split(train,groups=data[role][train]))
        return train[a],train[b]
    return train_test_split(train,test_size=.2,random_state=seed)
