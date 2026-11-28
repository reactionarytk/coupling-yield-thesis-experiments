import math
import numpy as np
import torch
from torch import nn

class RoleModel(nn.Module):
    def __init__(self, prep, config):
        super().__init__()
        self.config=config
        d=config.get('dim',16); r=config.get('rank',4); h=config.get('hidden',64)
        self.eb=nn.Sequential(nn.Linear(prep['fb'].shape[1],d),nn.Tanh())
        self.el=nn.Sequential(nn.Linear(prep['fl'].shape[1],d),nn.Tanh())
        self.center_fp=bool(config.get('center_fp',False))
        if self.center_fp:
            self.ecb=nn.Sequential(nn.Linear(prep['fcb'].shape[1],d),nn.Tanh())
            self.ecl=nn.Sequential(nn.Linear(prep['fcl'].shape[1],d),nn.Tanh())
            self.gcb=nn.Linear(h,d);self.gcl=nn.Linear(h,d)
            nn.init.zeros_(self.gcb.weight);nn.init.constant_(self.gcb.bias,-2.)
            nn.init.zeros_(self.gcl.weight);nn.init.constant_(self.gcl.bias,-2.)
        qdim=prep.get('n_q_features',6)
        self.pb=nn.Linear(qdim,d,bias=False);self.pl=nn.Linear(qdim,d,bias=False)
        self.ec=nn.Sequential(nn.Linear(prep['cond'].shape[1],h),nn.SiLU(),nn.Linear(h,h),nn.SiLU())
        # Optional learned residual for each observed ligand/base/solvent triple.
        # The lookup is trained only from fitting rows; it is intended for
        # interpolation within the measured condition space, not new conditions.
        self.clookup=nn.Embedding(prep['cond'].shape[0],h) if config.get('condition_lookup',False) else None
        if self.clookup is not None:
            # Start as the original condition encoder and learn only a residual.
            nn.init.zeros_(self.clookup.weight)
        self.fc=nn.Linear(h,1)
        self.gb=nn.Linear(h,d);self.gl=nn.Linear(h,d)
        self.ab=nn.Linear(h,d);self.al=nn.Linear(h,d)
        self.u=nn.Linear(d,r,bias=False);self.v=nn.Linear(d,r,bias=False);self.gi=nn.Linear(h,r)
        self.pair_bias=nn.Embedding(prep['n_pairs'],1) if config.get('pair_bias',False) else None
        if self.pair_bias is not None: nn.init.zeros_(self.pair_bias.weight)
        self.condition_bias=nn.Embedding(prep['n_conditions'],1) if config.get('condition_bias',False) else None
        if self.condition_bias is not None: nn.init.zeros_(self.condition_bias.weight)
        # Low-rank residual for the complete pair-by-condition HTE matrix.
        # It is zero-centered across each axis and starts near zero so the
        # chemistry-conditioned role model remains the primary predictor.
        pc_rank=int(config.get('pair_condition_rank',0))
        self.pc_pair=nn.Embedding(prep['n_pairs'],pc_rank) if pc_rank else None
        self.pc_cond=nn.Embedding(prep['n_conditions'],pc_rank) if pc_rank else None
        self.pc_scale=nn.Parameter(torch.tensor(.1)) if pc_rank else None
        if pc_rank:
            nn.init.normal_(self.pc_pair.weight,std=.1)
            nn.init.normal_(self.pc_cond.weight,std=.1)
        self.scale=math.sqrt(d)
        for key in ['fb','fl','fcb','fcl','qb','ql','cond']:
            self.register_buffer(key,torch.tensor(prep[key],dtype=torch.float32))

    def forward(self,b,l,c,pair=None,cached=True):
        if cached:
            ub,ib=torch.unique(b,return_inverse=True)
            ul,il=torch.unique(l,return_inverse=True)
            uc,ic=torch.unique(c,return_inverse=True)
            sb=self.eb(self.fb[ub])[ib];sl=self.el(self.fl[ul])[il]
            if self.center_fp:
                cb=self.ecb(self.fcb[ub])[ib];cl=self.ecl(self.fcl[ul])[il]
            qb=self.pb(self.qb[ub])[ib];ql=self.pl(self.ql[ul])[il]
            hc=self.ec(self.cond[uc])[ic]
            if self.clookup is not None: hc=hc+self.clookup(uc)[ic]
        else:
            sb=self.eb(self.fb[b]);sl=self.el(self.fl[l])
            if self.center_fp:
                cb=self.ecb(self.fcb[b]);cl=self.ecl(self.fcl[l])
            qb=self.pb(self.qb[b]);ql=self.pl(self.ql[l]);hc=self.ec(self.cond[c])
            if self.clookup is not None: hc=hc+self.clookup(c)
        if self.config.get('gated',True):
            zb=sb+torch.sigmoid(self.gb(hc))*qb
            zl=sl+torch.sigmoid(self.gl(hc))*ql
        else: zb=sb+qb;zl=sl+ql
        if self.center_fp:
            zb=zb+torch.sigmoid(self.gcb(hc))*cb
            zl=zl+torch.sigmoid(self.gcl(hc))*cl
        pred=self.fc(hc).squeeze(1)+(self.ab(hc)*zb).sum(1)/self.scale+(self.al(hc)*zl).sum(1)/self.scale
        pred=pred+(self.u(zb)*self.v(zl)*self.gi(hc)).sum(1)/math.sqrt(self.config.get('rank',4))
        if self.pair_bias is not None and pair is not None:
            pred=pred+self.pair_bias(pair).squeeze(1)-self.pair_bias.weight.mean()
        if self.condition_bias is not None:
            pred=pred+self.condition_bias(c).squeeze(1)-self.condition_bias.weight.mean()
        if self.pc_pair is not None and pair is not None:
            ep=self.pc_pair(pair)-self.pc_pair.weight.mean(0)
            ec=self.pc_cond(c)-self.pc_cond.weight.mean(0)
            pred=pred+self.pc_scale*(ep*ec).sum(1)/math.sqrt(ep.shape[1])
        return pred

class PlainMLP(nn.Module):
    def __init__(self,prep,config):
        super().__init__()
        for key in ['fb','fl','qb','ql','cond']:
            self.register_buffer(key,torch.tensor(prep[key],dtype=torch.float32))
        n=prep['fb'].shape[1]+prep['fl'].shape[1]+2*prep.get('n_q_features',6)+prep['cond'].shape[1]
        h=config.get('hidden',64)
        self.net=nn.Sequential(nn.Linear(n,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU(),nn.Linear(h,1))
    def forward(self,b,l,c,pair=None,cached=True):
        return self.net(torch.cat([self.fb[b],self.fl[l],self.qb[b],self.ql[l],self.cond[c]],1)).squeeze(1)

def centered_loss(error,groups):
    n=int(groups.max().item())+1
    counts=torch.bincount(groups,minlength=n).to(error.dtype)
    sums=torch.zeros(n,device=error.device,dtype=error.dtype).scatter_add(0,groups,error)
    means=sums/counts.clamp_min(1)
    squared=torch.zeros_like(sums).scatter_add(0,groups,(error-means[groups])**2)
    valid=counts>1
    if not valid.any():return error.sum()*0
    return (2*squared[valid]/(counts[valid]-1)).mean()

def weight_at(epoch,epochs,weight):
    return weight*min(1.,max(0.,(epoch/epochs-.1)/.2))
