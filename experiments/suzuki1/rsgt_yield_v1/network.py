"""Packed intramolecular message passing followed by batch-local product queries."""
from tensors import *
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(1)
CONFIG=json.loads(Path('model_config.yaml').read_text())
def pack(z,conds,flags):
    ls=np.stack([r[0] for r in z]);B=len(z)
    n=ls.sum(1);nr=ls[:,:2].sum(1);np_=ls[:,2]
    starts=np.cumsum(n)-n
    def cat(j):return np.concatenate([t[j] for t in z])
    def shift(j):return np.concatenate([t[j]+u for t,u in zip(z,starts)])
    x=cat(1);e=shift(2);b=cat(3);s=shift(4);rbf=cat(5)
    gi=np.repeat(np.arange(3*B),ls.ravel())
    ri=gi//3
    center=np.stack([t[8] for t in z])+starts[:,None]
    prior=cat(6)
    valid=(flags[:,2]&np.array([bool(t[10][-1]) for t in z]))
    swap=flags[:,1]&flags[:,0]
    prior[:,:7]*=valid[ri,None]
    sub=gi%3!=2
    prior[sub,1:3]=np.eye(2)[gi[sub]%3]
    ix=swap[ri]
    prior[ix,1:3]=prior[ix,1:3][:,::-1]
    mark=cat(7)*valid[ri[e[:,0]]]
    ed=np.stack([t[10] for t in z])*valid[:,None]
    fp=np.stack([t[9] for t in z])*valid[:,None,None]
    center[swap]=center[swap][:,[1,0,3,2]]
    fp[swap]=fp[swap][:,::-1]
    ed[swap,:2]=ed[swap,:2][:,::-1]
    order=np.arange(3*B).reshape(B,3)
    order[swap]=order[swap][:,[1,0,2]]
    ref=np.arange(max(nr))[None,:];qry=np.arange(max(np_))[None,:]
    k=(ref+starts[:,None]).clip(max=len(x)-1)
    q=(qry+(starts+nr)[:,None]).clip(max=len(x)-1)
    pad=ref>=nr[:,None]
    bias=np.zeros((B,max(np_),max(nr)),'f')
    for i,r in enumerate(z):
        if valid[i]:bias[i,:np_[i],:nr[i]]=r[11]
    assert (~pad).any(1).all()
    deg=np.bincount(s[:,0],minlength=len(x)).clip(min=1)
    d=dict(x=x,e=np.concatenate((e,e[:,::-1])).T.copy(),bond=np.tile(np.column_stack([b,mark]),(2,1)),
           s=s.T.copy(),rbf=rbf,inv=(1/deg[:,None]).astype('f'),gi=gi,prior=prior,center=center,
           edit=ed,local=fp,k=k,q=q,bias=bias,pad=pad,prod=qry<np_[:,None],order=order,
           cond=conds,den=ls.reshape(-1,1).astype('f'),valid=valid[:,None].astype('f'))
    return {key:torch.from_numpy(value) for key,value in d.items()}
def block(i,h,o):
    return nn.Sequential(nn.Linear(i,h),nn.LayerNorm(h),nn.SiLU(),nn.Dropout(.12),nn.Linear(h,o))
def scatter(x,ix,n):
    return x.new_zeros((n,x.size(1))).index_add_(0,ix,x)
class Layer(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.msg=nn.Linear(d,16)
        self.geo=nn.Linear(d,8)
        self.update=nn.Sequential(nn.Linear(d+24,d),nn.SiLU(),nn.Linear(d,d))
        self.norm=nn.LayerNorm(d)
    def forward(self,h,b,bond,space):
        i,j=b['e']
        a=scatter(F.relu(self.msg(h).index_select(0,j)+bond),i,len(h))
        if space is None:
            g=h.new_zeros((len(h),8))
        else:
            u,v=b['s']
            g=scatter(self.geo(h).index_select(0,v)*space,u,len(h))*b['inv']
        return self.norm(h+self.update(torch.cat([h,a,g],1)))
class Net(nn.Module):
    def __init__(self,nc,mode='M4'):
        super().__init__()
        self.mode=mode
        self.simple=mode=='M3'
        d=32
        self.atom=nn.Linear(34,d)
        self.edge=nn.Linear(12,16)
        self.layers=nn.ModuleList(Layer(d) for _ in range(3))
        self.condition=block(nc,32,32)
        if not self.simple:
            self.radial=nn.Linear(16,8)
            self.query=nn.Linear(d,d)
            self.kv=nn.Linear(d,2*d)
            self.norm=nn.LayerNorm(d)
            self.delta=block(6*d+6,32,d)
            self.site=block(3*d+270,32,d)
        self.head=block(128 if self.simple else 192,272 if self.simple else 64,1)
    def forward(self,b,inspect=False):
        x=b['x'];f=b['bond'];p=b['prior'];loc=b['local']
        if self.simple:
            p=torch.zeros_like(p)
            x=F.pad(x[:,:24],(0,2));f=F.pad(f[:,:7],(0,5))
        elif self.mode=='noLocal':
            x=F.pad(x[:,:24],(0,2))
            f=torch.cat([f[:,:7],torch.zeros_like(f[:,7:11]),f[:,11:]],1)
            loc=F.pad(loc[:,:,:128],(0,7))
        h=self.atom(torch.cat([x,p],1))
        w=self.edge(f)
        r=None if self.simple or self.mode=='noSpace' else self.radial(b['rbf']).sigmoid()
        for layer in self.layers:h=layer(h,b,w,r)
        n=len(b['cond'])
        pool=scatter(h,b['gi'],3*n)/b['den']
        c=self.condition(b['cond'])
        if self.simple:
            z=torch.cat([pool.reshape(n,-1),c],1)
        else:
            hp=h[b['q']];hr=h[b['k']]
            def heads(x):return x.reshape(n,-1,4,8).transpose(1,2)
            k,v=self.kv(hr).chunk(2,-1)
            logit=heads(self.query(hp))@heads(k).transpose(-2,-1)/(8**.5)
            if self.mode!='noBias':logit=logit+b['bias'][:,None]
            att=logit.masked_fill(b['pad'][:,None,None,:],-torch.inf).softmax(-1)
            out=self.norm(hp+(att@heads(v)).transpose(1,2).reshape_as(hp))
            mask=b['prod']
            prod=(out*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True)
            global_=torch.cat([pool[b['order'][:,:2]].flatten(1),prod],1)
            hc=h[b['center']]
            ix=(b['center'][:,2:]-b['q'][:,:1]).clamp(min=0)
            cross=out[torch.arange(n)[:,None],ix]
            d=self.delta(torch.cat((hc[:,:2].flatten(1),(hc[:,2:]-hc[:,:2]).flatten(1),
                         cross.flatten(1),b['edit']),1))*b['valid']
            if self.mode=='noDelta':d=torch.zeros_like(d)
            wt=p[:,6:7]
            sums=scatter(torch.cat([h*wt,wt],1),b['gi'],3*n)
            avg=sums[:,:-1]/sums[:,-1:].clamp_min(1)
            pw=wt[b['q']]*mask[:,:,None]
            siteprod=(pw*out).sum(1)/pw.sum(1).clamp_min(1)
            site=self.site(torch.cat([avg[b['order'][:,:2]].flatten(1),siteprod,loc.flatten(1)],1))*b['valid']
            z=torch.cat([global_,site,d,c],1)
        pred=torch.sigmoid(self.head(z).flatten())
        return (pred,att) if inspect else pred
