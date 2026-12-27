"""Fold-fitted feature kernels and the original multi-output kernel ridge predictor."""
from inputs import *
sys.path.insert(0,str(D.parent/'mkl_feasibility_v1'))
import learn as m
from learn import t
t.backends.cuda.matmul.allow_tf32=False
t.set_float32_matmul_precision('highest')
assert m.P['condition']==[.25,.125,.075,.05,.50] and m.P['ridge']==P['ridge']
ksig=sha(base,digest(Path(__file__)),m.SIG)
def local(j):return j>=46 or j%23<18
def side(j):return j-46 if j>=46 else j//23
def arr(x,dtype):return t.as_tensor(x,device=m.device,dtype=dtype)
def move(i,s):
    x,y,z=atom[:,i,s,0]
    return (x>=0)&(y>=0)&(z>=0)&(x!=y)&(x!=z)&(y!=z)
def matched(i,cols):
    if cols[0]>=46:return move(i,side(cols[0]))[:,None]
    ok=np.isfinite(Z[:,i][:,:,cols]).all(0)
    for j,c in enumerate(cols):
        if local(c):ok[:,j]&=move(i,side(c))
    return ok
class Bank:
    def __init__(self,u,v,outer=False):
        self.n=n=len(u)
        u=u[np.argsort(ids[u])]
        self.i=i=np.r_[u,v]
        self.dtype=d=t.float64 if outer else t.float32
        X=m.parts(u,i)
        self.K=m.kernel(X,[m.T([1/6]*6)],'MKL6').to(d)
        self.ctx={'H':sum(z*r for z,r in zip(X[3:8],m.P['condition'])).to(d),
                  'A':X[0].to(d),'B':X[1].to(d)}
        Y=arr(st.outputs(td.y[u]),d)
        self.mean=Y.mean(0)
        self.r=Y-self.mean
        self.y=None if outer else m.T(td.y[v])
        self.draw=np.random.default_rng(P['seed']).integers(0,n,(2,65536))
        self.misses={}
    def solve(self,k):
        n=self.n
        G=k[:n].clone()
        G.diagonal().add_(P['ridge'])
        L,info=t.linalg.cholesky_ex(G)
        a=t.cholesky_solve(self.r,L)
        if k.dtype==t.float32:
            a+=t.cholesky_solve(self.r-G@a,L)
        out=m.readout((self.mean+k[n:]@a).double())
        return t.where(info==0,out,t.nan)
    def build(self,cols,mask=False,view=None):
        n,i,d=self.n,self.i,self.dtype
        j=view or 0
        if cols[0]>=46:
            s=side(cols[0])
            X=F[j,i,s].copy()
            if view is not None:X[~move(i,s)]=0
            if mask:X=X.any(1)[:,None].astype(float)
            x=arr(X,d)
            inter=x@x[:n].T
            total=x.sum(1)
            return inter/(total[:,None]+total[:n]-inter).clamp_min(1)
        z=Z[j,i][:,cols].astype(float)
        if view is not None:z[~matched(i,cols)]=np.nan
        mis=~np.isfinite(z)
        if not mask:
            for c in range(z.shape[1]):
                ref=z[:n,c][~mis[:n,c]]
                if not len(ref) or ref.std()<=1.e-10:z[:,c]=0.
                else:
                    z[mis[:,c],c]=np.median(ref)
                    z[:,c]=(z[:,c]-z[:n,c].mean())/z[:n,c].std()
        # No support variation on fit => no validation-only availability feature.
        mis[:,mis[:n].all(0)]=True
        mis[:,~mis[:n].any(0)]=False
        if mask:
            key=(len(cols),np.packbits(mis).tobytes())
            self.misses[cols]=key
            x=arr(mis,d)
        else:
            l,r=self.draw
            ds=((z[l]-z[r])**2).sum(1)
            width=np.median(ds[ds>0]) if ds.max()>0 else 1.
            x=arr(np.column_stack((z/np.sqrt(width),mis)),d)
        # Avoid cancellation for near-constant bond angles after empirical bandwidth scaling.
        if not mask and (len(cols)==1 or width<1.e-3):
            return t.cdist(x,x[:n],compute_mode='donot_use_mm_for_euclid_dist').square_().mul_(-.5).exp_()
        norm=x.square().sum(1)
        return (x@x[:n].T-.5*norm[:,None]-.5*norm[:n]).clamp_max_(0).exp_()
    def extra(self,cols,op,mask=False,view=None):
        if op=='flat':
            return sum(self.build((c,),mask,view) for c in cols)/len(cols)
        v=self.build(cols,mask,view)
        return v*self.ctx[op] if op!='direct' else v
    def mixed(self,path,view=None,masklast=False):
        k=self.K
        for p,(cols,op,eta) in enumerate(path):
            v=self.extra(tuple(cols),op,masklast and p==len(path)-1,view)
            k=t.lerp(k,v,eta)
        return k
