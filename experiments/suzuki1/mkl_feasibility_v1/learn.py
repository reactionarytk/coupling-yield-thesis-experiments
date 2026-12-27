"""Frozen six-component and expanded kernel weight fits. Never run scoring in this step."""
import os,sys,time,json,hashlib
from pathlib import Path
import numpy as np
import torch as t
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'transfer_decision_v2'))
import fit_td as td
from fit_td import st,ids,checks,digest,read
from fit import grid
P=read(D/'protocol.json')
O=Path(os.environ['MKL_RUN']).resolve()
assert D.parents[2] not in O.parents and O not in [td.O,td.co.H,st.H]
O.mkdir(exist_ok=True,parents=True)
L=read(td.D/'lock.json')
assert td.sign==L['signature'] and td.spl==read(td.src/'splits.json')
SIG=hashlib.sha256(''.join(digest(f) for f in [D/'protocol.json',Path(__file__),td.D/'lock.json',td.src/'splits.json']).encode()).hexdigest()
device='cuda' if t.cuda.is_available() else 'cpu'
t.set_num_threads(3)
t.set_default_dtype(t.float64)
t.manual_seed(P['seed'])
def T(x):
    return t.as_tensor(x,device=device,dtype=t.float64)
def pos(x):
    return t.as_tensor(x,device=device,dtype=t.long)
GRID=T(grid)
def atomic(f,**data):
    w=f.with_suffix('.part')
    with w.open('wb') as h:np.savez_compressed(h,signature=SIG,**data)
    w.replace(f)
def load(f):
    with np.load(f,allow_pickle=False) as z:
        assert str(z['signature'])==SIG,f
        return dict(z)
def parts(a,ind):
    # Every input is a pairwise function, never normalized with held-out labels.
    ix=np.ix_(ind,a)
    A,B,Prod=[T(st.mat(n)[ix]) for n in ('A','B','P')]
    C,E,L0,D2=td.components()
    ri,ra=st.recipe[ind],st.recipe[a]
    ix=np.ix_(ri,ra)
    c,e,pair=[T(k[ix]) for k in (C,E,D2)]
    N=T(st.jac[np.ix_(st.reagent[ind],st.reagent[a])])
    typ=(st.typ[ind,None]==st.typ[a])
    temp=T(np.exp(-5*np.abs(st.temp[ind,None]-st.temp[a]))*st.ok[ind,None]*st.ok[a]*typ)
    assert (T(L0[ix])-(.50*c+.25*e+.15*N+.10*temp)).abs().max()<2e-6
    return A,B,Prod,c,e,N,temp,pair,A*B
def kernel(X,w,mode):
    A,B,Prod,c,e,N,temp,pair,ab=X
    if mode=='MKL14':s,h=w[1:]
    else:s,h=P['structure'],P['condition']
    S=s[0]*A+s[1]*B+s[2]*Prod
    H=h[0]*c+h[1]*e+h[2]*N+h[3]*temp+h[4]*pair
    m=w[0]
    if mode=='Add6':
        return (m[0]+.5*m[2]+.5*m[5])*S+(m[1]+.5*m[2]+.5*m[4])*H+(m[3]+.5*m[4])*ab+.5*m[5]*e
    return m[0]*S+m[1]*H+m[2]*(S*H)+m[3]*ab+m[4]*(ab*H)+m[5]*(S*e)
def readout(v):
    mean=v[:,0].clamp(0,100)
    f=t.cummax(v[:,1:].clamp(0,1),dim=1).values
    f=t.cat((f[:,:-1],t.ones_like(f[:,-1:])),1)
    hi=(f>=.5).long().argmax(1)
    lo=(hi-1).clamp(min=0)
    r=t.arange(len(f),device=device)
    med=GRID[lo]+(GRID[hi]-GRID[lo])*(.5-f[r,lo])/(f[r,hi]-f[r,lo]).clamp(min=1.e-9)
    return (mean+med)/2
def solve(G,C,Y):
    G.diagonal().add_(P['ridge'])
    mean=Y.mean(0)
    chol=t.linalg.cholesky(G)
    coef=t.cholesky_solve(Y-mean,chol)
    return C@coef+mean,coef,chol
def cv_eval(K,banks,grad):
    # The columns of the loss Jacobian are summed with an adjoint linear solve.
    M=K.detach()
    d=t.zeros_like(M) if grad else None
    vals=[]
    for u,v,Y,y in banks:
        G=M[u[:,None],u]
        C=M[v[:,None],u]
        z,coef,chol=solve(G,C,Y)
        z.requires_grad_(grad)
        ae=(readout(z)-y).abs()
        vals.append(ae.detach().sum())
        if grad:
            g=t.autograd.grad(ae.sum(),z)[0]
            adj=t.cholesky_solve(C.T@g,chol)
            d[u[:,None],u]-=adj@coef.T
            d[v[:,None],u]+=g@coef.T
    return t.stack(vals)/len(M),d/len(M) if grad else None
def project(a):
    u=a.sort(descending=True).values
    theta=((u.cumsum(0)-1)/t.arange(1,len(a)+1,device=device)).max()
    return (a-theta).clamp(min=0)
def opt(X,banks,mode):
    sizes=[6,3,5] if mode=='MKL14' else [6]
    w=[T(np.ones(k)/k) for k in sizes]
    hist=[]
    for i,step in enumerate(P['steps']+[0.]):
        for z in w:z.requires_grad_(step>0)
        K=kernel(X,w,mode)
        val,d=cv_eval(K,banks,step>0)
        penalty=P['gamma']*sum((z*z).sum() for z in w)
        hist.append(t.cat((val.sum()[None],(val.sum()+penalty.detach())[None],val,*[a.detach() for a in w])))
        if step>0:
            grads=t.autograd.grad((K,penalty),w,grad_outputs=(d,t.ones_like(penalty)))
            with t.no_grad():
                w=[project(z-step*(g-g.mean())/(g-g.mean()).norm().clamp(min=1e-12)) for z,g in zip(w,grads)]
        del d,K
    h=t.stack(hist).cpu().numpy()
    assert np.isfinite(h).all()
    return h
def grouped(a,cv,labels):
    ix=np.full(len(ids),-1)
    ix[a]=np.arange(len(a))
    out=[]
    for u,v in cv:
        i,j=ix[u],ix[v]
        assert min(i.min(),j.min())>=0
        out.append((pos(i),pos(j),T(st.outputs(labels[i])),T(labels[j])))
    return out
def develop(k):
    path=O/('train_'+k+'.npz')
    if path.exists():load(path);return
    tic=time.time()
    a,c,b,g,cv=checks(k)
    a=a[np.argsort(ids[a])]
    banks=grouped(a,cv,td.y[a])
    X=parts(a,a)
    r={}
    for mode in ('MKL6','Add6','MKL14'):
        r[mode]=opt(X,banks,mode)
    for mode,name in [('MKL6','K'),('Add6','Kadd')]:
        v,_=cv_eval(kernel(X,[T(P['old'])],mode),banks,False)
        r[name]=v.sum().item()
    atomic(path,**r,n=len(a),dev=td.gm.sha(ids[a]))
    print(k,'locked',round(time.time()-tic,2),'s',flush=True)
def check_grad():
    rng=np.random.default_rng(779)
    x=[T(rng.uniform(size=(78,8))) for i in range(8)]
    X=[v@v.T/8 for v in x]
    X.append(X[0]*X[1])
    banks=[]
    y=rng.uniform(0,100,78)
    for j in range(3):
        i=np.arange(78);u=i[i%3!=j];v=i[i%3==j]
        banks.append((pos(u),pos(v),T(st.outputs(y[u])),T(y[v])))
    for mode in ('MKL6','Add6','MKL14'):
        w=[T(np.ones(k)/k).requires_grad_(True) for k in ([6,3,5] if mode=='MKL14' else [6])]
        K=kernel(X,w,mode)
        loss,d=cv_eval(K,banks,True)
        grad=t.autograd.grad(K,w,grad_outputs=d)
        for i,gi in enumerate(grad):
            dx=T(rng.normal(size=len(gi)));dx-=dx.mean()
            def ev(h):
                z=[a.detach().clone() for a in w];z[i]+=h*dx
                return float(cv_eval(kernel(X,z,mode),banks,False)[0].sum())
            num=(ev(1e-6)-ev(-1e-6))/2e-6
            assert abs(num-float(gi@dx))<1e-4,(num,gi@dx)
    print('gradient sanity passed',device,t.__version__,flush=True)
def keys():
    return [p+'_'+str(j) for p in P['tasks'] for j in range(1,6)]
if __name__=='__main__':
    check_grad()
    for k in (sys.argv[1:] or keys()):develop(k)
