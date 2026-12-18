"""Distributional regression and acquisition experiments, no evaluation feedback."""
from common_data import *
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from sklearn.metrics import pairwise_distances
Q=get('electronic')['q']
assert digest(H/'electronic.npz')==json.loads((D/'audit.json').read_text())['private_Q']
reg=cfg['ridge']
pk=cfg['fixed_action_ridge']
blocks=['S','unordered','add','joint','site']
names=[s+str(i) for s in blocks for i in range(len(reg))]+['QRF','KNN']
fa=names.index('site0')
qidx=names.index('QRF')
ACTIONS=['G','Q','rawQ']
grid=np.r_[np.arange(0,80,5),np.nextafter(80.,0.),np.arange(80,101,5)]
def outputs(y):
    return np.column_stack([y,(y[:,None]<=grid[None,:]).astype(float)])
def heads(v):
    mean=np.clip(v[:,0],0,100)
    f=np.maximum.accumulate(np.clip(v[:,1:],0,1),axis=1)
    f[:,-1]=1.
    n=np.arange(len(f));hi=(f>=.5).argmax(1);lo=np.maximum(0,hi-1)
    med=grid[lo]+(grid[hi]-grid[lo])*(.5-f[n,lo])/np.maximum(1e-9,f[n,hi]-f[n,lo])
    q=f[:,6];r=f[:,16]
    return np.c_[mean,med,(mean+med)/2,q,r-q,1-r]
def predict(K,lamb,z,n,cent=None):
    # Cross blocks K[:n] fit vs fit and K[n:] query vs fit.
    target=z.mean(0) if cent is None else cent
    gram=np.array(K[:n],dtype=np.float64,order='F')
    gram.flat[::n+1]+=lamb
    L=linalg.cho_factor(gram,overwrite_a=True,check_finite=False)
    return K[n:]@linalg.cho_solve(L,z-target,check_finite=False)+target

def chem_block(x,mask,allidx,n):
    valid=mask[allidx]
    obs=x[allidx[:n][valid[:n]]].astype('d')
    assert len(obs)>10 and np.isfinite(obs).all()
    z=np.zeros((len(allidx),obs.shape[1]))
    z[valid]=np.clip((x[allidx[valid]]-obs.mean(0))/np.maximum(obs.std(0),1e-6),-5,5)
    val=cdist(z,z[:n],'sqeuclidean')
    val*=(-.5/z.shape[1]);np.exp(val,out=val)
    return val.astype('f')*valid[:,None]*valid[None,:n],valid[n:]

def topk(x,k=20):
    bound=np.partition(x,x.shape[1]-k,axis=1)[:,-k,None]
    high=x>bound;tie=x==bound
    w=(high+tie*((k-high.sum(1))/tie.sum(1))[:,None])*np.exp((x-x.max(1,keepdims=True))/.08)
    w/=w.sum(1,keepdims=True)
    assert np.allclose(w.sum(1),1.)
    return w

def fit(key,i,a,b):
    tm=time.perf_counter()
    tag='base_'+prefix(key,i)
    if (H/(tag+'.npz')).exists():
        old=get(tag)
        assert np.array_equal(old['b'],b) and np.array_equal(old['a'],a) and str(old['sig'])==signature()
        return
    flag=roles(key,i,a,b)&unique
    ix=np.r_[a,b];n=len(a);z=outputs(y[a]);full=i<=4
    def sim(k):return mat(k)[np.ix_(ix,a)]
    A,B,P,C=[sim(k) for k in ('A','B','P','C')]
    S=.30*A+.30*B+.40*P
    joint=.30*S+.15*C+.40*S*C+.15*A*B
    L=.5*(sim('L200')+sim('L210'))*flag[ix,None]*flag[None,a]
    site=.88*joint+.12*L
    base=heads(predict(site,pk,z,n))
    b0=base[:,0]
    weights=priv('replay/pred/'+prefix(key,i)+'.pkl')
    q=heads(weights['weights']@z)
    q[:,1]=weights['Qmed'];q[:,2]=q[:,:2].mean(1)
    near=topk(joint[n:]); knn=heads(near@z)
    sd=np.sqrt(np.maximum(0,near@(y[a]**2)-knn[:,0]**2))
    states=np.column_stack([A[n:].max(1),B[n:].max(1),P[n:].max(1),C[n:].max(1),
        joint[n:].max(1),L[n:].max(1),flag[b],np.isin(pair[b,0],pair[a,0]),np.isin(pair[b,1],pair[a,1]),
        b0,base[:,1],base[:,3],base[:,5],q[:,0],q[:,1],knn[:,0],sd,abs(q[:,1]-knn[:,0]),
        abs(b0-q[:,1]),abs(b0-knn[:,0])])
    expenses=[];masks=[]
    for name in ACTIONS:
        if not full and name=='rawQ':continue
        mask=flag & (common if name=='G' else orig & ((st==0).all(1) if name=='Q' else True))
        k,usable=chem_block(feat[:,1] if name=='G' else Q,mask,ix,n)
        pp=np.clip(predict(site+.15*k,pk,z[:,:1],n)[:,0],0,100)
        expenses.append(np.where(usable,pp,b0));masks.append(usable)
    extra={}
    if full:
        ab=sim('AB');ba=mat('AB')[np.ix_(a,ix)].T
        su=.15*(A+B+ab+ba)+.4*P
        un=.30*su+.15*C+.40*su*C+.075*(A*B+ab*ba)
        solutions=[]
        for k,kern in zip(blocks,(S,un,.65*S+.35*C,joint,site)):
            for value in reg:
                solutions.append(base if k=='site' and value==pk else heads(predict(kern,value,z,n)))
        fullpred=np.stack(solutions+[q,knn],axis=1)
        experts=[]
        for r in range(3):
            use=band(y[a])==r
            ind=np.r_[np.flatnonzero(use),np.arange(n,len(ix))]
            loc=joint[np.ix_(ind,np.flatnonzero(use))]
            experts.append(np.clip(predict(loc,pk,z[use,:1],use.sum())[:,0],0,100))
        expert=np.array(experts).T
        extra=dict(pred=fullpred,experts=expert)
        assert np.isfinite(fullpred).all() and np.allclose(fullpred[:,:,3:].sum(2),1.)
    assert np.isfinite(states).all() and np.isfinite(expenses).all()
    save(tag,a=a,b=b,sig=signature(),states=states,b0=b0,expense=np.array(expenses).T,ok=np.array(masks).T,
        seconds=time.perf_counter()-tm,**extra)
    if i in (0,1,11):print(key,i,round(time.perf_counter()-tm,2),'s',flush=True)

@lru_cache(None)
def signature():
    return hashlib.sha256(''.join(digest(D/s) for s in ('protocol.json','fit.py','common_data.py','audit.json')).encode()).hexdigest()
def one(k,i):
    for j,a,b in splits(k):
        if j==i:fit(k,i,a,b);return
    raise KeyError((k,i))
if __name__=='__main__':
    todo=sys.argv[1]
    with threadpool_limits(limits=1):
        for key in plans:
            for j,a,b in splits(key):
                if todo=='pilot' and key=='product_scaffold_1' and j in (1,11,0):fit(key,j,a,b)
                if todo=='dev' and j:fit(key,j,a,b)
                if todo=='test' and not j:fit(key,j,a,b)
