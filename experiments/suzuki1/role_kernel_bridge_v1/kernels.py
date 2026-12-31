"""Paired kernel adapter. All signs are relative to an arbitrary common two-slot coordinate system."""
from base import *
sys.path.insert(0,str(D.parent/'mkl_feasibility_v1'))
import learn as m
from learn import t,T
t.set_num_threads(1)
P=read(D/'protocol.json')
def stamp(*src):
    return sha(*(digest(D/f) for f in ['protocol.json','lock.json','kernels.py',*src]))
def sync():
    if m.device=='cuda':t.cuda.synchronize()
def setup(k):
    u,c,b,g,cv=checks(k)
    a=u[np.argsort(ids[u])]
    ix=np.r_[a,b]
    return a,b,ix,m.parts(a,ix),T(st.outputs(td.y[a]))
def old(k,b):
    file='dec_'+k
    assert digest(td.O/(file+'.npz'))==m.L['fitfiles'][file+'.npz']
    v=td.load(file);assert np.array_equal(v['idx'][-len(b):],b)
    return {p:v[p][-len(b):] for p in ['K','Kadd','RF','ST']}
def combine(s,h,ab,e):
    return .15*s+.10*h+.45*s*h+.10*ab+.10*ab*h+.10*s*e
def factors(X):
    A,B,Pr,c,e,N,temp,pair,ab=X
    return .3*(A+B)+.4*Pr,.25*c+.125*e+.075*N+.05*temp+.50*pair,ab,e
def fit(M,Y,sw=None):
    n=len(Y)
    sync();t0=time.perf_counter()
    raw,w,_=m.solve(M[:n].clone(),M[n:],Y)
    pred=m.readout(raw).cpu().numpy()
    assert np.isfinite(pred).all()
    elapsed=time.perf_counter()-t0
    if sw is not None:return pred,elapsed,m.readout(sw@w+Y.mean(0)).cpu().numpy()
    return pred,elapsed
def signs(k):
    from align import F,sig
    frozen=read(D/'lock.json')
    fr=O/('role_'+k+'.npz')
    assert sig==frozen['sig'] and digest(fr)==frozen['cases'][k]
    r=np.load(fr)['flags']
    rng=np.random.default_rng(P['seed'])
    one=np.ones(len(ids))
    return dict(R0=F[:,7],R1=F[:,7]*rng.choice([-1,1],size=len(ids)),R2=one*0,R2n=one*0,R3=one,
        R4=r[:,0],R4f=np.where(r[:,0]==0,1,r[:,0]),R5=r[:,2],R6=r[:,3])
def run(k):
    path=O/('orient_'+k+'.npz')
    sig=stamp('align.py')
    if path.exists():
        assert str(np.load(path)['sig'])==sig
        return
    a,b,ix,X,Y=setup(k);n=len(a)
    fixed=old(k,b)
    s,h,ab,e=factors(X)
    AB=st.mat('AB')
    A=T(AB[np.ix_(ix,a)])
    B=T(AB[np.ix_(a,ix)].T.copy())
    assert (A[:n]-B[:n].T).abs().max()<1.e-9
    kp=combine(s,h,ab,e)
    km=combine(.30*(A+B)+.4*X[2],h,A*B,e)
    mid=(kp+km)*.5;diff=(kp-km)*.5
    # normalized mean embedding, including query self-kernel, no test-test fit
    cross=T(AB[ix,ix])
    d=[T(st.mat(v)[ix,ix]) for v in 'ABP']
    hself=T(sum(.5*z.diagonal()[st.recipe[ix]] for z in td.components()[2:]))
    norms=(combine(.3*(d[0]+d[1])+.4*d[2],hself,d[0]*d[1],1)+combine(.6*cross+.4*d[2],hself,cross**2,1))*.5
    assert (norms[:n]-mid.diagonal()).abs().max()<1.e-6 and norms.min()>0
    norms[:n]=mid.diagonal()
    norms=norms.sqrt()
    out=dict(idx=b,sig=sig)
    stats=[]
    for name,v in signs(k).items():
        z=T(v[ix])
        M=mid+diff*z[:,None]*z[None,:n]
        # Exchanging query slots interchanges the two Gram blocks.
        reverse=z[n:] if name in ['R0','R1'] else -z[n:]
        sw=mid[n:]-diff[n:]*reverse[:,None]*z[None,:n]
        if name=='R2n':
            M=M/norms[:,None]/norms[None,:n]
            sw=sw/norms[n:,None]/norms[None,:n]
        assert (M[:n]-M[:n].T).abs().max()<2.e-6
        pred,cost,other=fit(M,Y,sw)
        out[name]=pred;out['swap_'+name]=other
        stats.append(cost)
        if name not in ['R0','R1']:assert abs(pred-other).max()<1e-7
        if name=='R3':
            delta=abs(pred-fixed['K'])
            out['reference']=delta
            assert delta.max()<.1 and delta.mean()<.001,(delta.max(),delta.mean())
    npz(path,**out,seconds=stats)
    print(k,'ok',delta.max(),sum(stats),flush=True)
if __name__=='__main__':
    for k in sys.argv[1:] or keys:run(k)
