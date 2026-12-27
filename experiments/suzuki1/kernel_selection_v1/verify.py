"""Independent CPU distance and Gram matrix implementation. Re-evaluate chosen development paths."""
from inputs import *
from scipy.spatial.distance import cdist
import time
def extra(cols,i,n,draw):
    if cols[0]>=46:
        x=F[0,i,cols[0]-46].astype('d')
        # Set intersection from Hamming distances on bits.
        total=x.sum(1)[:,None]+x[:n].sum(1)
        diff=cdist(x,x[:n],'cityblock')
        return (total-diff)/np.maximum(total+diff,1)
    x=Z[0,i][:,cols].astype('d')
    bad=~np.isfinite(x)
    for j in range(len(cols)):
        v=x[:n,j]
        if not np.isfinite(v).any() or np.nanstd(v)<=1.e-10:
            x[:,j]=0
        else:
            x[bad[:,j],j]=np.nanmedian(v)
            x[:,j]=(x[:,j]-v.mean())/np.std(v)
    bad[:,np.ptp(bad[:n].astype(int),axis=0)==0]=False
    d=cdist(x,x[:n],'sqeuclidean')
    ds=d[draw[0],draw[1]]
    width=np.median(ds[ds>0]) if ds.max()>0 else 1.
    return np.exp(-.5*(d/width+cdist(bad,bad[:n],'cityblock')))
def replay(u,v,paths):
    a=u[np.argsort(ids[u])]
    n=len(a);i=np.r_[a,v]
    A,B,Prod=(st.mat(q)[np.ix_(i,a)].astype('d') for q in ('A','B','P'))
    ri=np.ix_(st.recipe[i],st.recipe[a])
    C,E,_,D2=[v[ri].astype('d') for v in td.components()]
    N=st.jac[np.ix_(st.reagent[i],st.reagent[a])].astype('d')
    T=np.exp(-5*np.abs(st.temp[i,None]-st.temp[a]))*st.ok[i,None]*st.ok[a]*(st.typ[i,None]==st.typ[a])
    S=.30*A+.30*B+.40*Prod
    H=.25*C+.125*E+.075*N+.05*T+.50*D2
    base=(S+H+S*H+A*B+A*B*H+S*E)/6
    ctx=dict(A=A,B=B,H=H,direct=1.)
    target=st.outputs(td.y[a])
    draw=np.random.default_rng(P['seed']).integers(0,n,(2,65536))
    out={};cache={}
    for name,path in paths.items():
        key=json.dumps(path)
        if key not in cache:
            K=base
            for cols,mode,e in path:
                K=(1-e)*K+e*extra(cols,i,n,draw)*ctx[mode]
            cache[key]=st.heads(st.predict(K,.12,target,n))[:,2]
        out[name]=cache[key]
    return out
def one(k,outer):
    f=O/('fit_'+k+'.json')
    for j in range(360):
        if f.exists():break
        time.sleep(3)
    fhash=digest(f)
    dest=O/(('recheck_' if outer else 'devcheck_')+k+'.json')
    receipt=sha(fhash,digest(Path(__file__)),base,digest(O/('out_'+k+'.npz')) if outer else '')
    if dest.exists() and read(dest)['signature']==receipt:return
    r=read(f);a,c,b,g,cv=checks(k)
    paths={name:r['paths'][name] for name in ['E0','E4','E5','E6']}
    summary={}
    if outer:
        assert digest(O/('out_'+k+'.npz'))==read(O/'prediction_lock.json')['files'][k]
        z=np.load(O/('out_'+k+'.npz'))
        for name,pred in replay(a,b,paths).items():
            summary[name]=float(abs(pred-z[name]).max())
    else:
        for j,(u,v) in enumerate(cv):
            for name,pred in replay(u,v,paths).items():
                delta=float(abs(np.mean(abs(pred-td.y[v]))-r['dev_loss'][name][j]))
                summary[name]=max(delta,summary.get(name,0.))
    assert np.isfinite(list(summary.values())).all()
    save(dest,dict(signature=receipt,errors=summary))
    print(k,max(summary.values()),flush=True)
if __name__=='__main__':
    outer='--outer' in sys.argv
    for k in keys:one(k,outer)
