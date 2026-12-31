"""Development-only grid for two SVR arms. Transfer the authors' product principle and grid."""
from base import *
from sklearn.svm import SVR
from rdkit.Chem import rdFingerprintGenerator
from rdkit import DataStructs
from itertools import product
p=read(D/'protocol.json')['haywood']
stamp=sha(digest(D/'protocol.json'),digest(D/'audit.json'),digest(Path(__file__)))
gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=1024,includeChirality=True)
@lru_cache(None)
def pool(key):
    result=DataStructs.ExplicitBitVect(1025)
    for s in key:
        for j in gen.GetFingerprint(Chem.MolFromSmiles(s)).GetOnBits():result.SetBit(j)
    if not key:result.SetBit(1024)
    return result
def molecular(i,key):
    return tuple(sorted(set(v for raw,v,good in gm.rows[i]['condition_structures'][key] if good and v)))
@lru_cache(None)
def extra():
    _,ix=np.unique(st.recipe,return_index=True)
    def jac(j,empty):
        terms=[set(st.condkeys[i][j]) for i in ix]
        return np.array([[len(a&b)/len(a|b) if a or b else empty for b in terms] for a in terms])
    h=jac(0,1)
    raw=jac(0,0)*jac(1,0)*jac(2,0)
    audit={}
    for col in ('CatalystSMILES','SolventSMILES'):
        z=[molecular(i,col) for i in range(len(ids))]
        fps=[pool(k) for k in z]
        audit[col]=dict(no_usable=sum(not z[i] for i in np.flatnonzero(td.co.keep)),
            invalid=sum(sum(not good for raw,v,good in gm.rows[i]['condition_structures'][col]) for i in np.flatnonzero(td.co.keep)))
        assert all(fps[i]==fps[ix[r]] for i,r in enumerate(st.recipe))
        lst=[fps[i] for i in ix]
        h*=np.array([DataStructs.BulkTanimotoSimilarity(a,lst) for a in lst])
    assert np.allclose(h.diagonal(),1)
    return h,raw,audit
def gram(a,name):
    A,B,P=[st.mat(j)[np.ix_(a,a)].astype('d') for j in 'ABP']
    ri=st.recipe[a];ix=np.ix_(ri,ri)
    if name=='Hay':return A*B*P*extra()[0][ix]
    C,E,L,Q=td.components()
    S=.3*(A+B)+.4*P
    N=st.jac[np.ix_(st.reagent[a],st.reagent[a])]
    temp=np.exp(-5*np.abs(st.temp[a,None]-st.temp[a]))*st.ok[a,None]*st.ok[a]*(st.typ[a,None]==st.typ[a])
    H=.25*C[ix].astype('d')+.125*E[ix]+.075*N.astype('d')+.05*temp.astype('d')+.5*Q[ix].astype('d')
    return .15*S+.10*H+.45*S*H+.10*A*B+.10*A*B*H+.10*S*E[ix]
def fit_sv(X,y,Q,C,epsilon):
    f=SVR(C=C,epsilon=epsilon,kernel='precomputed',max_iter=-1,cache_size=160)
    f.fit(X,y)
    assert f.fit_status_==0
    return np.clip(f.predict(Q),0,100),int(f.n_iter_),f
def train(k):
    path=O/('grid_'+k+'.json')
    if path.exists():
        assert read(path)['sig']==stamp
        return
    u,c,b,g,cv=checks(k)
    a=u[np.argsort(ids[u])]
    pos=np.full(len(ids),-1);pos[a]=np.arange(len(a))
    result=dict(sig=stamp,train=gm.sha(ids[a]),grid=[],best={})
    for name in p['models']:
        G=gram(a,name)
        pairs=list(product(p['C'],p['epsilon']))
        err=np.zeros((len(pairs),4));iters=err.copy()
        t0=time.perf_counter()
        for j,(x,v) in enumerate(cv):
            x=x[np.argsort(ids[x])]
            X=G[np.ix_(pos[x],pos[x])];V=G[np.ix_(pos[v],pos[x])]
            for i,(C,epsilon) in enumerate(pairs):
                z,it,_=fit_sv(X,td.y[x],V,C,epsilon)
                err[i,j]=np.sum(abs(z-td.y[v]))
                iters[i,j]=it
        loss=err.sum(1)/len(a)
        best=int(loss.argmin())
        result['best'][name]=pairs[best]
        for i,(C,epsilon) in enumerate(pairs):
            row=dict(split=k[:-2],fold=k[-1],model=name,C=C,epsilon=epsilon,mae=round(loss[i],8),chosen=int(i==best),
                iterations=int(iters[i].sum()),maximum=int(iters[i].max()),fits=4)
            row.update({'cv'+str(j+1):round(err[i,j]/len(v),6) for j,(_,v) in enumerate(cv)})
            result['grid'].append(row)
        print(k,name,pairs[best],round(time.perf_counter()-t0,2),flush=True)
    save(path,result)
def seal():
    rows=[];h={}
    for k in keys:
        f=O/('grid_'+k+'.json');r=read(f)
        assert r['sig']==stamp and len(r['grid'])==24 and sum(x['chosen'] for x in r['grid'])==2
        h[k]=digest(f)
        rows+=r['grid']
    table(D/'train_grid.csv',rows)
    save(D/'selection.json',dict(sig=stamp,grid=h,completed=len(rows)*4,unparsed=extra()[2]))
if __name__=='__main__':
    if sys.argv[1]=='seal':seal()
    else:
        for k in keys[int(sys.argv[1])::int(sys.argv[2])]:train(k)
