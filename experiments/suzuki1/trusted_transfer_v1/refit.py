"""Refit full ST1 bank and controls. Use only pre-specified predictors to train error estimators."""
from cohort_clean import *
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor
from rdkit import Chem
from threadpoolctl import threadpool_limits
from collections import Counter
from functools import lru_cache
from scipy.special import softmax
@lru_cache(None)
def family(key):
    # Literal fragments of recorded names. No inferred reagent or ligand from yield.
    reag,cat,sol,_=key
    x=set();z=set()
    for r in reag:
        s=st.normalize(r)
        for f in ['carbonate','phosphate','hydroxide','fluoride','acetate','amine','phosphine','phosphane','palladium','nickel','potassium','sodium','cesium','lithium','barium','rubidium','silver','ammonium','borate','oxide','imidazol']:
            if f in s:x.add(f)
    for c in cat:
        for metal in re.findall(r'\[(Pd|Ni|Cu|Fe|Co|Pt|Ru|Au|Ag|Rh|Ir)',c):z.add('metal_'+metal)
        if re.search(r'(?:^|[^a-z])P(?![a-z])',c):z.add('cat_P')
    for s in sol:
        m=Chem.MolFromSmiles(s)
        if m is None:continue
        if s=='O':z.add('water')
        for a in m.GetAtoms():
            if a.GetSymbol() not in ('C','H'):z.add('sol_'+a.GetSymbol())
            if a.GetIsAromatic():z.add('aromatic')
            if a.GetSymbol()=='O' and a.GetTotalNumHs()>0:z.add('OH')
        if all(a.GetSymbol() in ('C','H') for a in m.GetAtoms()):z.add('hydrocarbon')
    return tuple(sorted(x)),tuple(sorted(z))
def tables(keys):
    ix=st.encode(keys);u=list(dict.fromkeys(keys))
    vals=[set(x) for x in u]
    return ix,np.asarray([[len(a&b)/max(1,len(a|b)) for a in vals] for b in vals],dtype=np.float32)
families=[family(k) for k in st.condkeys]
reag,medium=[tables(s) for s in zip(*families)]
def extra(a,q):
    n=len(a);ind=np.r_[a,q]
    def sim(t):return st.mat(t)[np.ix_(ind,a)]
    def j(t):
        r,z=t;return z[np.ix_(r[ind],r[a])]
    A,B,P,C=[sim(t) for t in 'ABPC']
    S=.30*A+.30*B+.40*P
    X,Z=j(reag),j(medium)
    T=.50*C+.25*X+.25*Z
    G=.30*S+.15*T+.40*S*T+.15*A*B
    target=st.outputs(y[a])
    def h(K):return st.heads(st.predict(K,.12,target,n))
    g=h(G);r=h(.8*G+.1*A*X+.1*B*Z);rev=h(.8*G+.1*B*X+.1*A*Z)
    # Stable top 20, fixed scale, no tied label ordering.
    m=G[n:];nb=np.argsort(-m,axis=1,kind='stable')[:,:20]
    s=np.take_along_axis(m,nb,axis=1)
    w=softmax(s.astype('d')/.08,axis=1)
    mx=lambda z:z[n:].max(1)
    nr=(st.recipe[q,None]==st.recipe[a][None,:]).sum(axis=1)
    support=np.c_[mx(A),mx(B),mx(P),mx(C),mx(X),mx(Z),mx(S),mx(G),np.log1p(nr),nr==0,np.std(y[a[nb]],axis=1)]
    return np.stack((g,r,rev),axis=1),support,a[nb],w
def calc(tr,va):
    # Deterministic order inside each fitting library.
    a=tr[np.argsort(ids[tr])]
    z=st.bank(a,va)[0]
    h,s,ix,w=extra(a,va)
    return z,h,s,ix,w
def state(z,h):
    r=h[:,1]
    return np.c_[r[:,2],r[:,5],r[:,3],r[:,4],z[:,:,2].std(axis=1)]
def rf(a,q,k):
    enc=st.DictVectorizer(dtype=np.float32).fit([st.rows[i]['typed'] for i in a])
    def xx(ii):
        c=[st.rows[i] for i in ii]
        h=enc.transform([r['typed'] for r in c])
        unk=[[any(x.startswith(f+'=') and x not in enc.vocabulary_ for x in r['typed'])
            for f in ('Reagent','CatalystSMILES','SolventSMILES')] for r in c]
        return st.hstack([gm.whole[ii],h,st.csr_matrix(np.array([r['temperature'][:-1] for r in c],dtype='f')),st.csr_matrix(np.array(unk,dtype='f'))],format='csr')
    m=RandomForestRegressor(n_estimators=100,min_samples_leaf=2,max_features=.3,random_state=524+100*int(k[-1]),n_jobs=4)
    return m.fit(xx(a),y[a]).predict(xx(q))
signature=hashlib.sha256(''.join(digest(D/f) for f in ('protocol.json','splits.json','cohort_clean.py','refit.py')).encode()).hexdigest()
def store(path,**data):
    tmp=path.with_suffix('.part')
    with tmp.open('wb') as h:np.savez_compressed(h,sig=signature,**data)
    tmp.replace(path)
def valid(f):
    if not f.exists():return False
    with np.load(f,allow_pickle=False) as z:assert str(z['sig'])==signature
    return True
def run(k):
    tm=time.time()
    f=H/('test_'+k+'.npz')
    if valid(f):return
    a,c,b,grp,cv=fold(k)
    q=np.r_[c,b];dev=H/('dev_'+k+'.npz')
    if not valid(dev):
        banks=[calc(u,v)[:3] for u,v in cv]
        z,h,s=map(np.vstack,zip(*banks));j=np.concatenate([v for u,v in cv])
        assert set(j)==set(a)
        vals=z[:,:,:3].reshape(len(j),-1)
        choice=st.greedy(vals,lambda t:abs(t-y[j,None]).mean(0))
        prob=st.greedy(z[:,:,5],lambda t:np.square(t-(y[j,None]>=80)).mean(0))
        store(dev,idx=j,z=z,h=h,s=s,choice=choice,prob=prob)
    with np.load(dev) as data:j,z,h,s,choice,prob=[data[x] for x in ('idx','z','h','s','choice','prob')]
    print(k,'inner',round(time.time()-tm,1),flush=True)
    Z,F,S,nb,w=calc(a,q)
    pred={t:Z[:,st.schema.index(t),2] for t in ['S','add','J','W']}
    pred.update(ST=Z[:,:,:3].reshape(len(q),-1)[:,choice].mean(1),STprob=Z[:,:,5][:,prob].mean(1),
        G=F[:,0,2],R=F[:,1,2],swap=F[:,2,2],Rprob=F[:,1,5])
    residual=np.full(len(ids),np.nan);residual[j]=y[j]-h[:,1,2]
    assert np.isfinite(residual[nb]).all()
    pred['transfer']=(pred['R']+.50*(residual[nb]*w).sum(1)).clip(0,100)
    loss=abs(residual[j])
    for name,xx,XX in [('basic',state(z,h),state(Z,F)),('support',np.c_[state(z,h),s],np.c_[state(Z,F),S])]:
        pred[name]=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000)).fit(xx,loss>20).predict_proba(XX)[:,1]
        pred['err_'+name]=make_pipeline(StandardScaler(),Ridge(alpha=100)).fit(xx,loss).predict(XX).clip(3,100)
    pred['guard']=pred['Rprob']-.25*pred['support']
    pred['RF']=rf(a,q,k)
    assert all(np.isfinite(x).all() for x in pred.values())
    store(f,idx=q,novel=~np.isin(st.recipe[q],st.recipe[a]),**pred)
    print(k,'saved',round(time.time()-tm,1),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        for k in list(tasks)[int(sys.argv[1])::int(sys.argv[2])]:run(k)
