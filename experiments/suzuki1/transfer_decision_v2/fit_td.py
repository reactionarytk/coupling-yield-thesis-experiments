"""TD2. No access to outer responses during fitting except upstream cohort/identity checks."""
import os,sys,time,json,hashlib
from pathlib import Path
from itertools import combinations
from functools import lru_cache
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
D=Path(__file__).resolve().parent
src=D.parent/'trusted_transfer_v1'
sys.path.insert(0,str(src))
import cohort_clean as co
from cohort_clean import st,gm,fold,digest,y,ids,tasks,save,write
O=Path(os.environ['TD_OUT']).resolve()
assert D.parents[2] not in O.parents and O not in (co.H,st.H,gm.root,gm.out)
O.mkdir(exist_ok=True,parents=True)
def read(f):return json.loads(f.read_text(encoding='utf-8-sig'))
old=read(src/'verification.json')
spl=read(src/'splits.json')
sign=hashlib.sha256(''.join(digest(f) for f in [D/'protocol.json',Path(__file__),src/'verification.json',src/'splits.json']).encode()).hexdigest()
def cache(f,**kwargs):
    t=f.with_suffix('.part')
    with t.open('wb') as h:np.savez_compressed(h,signature=sign,**kwargs)
    t.replace(f)
def load(k,previous=False):
    f=(co.H if previous else O)/(k+'.npz')
    if previous:assert digest(f)==old['artifacts'][f.name]
    with np.load(f,allow_pickle=False) as z:
        if previous:assert str(z['sig'])==old['refit']
        else:assert str(z['signature'])==sign
        return dict(z)
def checks(k):
    a,c,b,g,cv=fold(k)
    h=lambda x:gm.sha(ids[x])
    assert dict(dev=h(a),cal=h(c),test=h(b),inner=[[h(u),h(v)] for u,v in cv])==spl[k]
    for m,n in [(a,c),(a,b),(c,b),*cv]:assert set(g[m]).isdisjoint(g[n]) and set(m).isdisjoint(n)
    assert sorted(np.concatenate([v for u,v in cv]))==sorted(a)
    for u,v in cv:assert sorted(np.r_[u,v])==sorted(a)
    if k.startswith('recipe_'):assert set(st.recipe[a]).isdisjoint(st.recipe[b])
    return a,c,b,g,cv
@lru_cache(None)
def components():
    keys,ix=np.unique(st.recipe,return_index=True)
    assert np.array_equal(keys,np.arange(len(ix)))
    def jac(col):
        groups=[set(st.condkeys[i][col]) for i in ix]
        return np.array([[len(x&z)/max(1,len(x|z)) for z in groups] for x in groups],dtype='f')
    temp=st.temp[ix];ok=st.ok[ix]
    T=np.exp(-5*np.abs(temp[:,None]-temp))*ok[:,None]*ok
    parts=[jac(j) for j in range(3)]+[T]
    C=sum(parts)/4
    assert np.allclose(C,st.mat('C')[np.ix_(ix,ix)],atol=1e-6)
    E=np.eye(len(keys),dtype='f')
    N=st.jac[np.ix_(st.reagent[ix],st.reagent[ix])]
    T=T*(st.typ[ix,None]==st.typ[ix])
    L=.50*C+.25*E+.15*N+.10*T
    pair=sum(x*z for x,z in combinations(parts,2))/6
    return C,E,L,pair
def calc(u,v,controls=False):
    a=u[np.argsort(ids[u])];n=len(a);ind=np.r_[a,v]
    assert set(u).isdisjoint(v)
    M=lambda x:st.mat(x)[np.ix_(ind,a)]
    A=M('A');B=M('B');S=.30*A+.30*B+.40*M('P');AB=A*B
    ra=st.recipe[a];ii=np.ix_(st.recipe[ind],ra)
    C0,E0,L0,Q0=components()
    E=E0[ii];H=(.5*L0+.5*Q0)[ii]
    target=st.outputs(y[a])
    def predict(K,reg=.12):return st.heads(st.predict(K,reg,target,n))
    def joint(t):return .15*S+.10*t+.45*S*t+.10*AB+.10*AB*t+.10*S*E
    K=joint(H)
    r=predict(K);rob=predict(K,.65)
    assert np.isfinite(r).all()
    hi=lambda x:x[n:].max(axis=1)
    count=E[n:].sum(axis=1)
    q=Q0[np.ix_(st.recipe[v],ra)]
    sup=np.c_[hi(A),hi(B),hi(S),hi(H),hi(K),hi(S*H),hi(S)*hi(H)-hi(S*H),
        np.abs(hi(A)-hi(B)),np.log1p(count),count==0,q.max(1)]
    out=dict(r=r,rob=rob,sup=sup)
    if controls:
        ka=.15*S+.10*H+.225*(S+H)+.10*AB+.05*(AB+H)+.05*(S+E)
        out.update(Kadd=predict(ka)[:,2],Klinear=predict(joint((.5*L0+.5*C0)[ii]))[:,2])
        assert np.allclose(C0[np.ix_(st.recipe[v],ra)],st.mat('C')[np.ix_(v,a)],atol=1e-6)
    return out
def classifier(a,q,k):
    enc=st.DictVectorizer(dtype=np.float32).fit([st.rows[i]['typed'] for i in a])
    def xx(ii):
        c=[st.rows[i] for i in ii]
        h=enc.transform([r['typed'] for r in c])
        unk=[[any(x.startswith(f+'=') and x not in enc.vocabulary_ for x in r['typed'])
            for f in ('Reagent','CatalystSMILES','SolventSMILES')] for r in c]
        return st.hstack([gm.whole[ii],h,st.csr_matrix(np.array([r['temperature'][:-1] for r in c],dtype='f')),st.csr_matrix(np.array(unk,dtype='f'))],format='csr')
    m=RandomForestClassifier(n_estimators=100,min_samples_leaf=2,max_features=.3,random_state=524+100*int(k[-1]),n_jobs=3)
    return m.fit(xx(a),y[a]>=80).predict_proba(xx(q))[:,1]
def basic(r,rob,refs):
    W=np.c_[r[:,2],rob[:,2],refs]
    return np.c_[r[:,0],r[:,1],r[:,5],r[:,3],r[:,4],rob[:,2],W.mean(1),W.std(1),r[:,2]-refs[:,0],r[:,2]-refs[:,2]]
def process(k):
    tic=time.time()
    a,c,b,g,cv=checks(k);q=np.r_[c,b];n=len(c)
    name='dec_'+k;fn=O/(name+'.npz')
    if fn.exists():
        assert np.array_equal(load(name)['idx'],q)
        return
    prev=load('test_'+k,True);dev=load('dev_'+k,True)
    j=dev['idx']
    assert np.array_equal(j,np.concatenate([v for _,v in cv])) and np.array_equal(prev['idx'],q)
    sub='inner_'+k
    if not (O/(sub+'.npz')).exists():
        raw=[calc(u,v) for u,v in cv]
        cache(O/(sub+'.npz'),idx=j,**{s:np.vstack([z[s] for z in raw]) for s in raw[0]})
    inner=load(sub)
    assert np.array_equal(inner['idx'],j)
    new=calc(a,q,True)
    refs=['S','J','W']
    xd=basic(inner['r'],inner['rob'],dev['z'][:,[st.schema.index(s) for s in refs],2])
    xq=basic(new['r'],new['rob'],np.stack([prev[s] for s in refs],axis=1))
    out={s:prev[s] for s in ['RF','ST','STprob','novel','J','W']}
    out.update(idx=q,Kadd=new['Kadd'],Klinear=new['Klinear'],K=new['r'][:,2],Kprob=new['r'][:,5])
    assert np.array_equal(prev['novel'],new['sup'][:,9].astype(bool))
    pars={}
    def predict(key,x,t,z,classification):
        # Fit standardization only in the appropriate pool and save parameters for local review.
        m=make_pipeline(StandardScaler(),LogisticRegression(C=.05,max_iter=1000) if classification else Ridge(alpha=200))
        m.fit(x,t)
        assert not classification or np.all(m[1].n_iter_<1000)
        pars[key]=np.r_[m[0].mean_,m[0].scale_,np.ravel(m[1].coef_),np.ravel(m[1].intercept_)]
        return m.predict_proba(z)[:,1] if classification else m.predict(z)
    for name,xx,zz in [('generic',xd,xq),('adaptive',np.c_[xd,inner['sup']],np.c_[xq,new['sup']])]:
        correction=predict(name,xx,(y[j]-inner['r'][:,2]).clip(-30,30),zz,False)
        out[name]=(out['K']+correction.clip(-8,8)).clip(0,100)
    # Same calibration rows, feature counts and parameters for both point predictors.
    for label,base,prob in [('A','adaptive','Kprob'),('S','ST','STprob')]:
        state=np.c_[out[base],out[prob],new['r'][:,3:5],xq[:,7]]
        for kind,X in [('b',state),('f',np.c_[state,new['sup']])]:
            for target,t in [('bad',abs(y[c]-out[base][:n])>20),('hi',y[c]>=80),('lo',y[c]<50)]:
                key=label+kind+target
                out[key]=predict(key,X[:n],t,X,True)
            out[label+kind+'util']=out[label+kind+'hi']-.5*out[label+kind+'lo']
    out['RFcls']=classifier(a,q,k)
    assert all(np.isfinite(v).all() and len(v)==len(q) for v in out.values())
    cache(O/('state_'+k+'.npz'),idx=q,support=new['sup'],heads=new['r'],rob=new['rob'],**pars)
    cache(fn,**out)
    print(k,'dev',len(a),'cal',n,'test',len(b),'seconds',round(time.time()-tic,2),flush=True)
def seal():
    lock={}
    for k in tasks:
        for prefix in ('inner','state','dec'):
            f=O/(prefix+'_'+k+'.npz')
            lock[f.name]=digest(f)
    save(D/'lock.json',dict(signature=sign,parent=read(D/'protocol.json')['parent'],upstream=digest(src/'verification.json'),pools=digest(src/'splits.json'),fitfiles=lock,outer=len(tasks),inner=4*len(tasks),cross_group_overlap=0))
if __name__=='__main__':
    names=sorted(tasks,key=lambda name: (not name.startswith('recipe_'),name))
    with threadpool_limits(limits=1):
        for k in names:
            if len(sys.argv)==1 or k in sys.argv[1:]:process(k)
    if len(sys.argv)==1:seal()
