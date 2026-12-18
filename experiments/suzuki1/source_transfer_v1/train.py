"""Frozen development and inference. Run with BLAS thread count 1 and private checkpoint roots."""
from audit import *
from fit import predict,heads,outputs
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score
from scipy.sparse import hstack,csr_matrix
from threadpoolctl import threadpool_limits
import time,unicodedata
def encode(z):
    code={}
    return np.array([code.setdefault(s,len(code)) for s in z])
def buckets(g,n,rng):
    v,inv,ct=np.unique(g,return_inverse=True,return_counts=True)
    priority=np.lexsort((rng.random(len(v)),-ct))
    out=np.zeros(len(v),int);counts=np.zeros(n,int)
    for c in priority:
        a=np.argmin(counts);counts[a]+=ct[c];out[c]=a
    return out[inv]
def inputs():
    tasks=dict(plans)
    order=np.argsort(ids);blocks=np.zeros(len(y),int)
    for a,b in zip(order,order[1:]):
        blocks[b]=blocks[a]+int(condkeys[a]!=condkeys[b] and sc[a]!=sc[b])
    for off,(protocol,g) in enumerate([('recipe',encode(condkeys)),('block',blocks),('random',np.arange(len(y)))]):
        rng=np.random.default_rng(524+off);fold=buckets(g,5,rng)
        for j in range(5):
            tr=np.flatnonzero(fold!=j);te=np.flatnonzero(fold==j)
            outer=buckets(g[tr],5,rng);cal=tr[outer==0];a=tr[outer>0]
            jj=buckets(g[a],4,rng)
            tasks[protocol+'_'+str(j+1)]=(a,cal,te,g,[(a[jj!=i],a[jj==i]) for i in range(4)])
    return tasks
tasks=inputs()
def check():
    info={};spl=[]
    for k,(a,c,b,g,cv) in tasks.items():
        assert not set(g[a])&(set(g[c])|set(g[b])) and not set(g[c])&set(g[b])
        assert sorted(np.concatenate([s for _,s in cv]))==sorted(a)
        for u,v in cv:
            assert set(g[u]).isdisjoint(g[v]) and sorted(np.r_[u,v])==sorted(a)
        info[k]=dict(dev=sha(ids[a]),cal=sha(ids[c]),test=sha(ids[b]),inner=[[sha(ids[u]),sha(ids[v])] for u,v in cv])
        spl.append(dict(protocol=k[:-2],fold=k[-1],dev=len(a),cal=len(c),test=len(b),groups=len(set(g[b])),
                 recipe_shared=np.isin(recipe[b],recipe[a]).sum(),pair_shared=np.isin(paircode[b],paircode[a]).sum(),
                 scaffold_shared=np.isin(scf[b],scf[a]).sum()))
    for name in set(k[:-2] for k in tasks):
        test=np.concatenate([v[2] for k,v in tasks.items() if k[:-2]==name])
        assert len(test)==len(set(test))==(4623 if name in ('boryl_unseen','leaving_unseen') else 4627)
    assert all(v['recipe_shared']==0 for v in spl if v['protocol']=='recipe')
    log('splits',info);write('split_summary',spl)
def normalize(q):
    t=unicodedata.normalize('NFKC',q).casefold().strip()
    t=re.sub(r'[\s\-‐‑–]+','',t)
    return t.replace('caesium','cesium').replace('sulph','sulf')
recipe=encode(condkeys);paircode=encode(p);scf=encode(sc)
tokens=[{normalize(s) for s in z[0]} for z in condkeys]
reagent=encode([tuple(sorted(s)) for s in tokens])
u=list(dict.fromkeys(tuple(sorted(s)) for s in tokens))
jac=np.array([[len(set(a)&set(b))/max(1,len(set(a)|set(b))) for a in u] for b in u],dtype='f')
temp=np.array([r['temperature'][0] for r in rows],dtype='f')
typ=encode([r['temperature'][-1] for r in rows])
ok=np.array([r['temperature'][-1] not in ('missing','unparsed') for r in rows])
slot=np.array([[bool(z[0]),bool(z[1]),bool(z[2]),ok[i]] for i,z in enumerate(condkeys)])
role0=encode(keys['boron']);role1=encode(keys['leaving'])
schema=['S','add','J','J65','exact','U','U65','V','W','W65','Z']
def bank(a,b):
    ind=np.r_[a,b];n=len(a)
    def sim(q):return mat(q)[np.ix_(ind,a)]
    A,B,P,C=[sim(q) for q in 'ABPC'];S=.30*A+.30*B+.40*P
    R=(recipe[ind,None]==recipe[None,a]).astype('f')
    N=jac[np.ix_(reagent[ind],reagent[a])]
    T=np.exp(-5*np.abs(temp[ind,None]-temp[None,a]))*ok[ind,None]*ok[None,a]*(typ[ind,None]==typ[None,a])
    Hc=.5*C+.25*R+.15*N+.10*T
    AB=A*B
    def joint(t):return .3*S+.15*t+.4*S*t+.15*AB
    J=joint(C);U=joint(Hc);W=.35*U+.35*S*Hc+.15*S*R+.15*AB*Hc
    target=outputs(y[a]);vals=[]
    def append(M,second=False):
        for s in ([.12,.65] if second else [.12]):vals.append(heads(predict(M,s,target,n)))
    append(S);append(.65*S+.35*C);append(J,True);append(joint(.5*C+.5*R))
    append(U,True);append(.3*S+.15*Hc+.2*(A+B)*Hc+.15*AB)
    append(W,True);append(.55*U+.45*U*U)
    v=np.stack(vals,axis=1)
    assert v.shape==(len(b),len(schema),6) and np.isfinite(v).all()
    mx=lambda x:x[n:].max(1)
    basic=np.column_stack([mx(A),mx(B),mx(P),mx(C),mx(J),v[:,:,0].std(1),v[:,2,0],v[:,2,3],v[:,2,5],slot[b]])
    count=R[n:].sum(1)
    richer=np.column_stack([np.log1p(count),count==0,mx(Hc),mx(N),mx(S*R),mx(U),
         *[np.log1p((R[n:]*(t[b,None]==t[None,a])).sum(1)) for t in [role0,role1]]])
    return v,basic,richer
def greedy(v,loss):
    z=np.zeros(len(v));ix=[]
    for j in range(12):
        k=int(np.argmin(loss((z[:,None]+v)/(1+j))))
        ix.append(k);z+=v[:,k]
    return ix
def choose(v,t):
    p=v[:,:,:3].reshape(len(t),-1);h=v[:,:,5];label=t>=80
    return dict(MAE=greedy(p,lambda x:abs(x-t[:,None]).mean(0)),
         MSE=greedy(p,lambda x:np.square(x-t[:,None]).mean(0)),
         prob=greedy(h,lambda x:np.square(x-label[:,None]).mean(0)),
         AP=greedy(h,lambda x:[-average_precision_score(label,w) for w in x.T]))
def rf(a,q,k):
    enc=DictVectorizer(dtype=np.float32).fit([rows[i]['typed'] for i in a])
    def xx(a):
        c=[rows[i] for i in a]
        h=enc.transform([r['typed'] for r in c])
        unk=[[any(x.startswith(f+'=') and x not in enc.vocabulary_ for x in r['typed'])
            for f in ('Reagent','CatalystSMILES','SolventSMILES')] for r in c]
        return hstack([gm.whole[a],h,csr_matrix(np.array([r['temperature'][:-1] for r in c],dtype='f')),csr_matrix(np.array(unk,dtype='f'))],format='csr')
    m=RandomForestRegressor(n_estimators=100,min_samples_leaf=2,max_features=.3,random_state=524+100*int(k[-1]),n_jobs=1)
    return m.fit(xx(a),y[a]).predict(xx(q))
def process(k,outer):
    a,c,b,g,banks=tasks[k]
    sig=hashlib.sha256(''.join(digest(D/q) for q in ['protocol.json','audit.py','train.py','splits.json']).encode()).hexdigest()
    tag='out_' if outer else 'dev_'
    if (H/(tag+k+'.npz')).exists():
        assert str(read(tag+k)['sig'])==sig
        return
    tm=time.time()
    if not outer:
        allparts=[bank(u,v) for u,v in banks]
        v,x,z=map(np.vstack,zip(*allparts))
        q=np.concatenate([b0 for a0,b0 in banks])
        assert set(q)==set(a) and not set(g[q])&(set(g[c])|set(g[b]))
        save(tag+k,sig=sig,q=q,x=x,z=z,v=v,**choose(v,y[q]))
    else:
        dev=read('dev_'+k);assert str(dev['sig'])==sig
        w=load('decisions')[k];q=np.r_[c,b]
        vals,x,z=bank(a,q)
        res={name:vals[:,j,2] for j,name in enumerate(schema)}
        for name,cols in w.items():
            assert np.array_equal(dev[name],cols)
            full=vals[:,:,:3].reshape(len(q),-1) if name in ('MAE','MSE') else vals[:,:,5]
            res[name]=full[:,cols].mean(1)
        target=abs(dev['v'][:,2,0]-y[dev['q']])
        for name,a1,b1 in [('basic',dev['x'],x),('risk',np.c_[dev['x'],dev['z']],np.c_[x,z])]:
            m=make_pipeline(StandardScaler(),Ridge(alpha=100)).fit(a1,target)
            res[name]=m.predict(b1).clip(3,100)
        if k in plans:
            from history import read_archive
            old=read_archive(k)
            for name in ['historical','F2','F4']:
                r=old['all',name];assert np.array_equal(r.idx,b)
                res['RF' if name=='historical' else name]=r.point.values
                if name=='F2':res['F2prob']=r.score.values
            by0=by.get('locked_'+k);res['BY']=by0['ens'];res['BYprob']=by0['high']
            assert np.allclose(res['J'][len(c):],by0['m_joint0'],atol=1e-4)
        else:res['RF']=rf(a,b,k)
        save(tag+k,sig=sig,idx=q,novel=z[:,1].astype(bool),**res)
    print(k,tag,round(time.time()-tm,1),flush=True)
def seal():
    w={}
    for k in tasks:
        d=read('dev_'+k)
        w[k]={name:d[name].tolist() for name in ['MAE','MSE','prob','AP']}
    log('decisions',w)
if __name__=='__main__':
    cmd=sys.argv[1]
    with threadpool_limits(limits=1):
        if cmd=='check':check()
        elif cmd=='seal':seal()
        else:
            assert cmd in ('dev','out')
            start,step=map(int,sys.argv[2:4])
            for k in list(tasks)[start::step]:process(k,cmd=='out')
