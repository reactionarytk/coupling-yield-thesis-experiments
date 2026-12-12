"""P1 banks and final estimators. Holdout labels are not used here."""
from rsay import *
import audit as db
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier
from xgboost import XGBRegressor,XGBClassifier
from phase2_calibration import predictor

def forest_weights(model,x,v):
    # Reproduce sklearn bootstrap multiplicities; leaf ids unique across trees.
    A=model.apply(x); B=model.apply(v)
    n,t=A.shape
    bins=np.arange(t)*int(max(A.max(),B.max())+1)
    sa=np.stack([np.bincount(idx,minlength=n) for idx in model.estimators_samples_],axis=1)
    def inv(leaf,w):
        z=sp.csr_matrix((w.ravel().astype(float),((leaf+bins).ravel(),np.repeat(np.arange(len(leaf)),t))),
                        shape=(int(bins[-1]+bins[1]),len(leaf)))
        z.eliminate_zeros()
        return z
    q=inv(A,sa)
    w=inv(B,np.ones(B.shape)).T@sp.diags(1/np.maximum(q.sum(1).A1,1)/t)@q
    assert w.min()>=0 and np.allclose(w.sum(1),1)
    return w.tocsr()
def distribution(w,y):
    grid,indices=np.unique(y,return_inverse=True)
    m=w@sp.csr_matrix((np.ones(len(y)),(np.arange(len(y)),indices)),shape=(len(y),len(grid)))
    mass=m.toarray()
    mass/=mass.sum(1,keepdims=True)
    f=mass.cumsum(axis=1)
    f[:,-1]=1
    return grid,f
def quant(grid,f,q):
    return grid[(f>=q-1e-12).argmax(1)]
def p80(grid,f):
    j=np.searchsorted(grid,80,side='left')
    return 1-f[:,j-1] if j else np.ones(len(f))
def train(task):
    key,i,a,b=task
    name=f'p1/pred/{key}-{i}.pkl'
    if (P/name).exists():return
    seed=524+100*int(key[-1])+i
    data={}; models={}
    flags=db.info(task)
    tc,vc,_=condition_matrices(db.rows,a,b,True)
    both=np.r_[a,b]; n=len(a)
    x=sp.hstack((db.whole[both],sp.vstack([tc,vc])),format='csr')
    u=sp.hstack([db.mats[f'L0{s}0'][both] for s in range(2)],format='csr')
    mask=flags[both,2].astype('f')
    site=sp.hstack((x,u.multiply(mask[:,None]),sp.csr_matrix(mask[:,None])),format='csr')
    y=db.y[a]
    def one(label,z,model,binary=False,qrf=False):
        v=z[n:]; t=z[:n]
        model.fit(t,(y>=80).astype(int) if binary else y)
        if not i:models[label]=model
        if binary:data[label]=model.predict_proba(v)[:,1]
        else:data[label]=model.predict(v).clip(0,100)
        if qrf:
            w=forest_weights(model,t,v)
            assert np.allclose(w@y,data[label])
            tag=label[3:]
            data['Qmean'+tag]=data[label]
            grid,f=distribution(w,y)
            data['Qmed'+tag]=quant(grid,f,.5)
            data['P80'+tag]=p80(grid,f)
            if i==0 or tag=='':data['weights'+tag]=w.astype('f')
    def rf(j,cls=False):
        nt,mf,m=CFG['p1']['rf_grid'][j]
        return (RandomForestClassifier if cls else RandomForestRegressor)(n_estimators=nt,min_samples_leaf=mf,max_features=m,n_jobs=1,random_state=seed)
    def xgb(j,cls=False):
        nt,d=CFG['p1']['xgb_grid'][j]
        return (XGBClassifier if cls else XGBRegressor)(n_estimators=nt,max_depth=d,learning_rate=.1,max_bin=32,
            colsample_bytree=.65,n_jobs=1,random_state=seed,tree_method='hist')
    one('rf0',x,rf(0),qrf=True)
    if i<=4:
        one('rf0L',site,rf(0),qrf=True)
        for suf,z in [('',x),('L',site)]:
            one('rf1'+suf,z,rf(1))
            for j in range(2):one('xgb'+str(j)+suf,z,xgb(j))
            if not i:one('historical'+suf,z,predictor('rf',seed).set_params(n_jobs=1))
        dz=sp.hstack([drfp[both],sp.vstack([tc,vc])],format='csr')
        for j in range(2):one('drfp'+str(j),dz,xgb(j))
        if not i:
            one('RFclass',x,rf(0,True),True)
            one('XGBclass',x,xgb(0,True),True)
            tr,v,_,_=db.supports(task)
            sup=sp.hstack((x,sp.csr_matrix(np.vstack((tr,v)))),format='csr')
            one('RFsupport',sup,rf(0))
            one('XGBsupport',sup,xgb(0))
            put('p1/models/'+key+'.pkl',models)
    put(name,data)
    print('P1',key,i,flush=True)
def report():
    vals=[]
    for key,(_,_,_,_,banks) in db.plans.items():
        scores={}
        for i,(a,b) in enumerate(banks,1):
            for label,p in get(f'p1/pred/{key}-{i}.pkl').items():
                if label.startswith(('weights','P80')):continue
                scores.setdefault(label,[]).extend(abs(db.y[b]-p))
        choice={}
        for tag in ('rf','xgb','drfp'):
            for suffix in ([''] if tag=='drfp' else ['','L']):
                choice[{'rf':'RF','xgb':'XGB','drfp':'DRFP'}[tag]+suffix]=min([tag+str(j)+suffix for j in range(2)],key=lambda l:np.mean(scores[l]))
        put('p1/choice/'+key+'.pkl',choice)
        for model,e in scores.items():
            vals.append(dict(key=key,model=model,n=len(e),dev_MAE=np.mean(e),selected=model in choice.values()))
    t=pd.DataFrame(vals)
    t.to_csv('p1_tuning.csv',index=False)
    from figures import chart
    t['split']=t.key.str[:-2]
    chart(t[t.model.isin(['rf0','rf1','xgb0','xgb1','Qmed'])].pivot_table(index='split',columns='model',values='dev_MAE'),
          'Development OOF performance before model selection','MAE (percentage points)','p1.png')
def main():
    global drfp
    db.setup()
    drfp=get('p1/drfp.pkl')
    jobs=list(tasks(db.plans,True))
    parallel(train,sorted(jobs,key=lambda j:j[1]))
    report()
if __name__=='__main__':main()
