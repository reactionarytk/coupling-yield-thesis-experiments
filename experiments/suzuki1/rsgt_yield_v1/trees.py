"""Matched extra-input tree baselines, trained on development only."""
import experiment as t
from experiment import *
from phase2_calibration import predictor
from xgboost import XGBRegressor
import joblib
def pooled(r):
    ns,x,e,b,se,rbf,p,m,cen,fp,ed,att=r
    feats=[]
    for j in range(3):
        lo=sum(ns[:j]);hi=lo+ns[j]
        a=x[lo:hi,24:];u=b[(e[:,0]>=lo)&(e[:,0]<hi),7:11]
        v=rbf[(se[:,0]>=lo)&(se[:,0]<hi)]
        for z in [a,u,v]:
            feats.extend(np.r_[z.mean(0),z.std(0)] if len(z) else np.zeros(2*z.shape[1]))
    return np.array(feats,'f')
def one(k):
    a,cal,b,g,_=t.plans[k];assert not set(g[a])&set(g[np.r_[cal,b]])
    dest=ROOT/'extra'/f'{k}.joblib'
    if dest.exists():return
    u,v,_=condition_matrices(t.rows,a,b,True)
    idx=np.r_[a,b];flags=db.info((k,0,a,b))
    extra=np.stack([np.r_[d[9].ravel(),d[10],np.array([d[1][p,24] for p in d[8][:2]])]*(flags[j,2] and d[10][-1]>0) for j in idx for d in [t.data[j]]])
    z=sp.hstack((db.whole[idx],sp.vstack([u,v]),sp.csr_matrix(agg[idx]),sp.csr_matrix(extra)),format='csr',dtype='f')
    seed=524+100*int(k[-1])
    models={'RFplus':predictor('rf',seed).set_params(n_jobs=1),
            'XGBplus':XGBRegressor(n_estimators=150,max_depth=5,learning_rate=.1,max_bin=32,colsample_bytree=.65,
                               n_jobs=1,random_state=seed,tree_method='hist')}
    data={}
    for name,obj in models.items():
        st=time.time()
        obj.fit(z[:len(a)],t.y[a]);fit=time.time()-st
        st=time.time();pred=obj.predict(z[len(a):]).clip(0,100)
        data[name]=(obj,pred,fit,time.time()-st)
    joblib.dump((b,data,z[len(a):]),dest.with_suffix('.tmp'),compress=2)
    dest.with_suffix('.tmp').replace(dest)
    print(k,flush=True)
if __name__=='__main__':
    init()
    (ROOT/'extra').mkdir(exist_ok=True)
    agg=np.stack(list(map(pooled,t.data)))
    for k in t.plans:one(k)
