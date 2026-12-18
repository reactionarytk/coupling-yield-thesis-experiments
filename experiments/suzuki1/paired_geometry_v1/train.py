"""Frozen fold-level evaluation. Only development labels are passed to fit."""
import time,sys,os,json,hashlib
import numpy as np
from scipy import sparse as sp
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction import DictVectorizer
from xgboost import XGBRegressor
from geometry import HERE, out, whole, mats, ids, plans, rows, y, roles, digest, save, p, boundaries
cfg=json.loads((HERE/'protocol.json').read_text(encoding='utf8'))
quality=json.loads((HERE/'quality.json').read_text(encoding='utf8'))
assert digest(out/'features.npz')==quality['features_sha256']
with np.load(out/'features.npz') as f:
    assert np.array_equal(f['ids'],ids)
    feat,available,unique,kinds,st=[f[k] for k in ['feat','common','unique','kinds','status']]
stamp=hashlib.sha256(''.join(digest(HERE/s) for s in ['protocol.json','train.py','geometry.py','quality.json']).encode()).hexdigest()
n_jobs=int(os.environ.get('PG_THREADS','6'))
def join(*x):return sp.hstack(x,format='csr',dtype=np.float32)
def block(xx):
    # Explicit zeros on scalar features so sparse boosting treats zero as measured.
    x=np.asarray(xx,'f',order='C')
    n,d=x.shape
    return sp.csr_matrix((x.ravel(),np.tile(np.arange(d),n),np.arange(n+1)*d),shape=x.shape)
def design(key,bank,a,b):
    flag=roles(key,bank,a,b)&unique
    fit=available & flag
    ij=np.r_[a,b]
    enc=DictVectorizer(dtype=np.float32).fit([rows[j]['typed'] for j in a])
    temp=np.array([rows[j]['temperature'][:-1] for j in ij],dtype='f')
    base=join(whole[ij],enc.transform([rows[j]['typed'] for j in ij]),block(temp))
    local=join(mats['L000'][ij],mats['L100'][ij]).multiply(flag[ij,None])
    local.eliminate_zeros()
    B1=join(base,local,block(flag[ij,None]))
    return base,B1,flag[ij],fit[ij]
def predict(model,seed,xx,n,target):
    pars=cfg['models'][model]
    if model=='RF':
        estimator=RandomForestRegressor(**pars,random_state=seed,n_jobs=n_jobs)
        X=xx.toarray(order='F')
    else:
        estimator=XGBRegressor(**pars,random_state=seed,n_jobs=n_jobs)
        X=xx
    assert n==len(target)
    return estimator.fit(X[:n],target).predict(X[n:]).clip(0,100)
def task(key,bank,a,b,model):
    tag=f'fit_{key}_{bank}_{model}.npz'
    if (out/tag).exists():
        with np.load(out/tag) as prev:assert str(prev['stamp'])==stamp and np.array_equal(prev['b'],b)
        return
    start=time.time()
    base,site,valid,ok=design(key,bank,a,b)
    ij=np.r_[a,b];use=ij[ok];n=int(ok[:len(a)].sum())
    use_b=ok[len(a):];has=valid[len(a):]
    assert np.array_equal(use[:n],a[ok[:len(a)]])
    z=site[ok]
    seeds=cfg['seeds']['inner' if bank else 'outer']
    result=[]
    for seed in seeds:
        if bank:
            # Fallback predictions cancel in paired improvement. Never substitute a label.
            base_pred=fallback=np.full(len(b),np.nan)
        else:
            base_pred=predict(model,seed,base,len(a),y[a])
            fallback=np.where(has,predict(model,seed,site,len(a),y[a]),base_pred)
        arms=[base_pred,fallback]
        for q in (0,1):
            for rel in (0,1):
                add=feat[use,q].copy()
                if not rel:add[:,-2:]=0
                pred=fallback.copy()
                pred[use_b]=predict(model,seed,join(z,block(add)),n,y[use[:n]])
                assert np.isfinite(pred[use_b]).all()
                arms.append(pred)
        result.append(arms)
    predictions=np.array(result)
    assert bank or np.isfinite(predictions).all()
    known=[set(p[j][d] for j in a) for d in (0,1)]
    seen=np.array([sum(s in q for s,q in zip(p[j],known)) for j in b])
    save(tag,stamp=stamp,pred=predictions,a=a,b=b,eligible=use_b,fit_rows=use[:n],has=has,seen=seen,elapsed=time.time()-start)
    print(key,bank,model,'rows',n,int(use_b.sum()),'sec',round(time.time()-start,2),flush=True)
if __name__=='__main__':
    boundaries()
    for mode in sys.argv[1:]:
        for key,(tr,c,v,g,banks) in sorted(plans.items(),key=lambda kv:(not kv[0].startswith('product_'),kv[0])):
            for bank,(a,b) in (enumerate(banks,1) if mode=='inner' else [(0,(tr,v))]):
                assert mode in ('inner','outer')
                for model in ('RF','XGB'):task(key,bank,a,b,model)
