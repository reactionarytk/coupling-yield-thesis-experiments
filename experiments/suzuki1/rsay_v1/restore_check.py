from nested import archived
"""Replay public protocol against a private archive restored in a new location."""
from forest import *

def design(task):
    key,i,a,b=task
    tc,vc,_=condition_matrices(db.rows,a,b,True)
    ab=np.r_[a,b]
    mask=db.info(task)[ab,2].astype('f')
    cond=sp.vstack([tc,vc])
    x=sp.hstack([db.whole[ab],cond],format='csr')
    u=sp.hstack([db.mats[f'L0{s}0'][ab] for s in range(2)],format='csr')
    site=sp.hstack([x,u.multiply(mask[:,None]),sp.csr_matrix(mask[:,None])],format='csr')
    return x,site,cond

def replay(task,include_drfp=True):
    key,i,a,b=task
    x,site,cond=design(task)
    n=len(a)
    models=get('p1/models/'+key+'.pkl')
    tr,v,_,_=db.supports(task)
    sup=sp.hstack([x,sp.csr_matrix(np.vstack([tr,v]))],format='csr')
    if include_drfp:
        z=sp.hstack([get('p1/drfp.pkl')[np.r_[a,b]],cond],format='csr')
    pred={}
    for name,m in models.items():
        if name.startswith('drfp') and not include_drfp:continue
        X=z if name.startswith('drfp') else sup if name.endswith('support') else site if name.endswith('L') else x
        pred[name]=m.predict_proba(X[n:])[:,1] if name.endswith('class') else m.predict(X[n:]).clip(0,100)
        if name in ('rf0','rf0L'):
            w=forest_weights(m,X[:n],X[n:])
            suf=name[3:]
            assert np.allclose(w@db.y[a],pred[name])
            pred['weights'+suf]=w.astype('f')
            grid,G=distribution(w,db.y[a])
            pred['Qmed'+suf]=quant(grid,G,.5)
            pred['P80'+suf]=p80(grid,G)
            pred['Qmean'+suf]=pred[name]
    return pred

def audit_all():
    plans=db.setup()
    d=Chemistry(HERE.parents[2],Path(os.environ['SUZUKI1_INPUT_DIR']).parent)
    ref=json.loads((HERE/'data_audit.json').read_text())
    assert all(ref[k]==d.audit[k] for k in d.audit)
    assert np.array_equal(db.ids,d.ids) and np.array_equal(db.y,d.y)
    assert (d.structure!=db.whole).nnz==0
    assert sha(MAN)==ref['verified_manifest_sha256'] and SIG==ref['protocol_sha256']
    for key,(a,c,b,g,banks) in plans.items():
        m=next(r for r in MAN if r['protocol']==key[:-2] and r['fold']==int(key[-1]))
        for tag,idx in zip(('development','calibration','test'),(a,c,b)):
            assert sha(db.ids[idx].tolist())==m[tag+'_sha256']
        for (u,v),bm in zip(banks,m['inner']):
            assert sha(db.ids[u].tolist())==bm['fit_sha256'] and sha(db.ids[v].tolist())==bm['validate_sha256']
        pred=replay((key,0,a,b))
        refp=get(f'p1/pred/{key}-0.pkl')
        for name,x in pred.items():
            if sp.issparse(x):assert (x!=refp[name]).nnz==0
            else:assert np.allclose(x,refp[name],atol=1e-6), (key,name)
        print('verified',key,len(pred),flush=True)
    for task in archived(plans):db.info(task)

if __name__=='__main__':audit_all()
