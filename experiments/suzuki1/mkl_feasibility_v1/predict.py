"""Inference only. No test labels passed to any fitting routine."""
from freeze import *
def all_locked():
    j=read(D/'development_lock.json')
    assert j['signature']==SIG and len(j['training'])==30
    for k in keys():
        assert digest(O/('train_'+k+'.npz'))==j['training'][k]
    return j
def one(k):
    out=O/('test_'+k+'.npz')
    if out.exists():
        z=load(out)
        assert z['inference']==digest(Path(__file__))
        return
    a,c,b,g,cv=checks(k)
    a=a[np.argsort(ids[a])]
    z=load(O/('train_'+k+'.npz'))
    assert td.gm.sha(ids[a])==z['dev']
    hist=td.O/('dec_'+k+'.npz')
    assert digest(hist)==L['fitfiles'][hist.name]
    prev=td.load('dec_'+k)
    assert np.array_equal(prev['idx'],np.r_[c,b])
    r={n:prev[n][len(c):] for n in ['K','Kadd','ST','RF']}
    n=len(a);X=parts(a,np.r_[a,b]);Y=T(st.outputs(td.y[a]))
    if k.startswith('recipe_'):assert int(X[4][n:].count_nonzero())==0
    for label in names:
        mode='Add6' if label in ['Kadd','EqAdd'] else 'MKL6'
        if label in ('K','Kadd'):w=[T(P['old'])]
        elif label in ('Eq6','EqAdd'):w=[T([1/6]*6)]
        else:mode=label;w=[T(j) for j in config(z,mode)]
        K=kernel(X,w,mode)
        assert (K[:n]-K[:n].T).abs().max()<1e-6
        raw,coef,chol=solve(K[:n],K[n:],Y)
        pred=readout(raw).cpu().numpy()
        assert np.isfinite(pred).all() and np.max(np.abs(pred-st.heads(raw.cpu().numpy())[:,2]))<1.e-8
        if label in r:
            r['error_'+label]=abs(pred-r[label]).max()
            r['maediff_'+label]=abs(pred-r[label]).mean()
            assert r['maediff_'+label]<.001 and r['error_'+label]<.10,(k,label,r['maediff_'+label],r['error_'+label])
        else:r[label]=pred
    atomic(out,idx=b,**r,inference=digest(Path(__file__)))
    print('complete',k,flush=True)
if __name__=='__main__':
    all_locked()
    for k in keys():one(k)
    td.save(D/'prediction_lock.json',dict(sig=SIG,inference=digest(Path(__file__)),files={k:digest(O/('test_'+k+'.npz')) for k in keys()}))
