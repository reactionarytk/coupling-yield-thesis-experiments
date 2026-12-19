"""Verify budget ties and threshold endpoints, re-fit secondary layers with masked test labels."""
import fit_td as td
from score_td import picks,order,verified
from fit_td import load,save,checks,np,st,D,tasks,y,make_pipeline,StandardScaler,LogisticRegression,Ridge
def examples():
    # An 80% yield belongs in the positive class, including under the cumulative-distribution head.
    raw=np.array([0.,49.999,50.,79.99,80.,80.01,100.])
    assert np.array_equal(st.heads(st.outputs(raw))[:,5],(raw>=80).astype(float))
    assert (raw<50).sum()==2
    d={'f':np.repeat(np.arange(1,6),15),'idx':np.arange(75),'t':np.ones(75)}
    a=picks(d,'t',.1)
    rng=np.random.default_rng(222)
    p=rng.permutation(75)
    b=picks({k:z[p] for k,z in d.items()},'t',.1)
    assert np.array_equal(a[p],b) and a.sum()==10
    # Compare weighted boundary handling against literal row replication.
    for ratio in [.05,.10,.20]:
        for _ in range(100):
            v=rng.integers(0,4,75)
            ix=order(v,d['idx']);w=rng.integers(0,6,75)
            n=round(w.sum()*ratio)
            explicit=np.bincount(np.repeat(ix,w[ix])[:n],minlength=75)
            compressed=np.minimum(w[ix],np.maximum(0,n-np.cumsum(w[ix])+w[ix]))
            assert np.array_equal(explicit[ix],compressed)
def replay(k):
    a,c,b,g,cv=checks(k)
    q=np.r_[c,b];n=len(c)
    truth=y.copy();truth[b]=np.nan
    assert np.isfinite(truth[np.r_[a,c]]).all()
    inner=load('inner_'+k);state=load('state_'+k);pred=load('dec_'+k)
    prev=load('test_'+k,True);dev=load('dev_'+k,True)
    assert np.array_equal(np.r_[c,b],state['idx']) and np.array_equal(pred['idx'],state['idx'])
    for key in ['ST','STprob','J','W','RF','novel']:assert np.array_equal(pred[key],prev[key])
    assert np.array_equal(pred['K'],state['heads'][:,2]) and np.array_equal(pred['Kprob'],state['heads'][:,5])
    # Use only independent OOF base values for point correction.
    j=dev['idx'];refs=['S','J','W']
    xd=td.basic(inner['r'],inner['rob'],dev['z'][:,[st.schema.index(s) for s in refs],2])
    xq=td.basic(state['heads'],state['rob'],np.stack([prev[s] for s in refs],axis=1))
    for name,u,v in [('generic',xd,xq),('adaptive',np.c_[xd,inner['sup']],np.c_[xq,state['support']])]:
        z=make_pipeline(StandardScaler(),Ridge(alpha=200)).fit(u,(truth[j]-inner['r'][:,2]).clip(-30,30))
        check=(pred['K']+z.predict(v).clip(-8,8)).clip(0,100)
        assert np.allclose(check,pred[name],rtol=0,atol=1e-7)
    for label,point,prob in [('A','adaptive','Kprob'),('S','ST','STprob')]:
        base=np.c_[pred[point],pred[prob],state['heads'][:,3:5],xq[:,7]]
        for kind,X in [('b',base),('f',np.c_[base,state['support']])]:
            for tag,t in [('bad',np.abs(truth[c]-pred[point][:n])>20),('hi',truth[c]>=80),('lo',truth[c]<50)]:
                model=make_pipeline(StandardScaler(),LogisticRegression(C=.05,max_iter=1000)).fit(X[:n],t)
                z=model.predict_proba(X[n:])[:,1]
                assert np.allclose(z,pred[label+kind+tag][n:],atol=1e-7,rtol=0)
            assert np.allclose(pred[label+kind+'util'],pred[label+kind+'hi']-.5*pred[label+kind+'lo'])
if __name__=='__main__':
    import sys
    examples()
    if len(sys.argv)>1:
        for k in sys.argv[1:]:replay(k)
        print('fixture and partial replay passed')
    else:
        verified()
        for k in tasks:replay(k)
        save(D/'checks.json',dict(eligible=len(y),clean=int(td.co.keep.sum()),passed=len(tasks),independent_calibration_refits=12*len(tasks),
             masked_outer_point_correction_refits=2*len(tasks),literal_rank_checks=300,threshold_80_inclusive=True,
             bounds_verified=True,limit='Masked replay conditional on frozen base outputs. No new validation cohort or re-training of legacy models.'))
        print('All independent recomputations passed.')
