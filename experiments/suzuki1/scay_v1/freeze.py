"""Freeze every candidate estimate before outer scoring. No test outcomes here."""
from adaptive import *
def matched(d,a,ok):
    d=d.copy()
    b=d.idx.values
    good=ok&(db.centers[:,:,1]>=0).all(1)
    u=a[good[a]]
    assert (db.centers[good,:,0]!=db.centers[good,:,1]).all()
    d['matched']=good[b].astype(float)
    for s in (0,1):
        for j,prefix in [(0,'correct'),(1,'wrong')]:
            sim=db.sub('L0'+str(s)+str(j),b,u)
            d[prefix+str(s)]=np.where(good[b],sim.max(1),-1)
    return d
def freeze(k):
    a,c,b,g,banks=db.plans[k]
    dec=read('p4/decisions.pkl')
    dec=dec[dec.key==k].set_index('estimate')
    dev=development(k)
    z=read(f'p0/{k}.pkl')
    cal=with_y(z['cal'])
    te=z['test'].copy()
    assert not {'y','A','error'}&set(te.columns)
    params=read(f'p3/{k}.pkl')
    locks=read(f'p2/{k}.pkl')
    results={};models={};diagnostics=[]
    for sel in sensitivity:
        q=pick(te,sel)
        assert np.array_equal(q.id,locks['test'][sel,.1])
        preds={}
        for m in names:
            for tag,yhat in simple(q,params[sel],m).items():
                preds[m,tag]=yhat
        results[sel]=(q.idx.values,preds)
    idx,preds=results['RF']
    tr=stack(pick(t) for t in dev)
    ca=pick(cal)
    q=pick(te)
    for m,r in dec.iterrows():
        preds[m,'policy']=preds[m,'C2']
        if not r.trigger:continue
        def fit_one(tag,arm,train,shift,test,mode='B0'):
            obj=fit_shape(train,m,arm,mode)
            values,adj,info=apply_shape(obj,shift,test)
            models[m,tag]=(obj,adj)
            preds[m,tag]=values
            diagnostics.append(dict(key=k,estimate=m,method=tag,lib=len(train),cal=len(shift),n=len(test),
                matched=int(test.matched.sum()) if 'matched' in test else np.nan,
                **{col:np.mean(vec) for col,vec in info.items()}))
        for arm in ['A1','A2',r.kernel,'A3_raw']:
            fit_one(arm if arm!=r.kernel else 'A3',arm,tr,ca,q)
        if r.selected!='A0':
            preds[m,'policy']=preds[m,'A3' if r.selected.startswith('A3') else r.selected]
        if r.P5:
            t=stack(matched(pick(d),u,db.info((k,i,u,v))[:,2]) for i,(d,(u,v)) in enumerate(zip(dev,banks),1))
            ca2=matched(ca,a,z['cal_weights_flags'][2][:,2])
            q2=matched(q,a,db.info((k,0,a,b))[:,2])
            assert np.array_equal(tr.idx,t.idx) and np.array_equal(q.idx,q2.idx)
            for mode in ['B0','B1','B2','B3','B4']:
                fit_one(mode,'A3_raw' if mode=='B4' else r.kernel,t,ca2,q2,mode)
            assert np.allclose(preds[m,'B0'],preds[m,'A3'])
            save(f'p5/support_{k}.pkl',(t,ca2,q2))
    for ids,arms_ in results.values():
        for pred in arms_.values():
            assert len(pred)==len(ids) and np.all((pred>=0)&(pred<=100))
    save('p5/'+k+'.pkl',dict(results=results,models=models))
    return diagnostics
if __name__=='__main__':
    plans=setup()
    d=pd.DataFrame(sum([freeze(k) for k in plans],[]))
    d.to_csv('effective_support.csv',index=False)
    print(d.groupby('method').size())
