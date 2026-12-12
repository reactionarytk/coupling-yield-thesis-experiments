"""Run on the privately restored directory. Checks all candidate lists and fitted corrections."""
from freeze import *
from screen import lists
from rank_ci import weighted_ap,ranked
from nested import recover

def tests():
    # Include both a score tie and an exactly-80% response.
    d=pd.DataFrame(dict(id=np.arange(51),RF=np.arange(51)//3,y=np.resize([79.,80.,94.],51)))
    rng=np.random.default_rng(524)
    w=rng.multinomial(51,np.full(51,1/51),size=36)
    result=list(ranked(d,'RF',w))
    aps=weighted_ap(d.RF.values,d.y.values>=80,w)
    for i,counts in enumerate(w):
        t=d.iloc[np.repeat(np.arange(len(d)),counts)].reset_index(drop=True)
        assert np.isclose(average_precision_score(t.y>=80,t.RF),aps[i])
        for j,f in enumerate(spec['fractions']):
            x=pick(t,'RF',f)
            assert np.allclose(result[j][:,i],[len(x),sum(x.y>=80),x.y.sum()])
    assert np.array_equal(weighted_median(np.array([[.1,.8,.1],[.8,.1,.1]]),np.array([2,5,1])),[5,2])

def verify():
    tests()
    setup()
    nchecks=0;estimates=0;lock_count=0;subsets=0
    decisions=read('p4/decisions.pkl')
    for k,(a,c,b,g,banks) in db.plans.items():
        assert set(g[a]).isdisjoint(g[c]) and set(g[np.r_[a,c]]).isdisjoint(g[b])
        z=read(f'p0/{k}.pkl')
        assert np.array_equal(z['cal'].idx,c) and np.array_equal(z['test'].idx,b)
        assert 'y' not in z['test'] and 'y' not in z['cal']
        locks=read('p2/'+k+'.pkl')
        dev=development(k)
        for i,(fit_,val) in enumerate(banks,1):
            assert np.array_equal(val,dev[i-1].idx)
            assert not set(g[fit_])&set(g[val])
            x,y=recover(k,i,fit_,g)
            for off,h,j in [(10,x,y),(20,y,x)]:
                assert set(h)|set(j)==set(fit_) and set(g[h]).isdisjoint(g[j])
                u,v=next(GroupKFold(4).split(h,groups=g[h]))
                assert set(g[h[u]]).isdisjoint(g[h[v]])
                assert set(g[np.r_[h,j]]).isdisjoint(g[np.r_[c,b,val]])
                sub=read(f'proxy/{k}-{i+off}.pkl')
                assert [sha(db.ids[q].tolist()) for q in (h[u],h[v],h,j,val)]==sub['hashes']
                assert np.array_equal(j,sub['data'].idx)
                nchecks+=1
        for pool,d in [('cal',z['cal']),('test',z['test'])]+[(str(i),t) for i,t in enumerate(dev,1)]:
            for key,ids in lists(d).items():
                assert np.array_equal(ids,locks[pool][key])
                lock_count+=1
        final=read('p5/'+k+'.pkl')
        params=read('p3/'+k+'.pkl')
        for sel,(ix,res) in final['results'].items():
            d=pick(z['test'],sel)
            assert np.array_equal(ix,d.idx)
            for m in names:
                for label,v in simple(d,params[sel],m).items():
                    assert np.allclose(v,res[m,label])
                    estimates+=1
        ix,preds=final['results']['RF']
        d=pick(z['test'])
        ca=pick(with_y(z['cal']))
        for (m,tag),(obj,adj) in final['models'].items():
            assert set(obj['indices'])<=set(a)
            if tag.startswith('B'):
                tr,shift,q=read(f'p5/support_{k}.pkl')
                assert np.array_equal(q.idx,ix)
            else:shift,q=ca,d
            v,off,_=apply_shape(obj,shift,q)
            assert np.isclose(adj,off) and np.allclose(v,preds[m,tag])
            estimates+=1
        for row in decisions[decisions.key==k].itertuples():
            method='C2' if row.selected=='A0' else 'A3' if row.selected.startswith('A3') else row.selected
            assert np.array_equal(preds[row.estimate,'policy'],preds[row.estimate,method])
            subsets+=1
    print(nchecks,lock_count,estimates,subsets)
    dump('leakage_checks.json',dict(protocol=sig,outer_disjoint=15,validation_banks_disjoint=60,half_partitions_verified=nchecks,
        candidate_lists_replayed=lock_count,estimate_vectors_replayed=estimates,policies_checked=subsets,rank_duplicate_and_boundary_tests=True,
        selection_readers='adaptive.select: p1 trigger, proxy, base and oof. No independent calibration or outer responses.',
        final_intercept='SCAY shapes from development. Calibration selects no method. C1-C3 and terminal median offsets use calibration outcomes.',
        limitation='Fixed Suzuki1 splits used previously. Proxy expert training sizes differ. Historical prediction verification used only pre-existing metrics.'))
if __name__=='__main__':verify()
