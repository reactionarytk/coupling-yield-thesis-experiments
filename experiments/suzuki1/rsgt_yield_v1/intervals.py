"""Within-test-fold structure-cluster paired percentile intervals."""
from summarize import *
def samples(keys,proto):
    rng=np.random.default_rng(524+PROTOCOLS.index(proto))
    weights=[]
    for key in keys:
        _,_,b,g,_=t.plans[key]
        uniq,inv=np.unique(g[b],return_inverse=True)
        n=len(uniq)
        w=rng.multinomial(n,np.full(n,1/n),size=3000).astype('i2')
        weights.append(np.vstack([np.ones(len(b),'i2'),w[:,inv]]))
    return weights
def ranking(z,y,ids,w):
    order=ranks(z,ids)[0].argsort()[::-1]
    counts=w[:,order];before=counts.cumsum(1,dtype='i')-counts
    k=np.maximum(1,np.rint(w.sum(1)*.10)).astype('i')
    sel=np.minimum(counts,np.maximum(k[:,None]-before,0))
    assert np.array_equal(sel.sum(1),k)
    return np.stack([k,sel@(y[order]>=80).astype('i'),sel@y[order]])
def ap(z,y,w):
    order=np.argsort(-z);ends=np.r_[np.flatnonzero(np.diff(z[order])),len(z)-1]
    out=[]
    for r in np.array_split(w,36):
        a=r[:,order]
        n=np.cumsum(a,1,dtype='i')[:,ends]
        tp=np.cumsum(a*(y[order]>=80),1,dtype='i')[:,ends]
        out.extend((np.diff(tp,axis=1,prepend=0)*(tp/n.clip(min=1))).sum(1)/tp[:,-1])
    return np.asarray(out)
def one(proto,seeds,abl,tree):
    keys=[k for k in t.plans if k[:-2]==proto]
    weights=samples(keys,proto);w=np.column_stack(weights)
    frames=[readfold(k,seeds,abl,tree) for k in keys]
    ids=[t.plans[k][2] for k in keys]
    y=t.y[np.concatenate(ids)]
    fixed=np.concatenate([top(z['RF',0],t.ids[ix]) for z,ix in zip(frames,ids)])
    n=w.sum(1);pos=w@(y>=80).astype('i')
    groups=np.concatenate([t.plans[k][3][ix] for k,ix in zip(keys,ids)])
    nw=w[:,fixed].sum(1)
    calc={};report=[]
    for m,seed in frames[0]:
        if seed not in [524,0]:continue
        vals=[z[m,seed] for z in frames]
        pred=np.concatenate(vals);e=pred-y
        ae=abs(e)
        r=dict(MAE=w@ae/n,RMSE=np.sqrt(w@(e**2)/n),Bias=w@e/n,
           fixed_MAE=w[:,fixed]@ae[fixed]/nw,fixed_over10=w[:,fixed]@(e[fixed]>10).astype(float)/nw)
        count,hits,total=sum(ranking(z,t.y[ix],t.ids[ix],c) for z,ix,c in zip(vals,ids,weights))
        r.update(hits=hits,precision=hits/count,recall=hits/pos,enrichment=(hits/count)/(pos/n),selected_y=total/count,AP=ap(pred,y,w))
        calc[m]=r
        for field,v in r.items():
            assert np.isclose(v[0],reference[(proto,m)][field]),(proto,m,field)
    for m,stats in calc.items():
        for name,z in stats.items():
            for compare in ([True,False] if m!='M4' else [False]):
                diff=z
                if compare:
                    diff=z-calc['M4'][name]
                    if name in ('hits','precision','recall','enrichment','selected_y','AP'):diff=-diff
                lo,hi=np.percentile(diff[1:],[2.5,97.5])
                cohort=fixed if name.startswith('fixed') else np.ones(len(y),bool)
                report.append(dict(protocol=proto,model='M4' if compare else m,control=m if compare else 'absolute',
                     metric=name,value=diff[0],low=lo,high=hi,n=cohort.sum(),groups=len(set(groups[cohort])),draws=len(diff)-1))
    print(proto,flush=True)
    return report
if __name__=='__main__':
    init()
    reference=pd.read_csv('overall_metrics.csv').set_index(['protocol','model']).to_dict('index')
    rows=[]
    for p in PROTOCOLS:rows.extend(one(p,[524],'abl' in sys.argv,'tree' in sys.argv))
    pd.DataFrame(rows).to_csv('paired_bootstrap.csv',index=False)
