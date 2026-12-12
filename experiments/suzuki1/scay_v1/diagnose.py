"""Development-only triggers. Hold calibration and test summaries until method lock."""
from scay import *
def with_y(d):
    t=d.copy()
    t['y']=db.y[t.idx]
    return t
def estimator(m):
    return 'Q' if m=='RF' else m
def state(d,m):
    n=estimator(m)
    return np.column_stack([d.pct,d[m],d['p'+n],d['width'+n],d.gap])
def diag(t,m):
    r=t.y-t[m]
    return dict(n=len(r),high=int(t.y.ge(80).sum()),below=int(t.y.lt(80).sum()),mean=r.mean(),median=r.median(),
        MAE=abs(r).mean(),RMSE=np.sqrt((r*r).mean()),over=(r<0).mean(),over10=(r< -10).mean(),under10=(r>10).mean(),
        p10=r.quantile(.1),p90=r.quantile(.9),rank_r=corr(t.pct,r),width_r=corr(t['width'+estimator(m)],r),gap_r=corr(t.gap,r))
def development(k):
    return [with_y(read(f'oof/{k}-{i}.pkl')['data']) for i in range(1,5)]
def summary(k,label,d):
    out=[]
    for sel in ['RF','Q','F1','F2','target']:
        t=d.copy()
        t['pct']=ranks(d[sel if sel=='RF' else 'p'+sel],d.id)[1]
        top=t[mask(d,sel)]
        for m in names:
            for tag,x in [('all',t),('top',top)]:
                out.append(dict(key=k,pool=label,selector=sel,estimate=m,subset=tag,**diag(x,m)))
    return out
def trigger(k,banks,m):
    diffs=[]
    for d in banks:
        z=pick(d)
        r=(z.y-z[m]).values
        def shift(x):
            hi=x>np.median(x)
            return np.median(r[hi])-np.median(r[~hi]) if min(sum(hi),sum(~hi)) else 0.
        diffs.append([shift(x) for x in state(z,m).T])
    diffs=np.array(diffs)
    med=np.median(diffs,axis=0)
    agree=(diffs*med>0).sum(axis=0)
    passed=(agree>=3)&(abs(med)>=1.)
    return dict(key=k,estimate=m,trigger=bool(passed.any()),**{'contrast_'+str(i):v for i,v in enumerate(med)},
        **{'agreed_'+str(i):v for i,v in enumerate(agree)})
def main():
    setup()
    rows=[];dec=[];size=[]
    for k,(a,c,b,g,banks) in db.plans.items():
        ds=development(k)
        assert sorted(stack(ds).idx)==sorted(a)
        for i,d in enumerate(ds,1):
            assert np.array_equal(d.idx,banks[i-1][1])
            rows.extend(summary(k,'bank'+str(i),d))
            size.append(dict(key=k,bank=i,n_base=len(banks[i-1][0]),n_pool=len(d),n_selected=len(pick(d)),
                             min_RF=pick(d).RF.min(),dev_fit=len(a),cal_size=len(c),test_size=len(b)))
        for m in ['RF','F2']:dec.append(trigger(k,ds,m))
    df=pd.DataFrame(dec)
    df.to_csv('triggers.csv',index=False)
    pd.DataFrame(rows).to_csv('development_bias.csv',index=False)
    pd.DataFrame(size).to_csv('pool_sizes.csv',index=False)
    save('p1/triggers.pkl',df)
    print(df.groupby([df.key.str[:-2],'estimate']).trigger.sum())
if __name__=='__main__':main()
