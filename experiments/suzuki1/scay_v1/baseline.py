"""C0-C4 fit. No outer outcomes used. Corrections expressed before clipping."""
from diagnose import *
sensitivity=['RF','Q','F1','F2','target']
def bins(d):
    return (d.pct.values>=.95).astype(int)
def bin_shape(d,m,shrink):
    r=(d.y-d[m]).values
    med=np.median(r)
    vals=[]
    for j in [0,1]:
        v=r[bins(d)==j]
        vals.append(med+(np.median(v)-med)*len(v)/(len(v)+shrink) if len(v) else med)
    return np.array(vals)
def fit_simple(k):
    dev=development(k)
    t=read('p0/'+k+'.pkl')
    locks=read('p2/'+k+'.pkl')
    cal=with_y(t['cal'])
    corrections={}
    for s in sensitivity:
        chosen=pick(cal,s)
        assert np.array_equal(locks['cal'][s,.1],chosen.id)
        train=stack(pick(x,s) for x in dev)
        out={}
        for m in names:
            rc=(chosen.y-chosen[m]).values
            shape=bin_shape(train,m,0)
            out[m]=dict(C0=0.,C1=np.median(cal.y-cal[m]),C2=np.median(rc),C3=np.mean(rc),
                        C4=shape+np.median(rc-shape[bins(chosen)]))
        corrections[s]=out
    save('p3/'+k+'.pkl',corrections)

def simple(d,params,m):
    return {name:np.clip(d[m].values+(v[bins(d)] if name=='C4' else v),0,100) for name,v in params[m].items()}

if __name__=='__main__':
    dev=[]
    for k in setup():
        fit_simple(k)
        for i,d in enumerate(development(k),1):
            c=pick(d)
            for m in names:
                r=(c.y-c[m]).values
                dev.append(dict(key=k,bank=i,estimate=m,n=len(r),raw=abs(r).mean(),
                    all_median=np.median(d.y-d[m]),candidate_median=np.median(r),
                    candidate_mean=np.mean(r),bottom_half=np.median(r[bins(c)==0]),top_half=np.median(r[bins(c)==1])))
    pd.DataFrame(dev).to_csv('baseline_diagnostic.csv',index=False)
