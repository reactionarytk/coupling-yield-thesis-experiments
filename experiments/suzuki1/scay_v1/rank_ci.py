"""Paired bootstrap for screening. Duplicate records keep a deterministic tie key."""
from evaluate_scay import *
def weighted_ap(z,y,w):
    order=np.argsort(z)[::-1]
    ends=np.r_[np.flatnonzero(np.diff(z[order])),len(z)-1]
    out=[]
    for block in np.array_split(w,24):
        r=block[:,order]
        count=np.cumsum(r,axis=1,dtype='i')[:,ends]
        tp=np.cumsum(r*y[order],axis=1,dtype='i')[:,ends]
        out.extend((np.diff(tp,axis=1,prepend=0)*(tp/count.clip(min=1))).sum(1)/tp[:,-1])
    return np.array(out)
def ranked(t,s,w):
    ix=np.argsort(ranks(score(t,s),t.id)[0])[::-1]
    counts=w[:,ix]
    before=counts.cumsum(axis=1,dtype='i')-counts
    y=t.y.values[ix]
    for f in spec['fractions']:
        k=np.maximum(1,np.rint(w.sum(1)*f)).astype('i')
        v=np.minimum(counts,np.maximum(k[:,None]-before,0))
        assert np.array_equal(v.sum(1),k)
        yield np.stack([k,v@(y>=80).astype('i'),v@y])
def main():
    setup()
    report=[]
    ref=pd.read_csv('screening_metrics.csv').query("key=='pooled'")
    for p in PROTOCOLS:
        W=samples(p)
        frames=[with_y(read('p0/'+k+'.pkl')['test']) for k in W]
        w=np.column_stack(list(W.values()))
        pooled=stack(frames)
        high=pooled.y.values>=80
        positives=w@high.astype('i')
        prev=positives/w.sum(1)
        all_data={}
        for s in selectors:
            totals=sum(np.stack(list(ranked(t,s,weights))) for t,weights in zip(frames,W.values()))
            z=score(pooled,s)
            ap=weighted_ap(z,high,w)
            br=(w@((z-high)**2))/w.sum(1)
            for f,(k,h,sy) in zip(spec['fractions'],totals):
                values=dict(hits=h,precision=h/k,recall=h/positives,enrichment=h/k/prev,selected_y=sy/k,AP=ap)
                if s!='RF':values['Brier']=br
                orig=ref[(ref.protocol==p)&(ref.selector==s)&(ref.budget==f)].iloc[0]
                for m,x in values.items():
                    assert np.isclose(x[0],orig[m]),(p,s,m)
                    all_data[s,f,m]=x
                    report.append(dict(protocol=p,selector=s,budget=f,metric=m,control='absolute',**interval(x)))
                    for base in ['RF','Q','F2']:
                        if base==s or (base,f,m) not in all_data:continue
                        delta=x-all_data[base,f,m]
                        report.append(dict(protocol=p,selector=s,budget=f,metric=m,control=base,
                                  **interval(-delta if m=='Brier' else delta)))
        print(p,flush=True)
    pd.DataFrame(report).to_csv('screening_bootstrap.csv',index=False)
if __name__=='__main__':main()
