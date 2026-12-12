"""Group-paired inference. Preserve fold boundaries and re-rank all repeated records."""
from rsay import *
import audit as db
N=3000

def hit_counts(t,w,K):
    order=np.argsort(ranks(t.score,t.id)[0])[::-1]
    cnt=w[:,order]
    prior=np.cumsum(cnt,axis=1,dtype=np.int32)-cnt
    kept=np.minimum(cnt,np.maximum(K[:,None]-prior,0))
    assert np.array_equal(kept.sum(1),K)
    return kept@(t.y.values[order]>=80).astype('i')

def contrasts():
    for m in 'RF historical RFL historicalL XGB DRFP F0 F1 F2 F3 F5 point RFsupport XGBsupport R3'.split():
        yield 'all',m,'F4'
    for c,p in [('RF','RFL'),('historical','historicalL'),('Qmed','QmedL'),('XGB','XGBL'),('R0','R1'),
                ('R1','R2'),('R2','R5'),('R2','R3'),('F1','F2'),('F0','F1'),('F2','F3'),
                ('rf0','RFsupport'),('xgb0','XGBsupport')]:
        yield 'all',c,p
    for co in ['joint','boron','leaving']:
        for m in ['R2','R4near','R4far']:yield co,m,'R3'
    for m in ['RF','historical','RFclass','XGBclass','F0','F1','F2','F4']:yield 'all',m,'target'

def bootstrap(proto,rng):
    total={}
    rankarms=['RF','historical','RFclass','XGBclass','F0','F1','F2','F4','target']
    H={name:np.zeros(N+1) for name in rankarms}
    budget=np.zeros(N+1)
    for key in db.plans:
        if key[:-2]!=proto:continue
        bag=get('p5/'+key+'.pkl')
        ref=bag['all','RF']
        u,ix=np.unique(ref.group,return_inverse=True)
        n=len(u)
        w=np.vstack([np.ones(len(ix),'i2'),rng.multinomial(n,np.full(n,1/n),size=N).astype('i2')[:,ix]])
        K=np.maximum(1,np.rint(w.sum(1)*.10)).astype(np.int32)
        budget+=K
        for m in rankarms:
            t=bag['all',m]
            assert np.array_equal(t.id,ref.id)
            h=hit_counts(t,w,K)
            assert h[0]==int(t.y[t.selected].ge(80).sum())
            H[m]+=h
        cols={}
        for co,c,p in contrasts():
            a,b=bag[co,c],bag[co,p]
            assert np.array_equal(a.id,b.id)
            ind=pd.Index(ref.id).get_indexer(a.id)
            assert (ind>=0).all()
            for col in ['ae','crps','brier','locked','ll','lh']:
                if col in ['ll','lh'] and (c,p,co)!=('R2','R3','all'):continue
                if col=='locked' and co!='all':continue
                loss='ae' if col in ['ll','lh','locked'] else col
                if loss not in a or loss not in b:continue
                mask=np.ones(len(a),bool)
                if col in ['ll','lh']:mask=a.band.values==int(col=='lh')
                if col=='locked':mask=a.locked.values
                x=np.zeros((len(ref),2))
                x[ind,0]=(a[loss].values-b[loss].values)*mask
                x[ind,1]=mask
                cols[co,c,p,col]=x
        raw=w.astype(float)@np.column_stack(list(cols.values()))
        for j,k in enumerate(cols):
            total[k]=total.get(k,0)+raw[:,2*j:2*j+2]
    rows=[]
    def add(k,v,n):
        co,c,p,col=k
        lo,hi=np.nanpercentile(v[1:],[2.5,97.5])
        rows.append(dict(protocol=proto,cohort=co,control=c,proposed=p,metric=col,n=int(n),gain=v[0],low=lo,high=hi,
                         valid_resamples=int(np.isfinite(v[1:]).sum())))
    ratios={}
    for k,t in total.items():
        ratios[k]=t[:,0]/np.where(t[:,1]>0,t[:,1],np.nan)
        add(k,ratios[k],t[0,1])
    r=('all','R2','R3')
    add((*r,'low_high_minus_low_low'),ratios[r+('lh',)]-ratios[r+('ll',)],sum(total[r+(s,)][0,1] for s in ['lh','ll']))
    for c in rankarms[:-1]:
        delta=H['target']-H[c]
        add(('all',c,'target','hits'),delta,budget[0])
        add(('all',c,'target','precision'),delta/budget,budget[0])
    return rows

def main():
    db.setup()
    rows=[]
    for j,proto in enumerate(PROTOCOLS):
        rows.extend(bootstrap(proto,np.random.default_rng(524+j)))
        print(proto,flush=True)
    pd.DataFrame(rows).to_csv('paired_bootstrap.csv',index=False)
if __name__=='__main__':main()
