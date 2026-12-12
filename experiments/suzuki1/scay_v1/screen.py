"""Rank before estimation. Test outcomes are reported only after lock."""
from diagnose import *
def score(d,sel):
    return d[sel if sel=='RF' else 'p'+sel].values
def metrics(d,s,f):
    y=d.y.values
    z=score(d,s)
    high=y>=80
    v=mask(d,s,f)
    return dict(n=len(y),K=int(v.sum()),hits=int(high[v].sum()),precision=high[v].mean(),
                recall=high[v].sum()/high.sum(),enrichment=high[v].mean()/high.mean(),
                AP=average_precision_score(high,z),Brier=((z-high)**2).mean() if s!='RF' else np.nan,
                selected_y=y[v].mean())
def lists(d):
    return {(s,f):d.id.values[mask(d,s,f)] for s in selectors for f in spec['fractions']}
def prepare():
    rows=[]
    for k in setup():
        t=read(f'p0/{k}.pkl')
        locks={name:lists(t[name]) for name in ['cal','test']}
        for i,d in enumerate(development(k),1):
            locks[str(i)]=lists(d)
            for s,f in locks[str(i)]:
                rows.append(dict(key=k,bank=i,selector=s,budget=f,**metrics(d,s,f)))
        save('p2/'+k+'.pkl',locks)
    pd.DataFrame(rows).to_csv('development_screen.csv',index=False)
def final():
    rows=[]
    for p in PROTOCOLS:
        keys=[k for k in db.plans if k[:-2]==p]
        frames=[with_y(read(f'p0/{k}.pkl')['test']) for k in keys]
        locks=[read('p2/'+k+'.pkl')['test'] for k in keys]
        for s,f in locks[0]:
            picks=[]
            for k,d,lock in zip(keys,frames,locks):
                v=mask(d,s,f)
                assert np.array_equal(d.id.values[v],lock[s,f])
                rows.append(dict(protocol=p,key=k,selector=s,budget=f,**metrics(d,s,f)))
                picks.append(v)
            t=stack(frames)
            v=np.concatenate(picks)
            y=t.y.values
            high=y>=80
            z=score(t,s)
            rows.append(dict(protocol=p,key='pooled',selector=s,budget=f,n=len(y),K=int(v.sum()),hits=int(high[v].sum()),
                  precision=high[v].mean(),recall=high[v].sum()/high.sum(),enrichment=high[v].mean()/high.mean(),
                  AP=average_precision_score(high,z),Brier=((z-high)**2).mean() if s!='RF' else np.nan,selected_y=y[v].mean()))
    pd.DataFrame(rows).to_csv('screening_metrics.csv',index=False)
if __name__=='__main__':prepare()
