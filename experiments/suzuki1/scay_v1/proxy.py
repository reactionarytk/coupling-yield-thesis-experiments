"""Strict second-level development data. No bank validation group in any proxy."""
from infer import *
def half_gate(task):
    key,i,a,b=task
    path=f'proxy/{key}-{i}.pkl'
    if (S/path).exists():return
    A,V=db.plans[key][4][i%10-1]
    g=db.plans[key][3]
    assert set(np.r_[a,b])==set(A) and set(g[A]).isdisjoint(g[V]) and set(g[a]).isdisjoint(g[b])
    # Learn the gate on a separate group holdout inside a. No yield-based retrieval tuning here.
    u,v=next(GroupKFold(4).split(a,groups=g[a]))
    u,v=a[u],a[v]
    assert set(g[u]).isdisjoint(g[v])
    flags=flags_for(u,v,fit([db.rows[j]['prepared'] for j in u],family='Suzuki'))
    x,z=matrix(u,v)
    model=RandomForestRegressor(n_estimators=64,min_samples_leaf=4,max_features='sqrt',
             n_jobs=1,random_state=seed(key,i)+1000).fit(x,db.y[u])
    w=forest_weights(model,x,z)
    config=(3,0,1,1)
    l=weights(u,v,flags,config)
    h,grid,G,L=observable(u,v,flags,w,l)
    h['y']=db.y[v]
    h['A']=(score(grid,G,db.y[v])-score(grid,L,db.y[v])+h.B)/2
    gate=coefficients(h,generic,0)
    # G and roles are fit strictly on a. Rebuild L to avoid a kernel choice using b labels.
    gq=p1(f'pred/{key}-{i}.pkl')['weights'].astype(float)
    flags=db.info(task)
    l=weights(a,b,flags,config)
    h,grid,G,L=observable(a,b,flags,gq,l)
    d=frame(h,grid,G,L,{'F2':predict(gate,h)},{})
    save(path,dict(data=d,gate=gate,hashes=[sha(db.ids[idx].tolist()) for idx in (u,v,a,b,V)]))
    print(key,i,flush=True)
if __name__=='__main__':
    plans=setup()
    parallel(half_gate,[t for t in archived(plans) if t[1]>4])
