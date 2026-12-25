"""Post-hoc decision audit; no model selection. Aggregate private files, never export lists."""
import os
from pathlib import Path
import numpy as np,pandas as pd
H=Path(os.environ['BENCH']);D=Path(__file__).parent
with np.load(H/'data.npz') as z:y,idx=z['y'],z['ids']
df=pd.read_csv(D/'metrics.csv')
df=df[df['sample']=='full'].set_index(['protocol','model'])
names=['RF','Kadd','K','single','ST']
pairs=[('RF','ST'),('single','ST'),('Kadd','K'),('RF','K')]
rng=np.random.default_rng(5241225)
n=3000
rows=[]
for pr in ['recipe','product_scaffold','boryl_unseen','leaving_unseen','block','random']:
    totals=np.zeros((n+1,len(names),5))
    for j in range(1,6):
        key=f'{pr}_{j}'
        part=np.load(H/f'part_{key}.npz')
        z=np.load(H/f'bank_{key}.npz')
        b=z['b'];assert np.array_equal(b,part['b'])
        g,inv=np.unique(part['g'],return_inverse=True);m=len(g)
        orders=[np.lexsort((idx[b],-z[name])) for name in names]
        take=orders[0][:(len(b)+9)//10]
        err=np.array([abs(z[name][take]-y[b[take]]) for name in names]).T
        for start in range(0,n+1,75):
            stop=min(start+75,n+1)
            draw=rng.integers(0,m,(stop-start,m))
            w=np.bincount((draw+np.arange(stop-start)[:,None]*m).ravel(),minlength=(stop-start)*m).reshape(stop-start,m)[:,inv].astype('i')
            if not start:w[0]=1
            K=(w.sum(axis=1)+9)//10
            assert (K>0).all()
            buf=totals[start:stop]
            buf[:,:,0]+=K[:,None]
            buf[:,:,3]+=w[:,take]@err
            buf[:,:,4]+=w[:,take].sum(1)[:,None]
            for i,r in enumerate(orders):
                a=w[:,r]
                top=np.minimum(np.maximum(K[:,None]-np.cumsum(a,axis=1,dtype='i')+a,0),a)
                assert np.array_equal(top.sum(1),K)
                buf[:,i,1]+=top@(y[b[r]]>=80)
                buf[:,i,2]+=top@(y[b[r]]<50)
    assert (totals[:,:,4]>0).all()
    for j,name in enumerate(names):
        r=df.loc[(pr,name)];s=totals[0,j]
        assert r.budget==s[0] and r.hits==s[1] and abs(r.rf_list_mae-s[3]/s[4])<1e-6
    for a,b in pairs:
        ref=totals[:,names.index(a)];tar=totals[:,names.index(b)]
        for lab,L,R in [('hits',ref[:,1],tar[:,1]),('precision_pp',100*ref[:,1]/ref[:,0],100*tar[:,1]/tar[:,0]),('low_avoided',ref[:,2],tar[:,2]),('fixed_mae',ref[:,3]/ref[:,4],tar[:,3]/tar[:,4])]:
            gain=(R-L) if lab in ('hits','precision_pp') else (L-R)
            lo,hi=np.quantile(gain[1:],[.025,.975])
            rows.append(dict(protocol=pr,reference=a,target=b,metric=lab,budget=int(ref[0,0]),baseline=L[0],estimate=R[0],gain=gain[0],lo=lo,hi=hi))
    print(pr,flush=True)
pd.DataFrame(rows).to_csv(D/'decision_pairs.csv',index=False,float_format='%.6f')
