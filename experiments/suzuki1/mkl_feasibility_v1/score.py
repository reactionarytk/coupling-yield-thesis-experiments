"""Evaluate only the frozen holdouts. See protocol.json, column sign is reference minus target."""
from predict import *
from collections import defaultdict
def rank(z,b):
    return np.lexsort((ids[b],-z))[:int(np.ceil(.1*len(b)))]
def stats(yy,v,rr,chosen):
    e=v-yy
    return dict(n=len(e),mae=np.abs(e).mean(),rmse=np.sqrt(np.mean(e*e)),r2=1-np.mean(e*e)/yy.var(),bias=e.mean(),
                severe=(abs(e)>20).mean(),budget=chosen.sum(),hits=(yy[chosen]>=80).sum(),precision=(yy[chosen]>=80).mean(),
                recall=(yy[chosen]>=80).sum()/(yy>=80).sum(),selected_y=yy[chosen].mean(),rf_list_mae=abs(e[rr]).mean())
def score():
    all_locked()
    manifest=read(D/'prediction_lock.json')
    assert manifest['sig']==SIG and manifest['inference']==digest(D/'predict.py')
    models=['RF','ST']+names
    pairs=[('K','MKL6'),('Eq6','MKL6'),('Kadd','K'),('Kadd','Add6'),('Add6','MKL6'),('EqAdd','Eq6'),('RF','MKL6'),('ST','MKL6'),('K','MKL14'),('MKL6','MKL14'),('RF','MKL14'),('ST','MKL14'),('Eq6','MKL14')]
    summary=[];folds=[];paired=[];weights=[];delta=[]
    old=pd.read_csv(D.parent/'reaxys_bench_v1/metrics.csv')
    for p in P['tasks']:
        rng=np.random.default_rng(P['seed'])
        boot=np.zeros((P['resampling'] if isinstance(P['resampling'],int) else 3000,len(pairs)+1))
        wins=np.zeros(len(pairs),int); count=0
        allv=defaultdict(list)
        for j in range(1,6):
            k=p+'_'+str(j)
            f=O/('test_'+k+'.npz')
            assert digest(f)==manifest['files'][k]
            z=load(f);a,c,b,g,cv=checks(k)
            assert np.array_equal(z['idx'],b)
            tr=load(O/('train_'+k+'.npz'))
            for m in ['MKL6','MKL14','Add6']:
                beta=np.concatenate(config(tr,m))
                weights.append(dict(split=p,fold=j,model=m,**dict(zip(['S','H','SH','AB','ABH','SE','A','B','P','C','E','N','T','D2'],beta))))
            delta.append({q:float(z[q]) for q in ['error_K','error_Kadd','maediff_K','maediff_Kadd']})
            yt=td.y[b];allv['b'].append(b)
            mask={}
            for m in models:
                mask[m]=np.zeros(len(b),bool);mask[m][rank(z[m],b)]=True
                folds.append(dict(split=p,fold=j,model=m,**stats(yt,z[m],mask['RF'],mask[m])))
                allv[m].append(z[m]);allv[m+'mask'].append(mask[m])
            _,ix=np.unique(g[b],return_inverse=True)
            x=np.stack([abs(z[l]-yt)-abs(z[r]-yt) for l,r in pairs]+[np.ones(len(b))])
            wins+=(x[:-1].sum(1)>0)
            mat=np.stack([np.bincount(ix,weights=row) for row in x],axis=1)
            n=len(mat);count+=n
            for off in range(0,len(boot),100):
                draw=rng.integers(0,n,(100,n))
                freq=np.bincount((draw+np.arange(100)[:,None]*n).ravel(),minlength=100*n).reshape(100,n)
                boot[off:off+100]+=freq@mat
        u={l:np.concatenate(v) for l,v in allv.items()}
        yt=td.y[u['b']]
        assert len(np.unique(u['b']))==len(yt)==(4609 if p in ('boryl_unseen','leaving_unseen') else 4613)
        for m in models:
            r=stats(yt,u[m],u['RFmask'],u[m+'mask'])
            summary.append(dict(split=p,model=m,**r))
            if m in ('RF','ST','K','Kadd'):
                rows=old[(old['sample']=='full')&(old.protocol==p)&(old.model==m)]
                assert len(rows)==1
                assert max(abs(r[z]-float(rows.iloc[0][z])) for z in r)<1e-5,(p,m)
        lo,hi=np.percentile(boot[:,:-1]/boot[:,[-1]],[2.5,97.5],axis=0)
        for j,(a,b) in enumerate(pairs):
            gain=np.mean(abs(u[a]-yt)-abs(u[b]-yt))
            paired.append(dict(split=p,reference=a,target=b,primary=int(p=='recipe' and j==0),gain=gain,lo=lo[j],hi=hi[j],wins=wins[j],groups=count))
    for name,rows in [('metrics',summary),('fold_metrics',folds),('paired',paired)]:
        pd.DataFrame(rows).to_csv(D/(name+'.csv'),index=False,float_format='%.8f')
    pd.DataFrame(weights).to_csv(O/'weights.csv',index=False,float_format='%.9f')
    diag=dict(maximum_discrepancy=pd.DataFrame(delta).max().to_dict(),checked_baselines=24,group_overlap=0,folds=30,inner=120,locked_before_scoring=True)
    td.save(D/'checks.json',diag)
    print(diag)
    print(pd.DataFrame(summary).pivot(index='split',columns='model',values='mae').round(4).to_string())
    print(pd.DataFrame(paired).query('split=="recipe"').round(4).to_string(index=False))
if __name__=='__main__':score()
