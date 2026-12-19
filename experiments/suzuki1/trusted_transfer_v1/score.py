"""Compare frozen predictions and resample structural groups within each test fold."""
from refit import *
from assessment import select,order
from sklearn.metrics import average_precision_score,roc_auc_score,r2_score
from scipy.stats import spearmanr
N=3000
points=['oldST','ST','oldRF','RF','S','add','J','W','G','R','swap','transfer']
rankings=['RF','ST','STprob','R','Rprob','guard']
pairs=[('oldST','ST'),('oldRF','RF'),('RF','ST'),('S','J'),('add','J'),('J','G'),('G','R'),('swap','R'),('ST','R'),('R','transfer')]
limits=['constant','basic','support']
def collect(name):
    data=[]
    for j in range(1,6):
        k=f'{name}_{j}'
        a,c,b,g,cv=fold(k);t=len(c)
        f=H/('test_'+k+'.npz')
        assert valid(f)
        with np.load(f) as obj:
            assert np.array_equal(obj['idx'],np.r_[c,b])
            p={x:obj[x][t:] for x in obj.files if x not in ('idx','sig')}
            cal=abs(y[c]-obj['R'][:t])
            for what in limits:
                se=np.ones(t+len(b)) if what=='constant' else obj['err_'+what]
                cutoff=np.sort(cal/se[:t])[min(t,int(np.ceil(.9*(t+1))))-1]
                p['half_'+what]=se[t:]*cutoff
        old=st.H/('out_'+k+'.npz')
        assert digest(old)==st.load('locks')['files'][k]
        with np.load(old) as z:
            ob=tasks[k][2];assert np.array_equal(z['idx'][-len(ob):],ob)
            assert np.array_equal(ob[keep[ob]],b)
            p['oldST']=z['MAE'][-len(ob):][keep[ob]]
            p['oldRF']=z['RF'][keep[ob]]
        assert all(len(x)==len(b) and np.isfinite(x).all() for x in p.values())
        p.update(group=g[b],fold=np.full(len(b),j),idx=b)
        data.append(p)
    v={x:np.concatenate([q[x] for q in data]) for x in data[0]}
    assert len(set(v['idx']))==len(v['idx']) and len(set(v['group']))==len(set(zip(v['group'],v['fold'])))
    return v
def bootstrap(name,v):
    f=v['fold'];idx=v['idx'];g=v['group'];t=y[idx];bad=(abs(t-v['R'])>20).astype(int)
    dif=np.column_stack([abs(t-v[a])-abs(t-v[b]) for a,b in pairs])
    data=np.c_[np.ones(len(idx)),bad,dif]
    out=np.zeros((N+1,data.shape[1]))
    cols=['support','basic','guard','Rprob','STprob','RF']
    counts=np.zeros((N+1,len(cols)))
    rng=np.random.default_rng(524)
    for j in range(1,6):
        sl=f==j;gg,inverse=np.unique(g[sl],return_inverse=True);n=len(gg)
        ranks={k:order(v[k][sl],idx[sl]) for k in cols}
        for start in range(0,N+1,100):
            end=min(N+1,start+100)
            weights=rng.multinomial(n,np.full(n,1/n),size=end-start)[:,inverse].astype(np.int32)
            if start==0:weights[0]=1
            out[start:end]+=weights@data[sl]
            for l,k in enumerate(cols):
                rate=.2 if l<2 else .1
                target=bad[sl] if l<2 else (t[sl]>=80).astype(int)
                rank=ranks[k];w=weights[:,rank]
                K=np.rint(rate*w.sum(1)).astype('i')
                take=np.minimum(w,np.maximum(0,K[:,None]-np.cumsum(w,axis=1,dtype='i')+w))
                assert np.all(take.sum(1)==K)
                counts[start:end,l]+=take@target[rank]
    rows=[]
    def add(comp,kind,z,primary=False):
        low,high=np.quantile(z[1:],[.025,.975])
        rows.append(dict(protocol=name,comparison=comp,metric=kind,main=int(primary),groups=len(set(g)),effect=z[0],low=low,high=high))
    for i,(a,b) in enumerate(pairs):
        add(a+'->'+b,'MAE_reduction',out[:,i+2]/out[:,0],(name,a,b) in [('product_scaffold','oldST','ST'),('recipe','ST','R')])
    add('basic->support','recall_gain_pp',100*(counts[:,0]-counts[:,1])/out[:,1],name=='recipe')
    for i,j in [(3,2),(5,4),(5,2),(4,2)]:
        add(cols[i]+'->'+cols[j],'extra_hits',counts[:,j]-counts[:,i],name=='recipe' and i==3 and j==2)
    for i,k in enumerate(cols):
        assert counts[0,i]==(bad if i<2 else (t>=80))[select(v[k],idx,f,.2 if i<2 else .1)].sum()
    return rows
def metrics(name,v):
    idx=v['idx'];t=y[idx];f=v['fold'];g=v['group'];high=t>=80;loss=abs(t-v['R']);bad=loss>20
    picks={k:select(v[k],idx,f,.10) for k in rankings}
    masks={(k,r):select(v[k],idx,f,r) for k in limits[1:] for r in (.2,.5)}
    np.savez_compressed(H/('lists_'+name+'.npz'),idx=idx,fold=f,**picks,**{k+str(int(100*r)):m for (k,r),m in masks.items()})
    reg=[];risk=[];rank=[];interval=[]
    for j in range(6):
        sl=f==j if j else np.ones(len(f),bool)
        info=dict(protocol=name,fold=j,n=sl.sum(),groups=len(set(g[sl])))
        for k in points:
            for sub,submask in [('all',sl),('single',sl&single[idx]),('novel',sl&v['novel']),('shared',sl&~v['novel'])]:
                if (j and sub!='all') or submask.sum()<2:continue
                z=t[submask];err=v[k][submask]-z
                fixed=picks['RF']&submask
                row=dict(info);row.update(n=submask.sum(),groups=len(set(g[submask])))
                reg.append(dict(**row,subset=sub,model=k,mae=abs(err).mean(),rmse=np.sqrt(np.mean(err**2)),bias=err.mean(),r2=r2_score(z,z+err),
                  severe=(abs(err)>20).mean(),fixed_mae=abs(t[fixed]-v[k][fixed]).mean() if fixed.any() else None))
        for k,pick in picks.items():
            m=sl&pick;hits=high[m].sum()
            rank.append(dict(**info,model=k,quota=m.sum(),hits=hits,precision=hits/m.sum(),recall=hits/high[sl].sum(),
                enrichment=high[m].mean()/high[sl].mean(),selected_y=t[m].mean(),ap=average_precision_score(high[sl],v[k][sl]),
                brier=np.mean((high[sl]-v[k][sl])**2) if k.endswith('prob') else None))
        for k in limits:
            x=v['half_'+k];l=np.maximum(0,v['R']-x);h=np.minimum(100,v['R']+x)
            interval.append(dict(**info,model=k,coverage=((t>=l)&(t<=h))[sl].mean(),width=(h-l)[sl].mean()))
            if k=='constant':continue
            for rate in (.20,.50):
                m=masks[k,rate]&sl;acc=~m&sl
                risk.append(dict(**info,model=k,review_rate=rate,bad=bad[sl].sum(),review=m.sum(),caught=bad[m].sum(),recall=bad[m].sum()/bad[sl].sum(),
                 precision=bad[m].mean(),base_mae=loss[sl].mean(),accept_mae=loss[acc].mean(),reject_mae=loss[m].mean(),accept_severe=bad[acc].mean(),
                 auroc=roc_auc_score(bad[sl],v[k][sl]),ap=average_precision_score(bad[sl],v[k][sl]),brier=np.mean((bad[sl]-v[k][sl])**2)))
    return [reg,risk,rank,interval]
if __name__=='__main__':
    if len(sys.argv)>1:names=sys.argv[1:]
    else:names=list(dict.fromkeys(k[:-2] for k in tasks))
    allrows=[[] for i in range(5)]
    for name in names:
        f=H/('score_'+name+'.json')
        v=collect(name)
        data=metrics(name,v)
        if f.exists():
            known=json.loads(f.read_text());assert known['refit']==signature and known['evaluation']==digest(Path(__file__))
            boot=known['boot']
        else:
            boot=bootstrap(name,v);save(f,dict(refit=signature,evaluation=digest(Path(__file__)),boot=boot))
        for dest,batch in zip(allrows,[*data,boot]):dest.extend(batch)
        print(name,len(v['idx']),'scored',flush=True)
    if len(names)==6:
        for file,out in zip(['metrics','risk','ranking','intervals','paired'],allrows):write(D/(file+'.csv'),out)
        files=sorted(H.glob('test_*.npz'))+sorted(H.glob('dev_*.npz'))+sorted(H.glob('lists_*.npz'))
        assert len(files)==66
        save(D/'verification.json',dict(source=cfg['reference'],refit=signature,scoring=digest(Path(__file__)),st1_archives_checked=30,
             status='train, calibration, test and inner group assertions passed',artifacts={f.name:digest(f) for f in files},
             labels_in_train=len(y[keep]),clean_high=int((y[keep]>=80).sum()),reagent_category_n=sum(bool(families[i][0]) for i in np.flatnonzero(keep)),
             medium_category_n=sum(bool(families[i][1]) for i in np.flatnonzero(keep)),specs_unassigned_not_imputed=True))
