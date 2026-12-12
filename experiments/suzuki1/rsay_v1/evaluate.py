"""Recompute P5 from frozen P1-P4 and verify against Windows private predictions."""
from gate import *
from sklearn.metrics import average_precision_score

def locked_data(key):
    a,cal,b,group,_=db.plans[key]
    task=(key,0,a,b)
    assert not set(group[a])&set(group[np.r_[cal,b]])
    obs=load_bank(key,0)
    assert np.array_equal(obs.idx,b) and 'A' not in obs and 'y' not in obs
    z=get('p4/'+key+'.pkl')
    rec=get(f'p2/library/{key}-0.pkl')
    base=p1(f'pred/{key}-0.pkl')
    choice=p1(f'choice/{key}.pkl')
    locked=top(base['historical'],db.ids[b])
    result={}
    def add(model,point=None,prob=None,cdf=None,ix=None,cohort='all'):
        if ix is None:ix=b
        keep=pd.Index(b).get_indexer(ix)
        assert min(keep)>=0
        t=pd.DataFrame(dict(idx=ix,y=db.y[ix],group=group[ix],id=db.ids[ix],
                            band=obs.band.values[keep],locked=locked[keep]))
        if cdf is not None:
            grid,f=cdf
            assert (np.diff(f,axis=1)>=-1e-10).all() and np.allclose(f[:,-1],1)
            if point is None:point=quant(grid,f,.5)
            prob=np.clip(p80(grid,f),0,1)
            t['crps']=score(grid,f,t.y.values)
            t['lo']=quant(grid,f,.1)
            t['hi']=quant(grid,f,.9)
        if point is not None:
            t['point']=np.asarray(point)
            t['ae']=abs(t.point-t.y)
        if prob is not None:
            t['p']=prob
            t['brier']=(t.p-t.y.ge(80))**2
        t['score']=t.p if prob is not None else t.point
        assert np.isfinite(t.score).all()
        t['selected']=top(t.score,t.id)
        result[cohort,model]=t
    for name in ['historical','historicalL','RFsupport','XGBsupport','rf0','xgb0',*choice]:
        add(name,point=base[choice.get(name,name)])
    for name in ['RFclass','XGBclass']:add(name,prob=base[name])
    for suf in ('','L'):
        grid,f=distribution(base['weights'+suf].astype(float),db.y[a])
        for name in ('Qmed','Qmean'):
            add(name+suf,point=base[name+suf],cdf=(grid,f))
    for cohort,tag in [('all','standard'),('boron','0'),('leaving','1'),('joint','both')]:
        u,v,arms=rec[tag]
        assert set(u)<=set(a) and set(v)<=set(b)
        if cohort!='all':
            roles=[0,1] if tag=='both' else [int(tag)]
            centers=db.centers[np.r_[u,v]][:,roles]
            assert (centers>=0).all() and (np.diff(np.sort(centers,axis=2),axis=2)>0).all()
        for name,(w,_,_) in arms.items():
            add(name,ix=v,cohort=cohort,cdf=distribution(w.astype(float),db.y[u]))
    grid,G,L=cdfs(*pair_weights(task),db.y[a])
    for arm,alpha in z['alpha'].items():
        if arm=='point':add(arm,point=obs.G+alpha*(obs.L-obs.G))
        else:add(arm,cdf=(grid,G+alpha[:,None]*(L-G)))
    for name in ('G','L'):
        assert np.array_equal(result['all',{'G':'F0','L':'R3'}[name]].point,obs[name])
    return result

def metric(t):
    s=t[t.selected]
    high=t.y.ge(80)
    hits=int(s.y.ge(80).sum())
    out=dict(n=len(t),positives=int(high.sum()),K=len(s),hits=hits,precision=hits/len(s),recall=hits/high.sum(),
             enrichment=hits/len(s)/high.mean(),selected_y=s.y.mean(),AP=average_precision_score(high,t.score))
    if 'point' in t:
        e=t.point-t.y
        out.update(MAE=t.ae.mean(),RMSE=np.sqrt((e**2).mean()),Bias=e.mean(),
                   R2=1-(e**2).sum()/((t.y-t.y.mean())**2).sum(),locked_n=t.locked.sum(),
                   locked_misses=(t.locked&~high).sum(),locked_MAE=t.ae[t.locked].mean())
    if 'p' in t:out.update(Brier=t.brier.mean(),mean_p=t.p.mean())
    if 'lo' in t:
        out.update(CRPS=t.crps.mean(),coverage=t.y.between(t.lo,t.hi).mean(),width=(t.hi-t.lo).mean())
    return out

def report(plans):
    scores=[];bands=[];calibration=[];support=[]
    for proto in PROTOCOLS:
        keys=[k for k in plans if k[:-2]==proto]
        bags=[get('p5/'+k+'.pkl') for k in keys]
        for co,m in bags[0]:
            parts=[bag[co,m] for bag in bags]
            for k,t in [*zip(keys,parts),('pooled',pd.concat(parts,ignore_index=True))]:
                assert not t.id.duplicated().any()
                ident=dict(protocol=proto,key=k,cohort=co,model=m)
                scores.append({**ident,**metric(t)})
                if co!='all':continue
                if 'point' in t:
                    for tag,r in t.groupby('band'):
                        bands.append(dict(**ident,band=tag,n=len(r),MAE=r.ae.mean(),
                                          CRPS=r.crps.mean() if 'crps' in r else np.nan))
                if 'p' in t and k=='pooled':
                    for j,r in t.groupby(np.minimum(np.floor(t.p*10),9).astype(int)):
                        calibration.append(dict(**ident,bin=j,n=len(r),predicted=r.p.mean(),actual=r.y.ge(80).mean()))
        features=pd.concat([load_bank(k,0) for k in keys],ignore_index=True)
        for m in ['F0','R2','R3','F2','F4']:
            test=pd.concat([bag['all',m] for bag in bags],ignore_index=True)
            for col in ['Gjoint','Ljoint','JG','JL']:
                mask=features.valid==1
                support.append(dict(protocol=proto,model=m,measure=col,n=int(mask.sum()),
                    error_r=corr(features[col][mask],test.ae[mask]),crps_r=corr(features[col][mask],test.crps[mask])))
    for arr,name in [(scores,'performance'),(bands,'regions'),(calibration,'calibration'),(support,'support')]:
        pd.DataFrame(arr).to_csv('p5_'+name+'.csv',index=False)
    from figures import chart,plt
    f=pd.DataFrame(scores)
    t=f[(f.key=='pooled')&(f.cohort=='all')]
    for metric_name,arms,label in [('MAE',['historical','RF','F0','R3','F4'],'MAE (percentage points)'),
                                   ('hits',['historical','RF','F0','F4','target'],'Hits above or at 80%')]:
        chart(t.pivot(index='protocol',columns='model',values=metric_name)[arms],
              'Outer folds pooled after within-fold selection',label,'p5_'+metric_name+'.png')
    fig,axs=plt.subplots(1,3,figsize=(11,3.7),sharey=True)
    c=pd.DataFrame(calibration)
    for ax,p in zip(axs,PROTOCOLS):
        ax.plot([0,1],[0,1],ls=':',color='grey')
        for arm in ['RFclass','XGBclass','F0','F4','target']:
            r=c[(c.protocol==p)&(c.model==arm)]
            ax.plot(r.predicted,r.actual,'o-',label=arm,ms=3,lw=1)
        ax.set(xlim=(0,1),ylim=(0,1),title=p,xlabel='Predicted probability')
    axs[0].set_ylabel('Observed frequency')
    axs[-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig('p5_calibration.png',dpi=155)
    plt.close()

def main():
    plans=db.setup()
    assert all((P/f'p4/{k}.pkl').exists() for k in plans)
    for key in plans:
        path='p5/'+key+'.pkl'
        fresh=locked_data(key)
        if not (P/path).exists():put(path,fresh)
        stored=get(path)
        assert fresh.keys()==stored.keys()
        for arm,t in fresh.items():
            for c in t:
                assert np.allclose(t[c],stored[arm][c],atol=1e-7,rtol=1e-7),(key,arm,c)
        print(key,len(fresh),flush=True)
    report(plans)
if __name__=='__main__':main()
