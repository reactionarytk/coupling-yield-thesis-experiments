"""Independent outer evaluation. Predictions are frozen before scoring."""
import experiment as t
from experiment import *
import joblib
from sklearn.metrics import average_precision_score
base_names={'RF':'historical','RFtuned':'RF','XGB':'XGB','QRF':'Qmed','F1':'F1','F2':'F2','F4':'F4'}
def readfold(k,seeds,abl=False,tree=False):
    a,c,b,g,bank=t.plans[k]
    bag=get('p5/'+k+'.pkl')
    result={}
    for name,m in base_names.items():
        df=bag['all',m]
        assert np.array_equal(df.id,t.ids[b]) and np.allclose(df.y,t.y[b])
        result[name,0]=df.point.to_numpy()
    assert np.array_equal(top(result['RF',0],t.ids[b]),bag['all','historical'].selected)
    if tree:
        v,objs,_=joblib.load(ROOT/'extra'/(k+'.joblib'))
        assert np.array_equal(v,b)
        for name,(_,pred,_,_) in objs.items():result[name,0]=pred
    for seed in seeds:
        for m in ['M3','M4']+(['noSpace','noLocal','noBias','noDelta'] if abl and seed==524 else []):
            tag='seed'+str(seed) if m in ('M3','M4') else 'ablate'
            x=torch.load(folder(tag)/f'{k}_0_{m}_{seed}.pt',weights_only=False)
            assert np.array_equal(b,x['indices']) and x['signature']==sha([CONFIG,k,0,m,seed,t.ids[a].tolist(),t.ids[b].tolist()])
            result[m,seed]=x['pred']
    return result
def numbers(z,y,mask,lock):
    high=y>=80
    d=z-y
    return dict(n=len(y),MAE=abs(d).mean(),RMSE=np.sqrt((d*d).mean()),R2=1-d@d/((y-y.mean())**2).sum(),
        Bias=d.mean(),K=mask.sum(),hits=high[mask].sum(),precision=high[mask].mean(),recall=high[mask].sum()/high.sum(),
        enrichment=high[mask].mean()/high.mean(),selected_y=y[mask].mean(),AP=average_precision_score(high,z),
        fixed_n=lock.sum(),fixed_misses=(~high[lock]).sum(),fixed_MAE=abs(d[lock]).mean(),fixed_over10=(d[lock]>10).mean())
def summary(seeds,abl,tree):
    t.init()
    outs=[];folds=[];training=[];series=[]
    for proto in PROTOCOLS:
        agg={}
        for k,(a,c,b,g,_) in t.plans.items():
            if k[:-2]!=proto:continue
            res=readfold(k,seeds,abl,tree)
            lock=top(res['RF',0],t.ids[b])
            for (m,seed),z in res.items():
                pick=top(z,t.ids[b]);yy=t.y[b]
                agg.setdefault((m,seed),[]).append((z,yy,pick,lock))
                folds.append(dict(protocol=proto,key=k,model=m,seed=seed,**numbers(z,yy,pick,lock)))
        for (m,seed),parts in agg.items():
            outs.append(dict(protocol=proto,model=m,seed=seed,**numbers(*(np.concatenate(v) for v in zip(*parts)))))
    df=pd.DataFrame(outs)
    ref=pd.read_csv(HERE/'p5_performance.csv')
    for m,name in base_names.items():
        for p in PROTOCOLS:
            orig=ref[(ref.model==name)&(ref.key=='pooled')&(ref.protocol==p)&(ref.cohort=='all')]
            assert np.isclose(orig.MAE.iloc[0],df[(df.protocol==p)&(df.model==m)].MAE.iloc[0])
    for path in sorted((ROOT/'runs').glob('*/*.pt')):
        if path.parent.name not in ['dev']+['seed'+str(s) for s in seeds]+(['ablate'] if abl else []):continue
        q=torch.load(path,weights_only=False)
        tag={f:q[f] for f in ['key','i','mode','seed']}
        for z in q['history']:series.append(dict(**tag,**z))
        training.append(dict(**tag,epochs=len(q['history']),params=q['parameters'],training_s=q['elapsed'],
           inference_s=q['inference'],peak_worker_rss_MiB=q['rss'],device='cpu',gpu_allocated_bytes=0,
           last_train_MAE=q['history'][-1]['training_MAE'],max_gradient_norm=max(v['max_grad'] for v in q['history'])))
    pd.DataFrame(training).to_csv('training_diagnostics.csv',index=False)
    pd.DataFrame(series).to_csv('curves.csv',index=False)
    pd.DataFrame(folds).to_csv('fold_metrics.csv',index=False)
    df[df.seed==0].to_csv('baseline_metrics.csv',index=False)
    df[df.seed.isin([0,524])].to_csv('overall_metrics.csv',index=False)
    df.to_csv('high_yield_metrics.csv',index=False)
    nn=df[df.model.isin(['M3','M4'])].copy()
    nn['across_seed_sd']=nn.groupby(['protocol','model']).MAE.transform('std')
    nn['across_seed_mean']=nn.groupby(['protocol','model']).MAE.transform('mean')
    nn.to_csv('seed_metrics.csv',index=False)
    if abl:df[(df.seed==524)].to_csv('ablation_metrics.csv',index=False)
    print(df.pivot(index=['model','seed'],columns='protocol',values='MAE').round(4))
if __name__=='__main__':
    summary(list(range(524,524+int(sys.argv[1]))),'abl' in sys.argv,'tree' in sys.argv)
