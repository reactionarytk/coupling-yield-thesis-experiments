"""All model choices frozen before scoring. Fixed protocol weights only."""
from train import *
from sklearn.metrics import r2_score
N=3000
def order(s,idx):
    tie=ids[idx].astype('uint64')*np.uint64(11400714819323198485)
    return np.lexsort((tie,s))[::-1]
def select(s,idx,f,frac):
    keep=np.zeros(len(s),bool)
    for j in np.unique(f):
        w=np.flatnonzero(f==j)
        keep[w[order(s[w],idx[w])[:round(len(w)*frac)]]]=True
    return keep
def stats(t,p):
    e=p-t
    return dict(n=len(t),mae=abs(e).mean(),rmse=np.sqrt(np.mean(e**2)),bias=e.mean(),r2=r2_score(t,p))
def predict_fold(k):
    a,c,b,g,_=tasks[k];z=read('out_'+k)
    assert np.array_equal(z['idx'],np.r_[c,b])
    t=len(c)
    preds={s:z[s][-len(b):] for s in [*schema,'RF','MAE','MSE','basic','risk','novel','prob','AP','F2','BY','F4','BYprob','F2prob'] if s in z}
    for s in ('constant','adapt'):
        scale=np.ones(len(b)+len(c)) if s=='constant' else z['risk']
        sc=abs(y[c]-z['MAE'][:t])/scale[:t]
        cutoff=np.sort(sc)[min(t,int(np.ceil(.90*(t+1))))-1]
        preds[s]=scale[t:]*cutoff
    assert all(np.isfinite(m).all() for m in preds.values())
    return preds
def combine(protocol,ff=range(1,6)):
    ks=[protocol+'_'+str(i) for i in ff]
    chunks=[predict_fold(k) for k in ks]
    idx=np.concatenate([tasks[k][2] for k in ks])
    f=np.concatenate([np.repeat(int(k[-1]),len(tasks[k][2])) for k in ks])
    g=np.concatenate([tasks[k][3][tasks[k][2]] for k in ks])
    assert len(idx)==len(set(idx)) and len(set(g))==len(set(zip(g,f)))
    return idx,f,g,{k:np.concatenate([r[k] for r in chunks]) for k in chunks[0]}
def estimates(v):
    return [k for k in v if k not in ('basic','risk','novel','prob','AP','BYprob','F2prob','constant','adapt')]
def screening(v):
    return [k for k in ['RF','MAE','MSE','AP','prob','BY','BYprob','F2prob'] if k in v]
def ci(d,point,metric,x,meta):
    lo,hi=np.quantile(x,[.025,.975])
    d.append(dict(**meta,metric=metric,gain=point,low=lo,high=hi))
def paired(tab,proto,idx,f,g,v):
    t=y[idx]
    contrasts=[('RF','MAE'),('RF','MSE'),('J','U'),('J','exact'),('J','W'),('J','Z'),('J','MAE'),
        ('add','J'),('S','J'),('MAE','MSE'),('BY','MAE'),('BY','MSE'),('F2','MAE'),('F4','MAE')]
    contrasts=[(a,b) for a,b in contrasts if a in v]
    e=lambda s:abs(v[s]-t)
    a=np.column_stack([np.ones(len(t)),t,t*t]+[fn(u)-fn(w) for u,w in contrasts for fn in (e,lambda s:e(s)**2)])
    rs=np.random.default_rng(524);agg=np.zeros((N+1,a.shape[1]));agg[0]=a.sum(0)
    for j in np.unique(f):
        loc=f==j;vals,ix=np.unique(g[loc],return_inverse=True);n=len(vals)
        bank=np.column_stack([np.bincount(ix,weights=col) for col in a[loc].T])
        for b in range(1,N+1,300):
            agg[b:b+300]+=rs.multinomial(n,np.full(n,1/n),size=300)@bank
    count,sy,syy=agg[:,:3].T;den=syy-sy**2/count
    for j,(u,w) in enumerate(contrasts):
        d=dict(protocol=proto,control=u,method=w,groups=len(set(g)))
        for name,r in [('mae',agg[:,3+2*j]/count),('r2',agg[:,4+2*j]/den)]:
            ci(tab,r[0],name,r[1:],d)
def rerank(tab,proto,idx,f,g,v):
    t=y[idx];loss=abs(t-v['MAE']); high=(t>=80).astype(float)
    val={k:np.zeros(N+1) for k in screening(v)+['risk','basic','level']}
    dens={.1:np.zeros(N+1),.5:np.zeros(N+1)}
    rng=np.random.default_rng(524)
    for j in np.unique(f):
        loc=f==j; labels,ix=np.unique(g[loc],return_inverse=True);n=len(labels)
        aa={m:order(s[loc],idx[loc]) for m,s in dict(**{m:v[m] for m in screening(v)},risk=-v['risk'],basic=-v['basic'],level=v['MAE']).items()}
        for l in range(0,N+1,250):
            u=min(N+1,l+250);w=rng.multinomial(n,np.full(n,1/n),size=u-l)[:,ix].astype('i')
            if l==0:w[0]=1
            for frac in (.1,.5):
                K=np.maximum(1,np.rint(frac*w.sum(1))).astype('i')
                dens[frac][l:u]+=K
                target=high[loc] if frac==.1 else loss[loc]
                for m in (screening(v) if frac==.1 else ['risk','basic','level']):
                    r=aa[m];h=w[:,r];remaining=K[:,None]-np.cumsum(h,axis=1,dtype='i')+h
                    take=np.minimum(h,np.maximum(0,remaining))
                    assert np.all(take.sum(1)==K)
                    val[m][l:u]+=take@target[r]
    for u in ['RF','BY','F2prob','BYprob']:
        if u not in val:continue
        for m in ('MAE','MSE','prob','AP'):
            a=val[m]-val[u]
            assert val[m][0]==high[select(v[m],idx,f,.1)].sum()
            ci(tab,a[0],'extra_hits',a[1:],dict(protocol=proto,control=u,method=m))
    for u in ['basic','level']:
        a=(val[u]-val['risk'])/dens[.5]
        ci(tab,a[0],'mae50',a[1:],dict(protocol=proto,control=u,method='risk'))
def summary():
    main=[]; sub=[];rank=[];risk=[];interval=[];paired_results=[];rr=[]
    for proto in dict.fromkeys(k[:-2] for k in tasks):
        idx,f,g,v=combine(proto);t=y[idx];novel=v['novel']
        fixed=select(v['RF'],idx,f,.1)
        for j in range(6):
            sl=(f==j) if j else np.ones(len(t),bool)
            r=dict(protocol=proto,fold=j)
            for m in estimates(v):
                main.append(dict(**r,model=m,**stats(t[sl],v[m][sl]),fixed_mae=abs(v[m]-t)[fixed&sl].mean()))
                if not j:
                    for name,s in [('novel',novel),('shared',~novel),('low',t<=30),('high',t>=80),('middle',(t>30)&(t<80))]:
                        if s.sum()>1:sub.append(dict(**r,model=m,group=name,**stats(t[s],v[m][s])))
            for m in screening(v):
                mask=select(v[m],idx,f,.1)&sl;high=t>=80
                k=mask.sum();hit=high[mask].sum()
                rank.append(dict(**r,model=m,k=k,hits=hit,precision=hit/k,recall=hit/high[sl].sum(),enrich=hit/k/high[sl].mean(),
                     ap=average_precision_score(high[sl],v[m][sl]),selected_y=t[mask].mean(),
                     brier=np.mean((v[m][sl]-high[sl])**2) if m in ['prob','AP','BYprob','F2prob'] else np.nan))
            for name in ('constant','adapt'):
                lo=np.maximum(0,v['MAE']-v[name]);hi=np.minimum(100,v['MAE']+v[name])
                for region,mask in [('all',sl),('novel',sl&novel),('shared',sl&~novel)]:
                    if not mask.any():continue
                    excess=(lo-t).clip(min=0)+(t-hi).clip(min=0)
                    interval.append(dict(**r,method=name,region=region,n=mask.sum(),coverage=(excess[mask]==0).mean(),
                        width=(hi-lo)[mask].mean(),interval_score=(hi-lo+20*excess)[mask].mean()))
        for name,scores in [('level',v['MAE']),('basic',-v['basic']),('risk',-v['risk'])]:
            for frac in (.25,.50,.75,1.):
                keep=select(scores,idx,f,frac);ae=abs(t-v['MAE'])
                risk.append(dict(protocol=proto,method=name,fraction=frac,n=keep.sum(),mae=ae[keep].mean(),
                    rejected=ae[~keep].mean() if frac<1 else np.nan,rf_same=abs(t-v['RF'])[keep].mean(),
                    by_same=abs(t-v['BY'])[keep].mean() if 'BY' in v else np.nan,
                    high=(t[keep]>=80).mean(),low=(t[keep]<=30).mean(),novel=novel[keep].mean()))
        paired(paired_results,proto,idx,f,g,v)
        rerank(rr,proto,idx,f,g,v)
        print(proto,'complete',flush=True)
    for tag,data in [('metrics',main),('subgroups',sub),('rank',rank),('risk',risk),('intervals',interval),('paired',paired_results),('rerank',rr)]:write(tag,data)
def literature():
    src=Path(os.environ['LB3'])
    res=[];pair=[];files={}
    for name,ff in [('GNAN500',[1,2]),('YieldBERT_plain',[1]),('GINE',[1,2,3,4,5])]:
        paths=[]
        for j in ff:
            k='product_scaffold_'+str(j)
            f=src/(('G1' if name=='GNAN500' else 'GINE')+'_'+k+'.npz')
            if name=='YieldBERT_plain':f=next((src/'bert').glob('B_'+k+'_0_*_plain.npz'))
            paths.append(f)
        if any(not f.exists() for f in paths):continue
        idx,folds,g,v=combine('product_scaffold',ff)
        pred=[]
        for j,path in zip(ff,paths):
            with np.load(path,allow_pickle=False) as r:
                assert np.array_equal(r['idx'],idx[folds==j])
                if name=='GNAN500':assert int(r['epoch'])==500
                pred.extend(r['pred'].reshape(-1))
                files[path.name]=digest(path)
        v[name]=np.array(pred);t=y[idx]
        for m in (name,'MAE','MSE','BY','RF','F2'):
            keep=select(v[m],idx,folds,.1)
            res.append(dict(compare=name,folds=len(ff),model=m,**stats(t,v[m]),hits=int((t[keep]>=80).sum()),budget=keep.sum()))
        rs=np.random.default_rng(524)
        dv=abs(t-v[name])-abs(t-v['MAE'])
        num=np.zeros(N);den=np.zeros(N)
        for j in ff:
            u=folds==j;lab,ix=np.unique(g[u],return_inverse=True);n=len(lab)
            w=rs.multinomial(n,np.full(n,1/n),size=N)
            num+=w@np.bincount(ix,weights=dv[u]);den+=w@np.bincount(ix)
        ci(pair,dv.mean(),'mae',num/den,dict(compare=name,folds=len(ff),control=name,method='MAE'))
    log('literature_hashes',files);write('matched',res);write('matched_ci',pair)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        if 'matched' in sys.argv:literature()
        if 'test' in sys.argv:summary()
