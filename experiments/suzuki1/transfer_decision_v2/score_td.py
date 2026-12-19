"""Locked outer evaluation for TD2. Resample split groups within folds, rerank duplicates."""
from fit_td import D,O,spl,ids,y,load,checks,tasks,digest,sign,read,save
import numpy as np
import csv,sys
from sklearn.metrics import average_precision_score,roc_auc_score
from assessment import order
from pathlib import Path
P=['recipe','product_scaffold','boryl_unseen','leaving_unseen','block','random']
REG=['RF','ST','J','W','Kadd','Klinear','K','generic','adaptive']
POL=['RF','RFcls','ST','STprob','Kprob','Abhi','Afhi','Abutil','Afutil','Sbhi','Sfhi','Sfutil']
ALARM=['Abbad','Afbad','Sbbad','Sfbad']
MAE=[('Kadd','K'),('Klinear','K'),('ST','adaptive'),('RF','adaptive'),('generic','adaptive'),('K','adaptive'),('ST','K'),('W','K')]
DEC=[('STprob','Afhi'),('RF','Afhi'),('RFcls','Afhi'),('Kprob','Afhi'),('Abhi','Afhi'),('Sfhi','Afhi'),('Afhi','Afutil'),('STprob','Afutil'),('Abutil','Afutil'),('STprob','Sfhi'),('ST','Afhi')]
N=3000
def dump(name,rows):
    def fmt(v):return f'{v:.8g}' if isinstance(v,(np.floating,float)) and np.isfinite(v) else ('' if isinstance(v,(np.floating,float)) else str(v))
    with (D/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader()
        for r in rows:w.writerow({k:fmt(z) for k,z in r.items()})
def verified():
    a=read(D/'lock.json')
    assert a['signature']==sign and len(a['fitfiles'])==90
    for k,h in a['fitfiles'].items():assert digest(O/k)==h
def collect(p):
    records=[]
    for j in range(1,6):
        k=p+'_'+str(j)
        a,c,b,g,cv=checks(k)
        pred=load('dec_'+k)
        assert np.array_equal(pred['idx'],np.r_[c,b])
        v={x:r[len(c):] for x,r in pred.items() if x!='signature'}
        v.update(f=np.full(len(b),j),g=g[b])
        records.append(v)
    d={x:np.concatenate([v[x] for v in records]) for x in records[0]}
    assert len(set(d['idx']))==len(d['idx'])==(4609 if p in P[2:4] else 4613)
    assert len(set(d['g']))==len(set(zip(d['g'],d['f'])))
    if p=='recipe':assert d['novel'].all()
    return d
def picks(v,k,rate):
    out=np.zeros(len(v['idx']),bool)
    for j in range(1,6):
        ix=np.flatnonzero(v['f']==j)
        rank=order(v[k][ix],v['idx'][ix])
        out[ix[rank[:round(rate*len(ix))]]]=True
    return out
def metrics(p,v):
    t=y[v['idx']];g=v['g'];high=t>=80;low=t<50
    assert not (high&low).any()
    select={(k,r):picks(v,k,r) for k in POL for r in [.05,.10,.20]}
    alarm={k:picks(v,k,.2) for k in ALARM}
    fixed=select['RF',.10]
    np.savez_compressed(O/('lists_'+p+'.npz'),idx=v['idx'],fold=v['f'],**{k+str(round(100*r)):m for (k,r),m in select.items()},**alarm)
    reg=[];risk=[];dec=[];byfold=[]
    for j in range(6):
        sl=v['f']==j if j else np.ones(len(t),bool)
        meta=dict(protocol=p,fold=j,n=sl.sum(),groups=len(set(g[sl])))
        for k in REG:
            for name,b in [('all',sl),('novel',sl&v['novel']),('shared',sl&~v['novel'])]:
                if (j and name!='all') or b.sum()<2:continue
                err=v[k][b]-t[b];ab=abs(err)
                b0=sl&fixed
                if not j:
                    reg.append(dict(protocol=p,subset=name,model=k,n=int(b.sum()),groups=len(set(g[b])),mae=ab.mean(),
                      rmse=np.sqrt((err**2).mean()),r2=1-(err**2).sum()/np.square(t[b]-t[b].mean()).sum(),
                      bias=err.mean(),severe=(ab>20).mean(),fixed_n=(b0&b).sum(),fixed_mae=abs(t[b0&b]-v[k][b0&b]).mean() if np.any(b0&b) else np.nan))
                else:
                    byfold.append(dict(**meta,task='point',model=k,mae=ab.mean(),budget=b0.sum(),fixed_mae=abs(t[b0]-v[k][b0]).mean(),hits='',low='',serious='',caught=''))
        for k,flags in alarm.items():
            err=abs(t-v['adaptive' if k.startswith('A') else 'ST']);bad=err>20
            caught=bad&flags&sl;m=sl&flags;safe=sl&~flags
            if not j:
                risk.append(dict(protocol=p,model=k,n=sl.sum(),bad=bad.sum(),flag=m.sum(),caught=caught.sum(),miss=bad.sum()-caught.sum(),recall=caught.sum()/bad.sum(),precision=caught.sum()/m.sum(),
                    all_mae=err.mean(),kept_mae=err[safe].mean(),kept_severe=bad[safe].mean(),review_mae=err[m].mean(),ap=average_precision_score(bad,v[k]),auc=roc_auc_score(bad,v[k]),brier=np.mean((bad-v[k])**2)))
            else:byfold.append(dict(**meta,task='review',model=k,mae=err[safe].mean(),budget=m.sum(),fixed_mae='',hits='',low='',serious=bad[sl].sum(),caught=caught.sum()))
        for (k,r),flags in select.items():
            if j and r!=.10:continue
            m=sl&flags;h=high[m].sum();l=low[m].sum()
            if not j:
                prob=k not in ('RF','ST') and not k.endswith('util')
                dec.append(dict(protocol=p,model=k,rate=r,n=sl.sum(),quota=m.sum(),hits=h,low=l,precision=h/m.sum(),recall=h/high.sum(),
                   enrichment=high[m].mean()/high.mean(),yield_mean=t[m].mean(),utility=h-.5*l,ap=average_precision_score(high,v[k]),
                   brier=np.square(high-v[k]).mean() if prob else np.nan,common_with_RF=(m&fixed).sum()))
            else:byfold.append(dict(**meta,task='top10',model=k,mae='',budget=m.sum(),fixed_mae='',hits=h,low=l,serious='',caught=''))
    return reg,risk,dec,byfold
def resample(p,v):
    t=y[v['idx']];hi=t>=80;lo=t<50;novel=v['novel']
    loss={m:abs(t-v[m]) for m in REG}
    obs=np.column_stack([np.ones(len(t)),novel,loss['adaptive']>20,loss['ST']>20]+[loss[a]-loss[b] for a,b in MAE]+[(loss['ST']-loss['adaptive'])*novel,(loss['Kadd']-loss['K'])*novel])
    sums=np.zeros((N+1,obs.shape[1]))
    R={k:np.zeros(N+1) for k in ALARM}
    hit={k:np.zeros(N+1) for k in POL}
    lose={k:np.zeros(N+1) for k in POL}
    fixed=np.zeros(N+1);nf=np.zeros(N+1)
    rng=np.random.default_rng(524)
    for j in range(1,6):
        sl=v['f']==j
        gg,iv=np.unique(v['g'][sl],return_inverse=True);n=len(gg)
        ranks={k:order(v[k][sl],v['idx'][sl]) for k in ALARM+POL}
        for start in range(0,N+1,120):
            end=min(N+1,start+120);a=slice(start,end)
            w=rng.multinomial(n,np.full(n,1/n),size=end-start)[:,iv].astype(np.int32)
            if start==0:w[0]=1
            sums[a]+=w@obs[sl]
            size=w.sum(1)
            for k,ix in ranks.items():
                ww=w[:,ix]
                rate=.20 if k in R else .10
                m=np.rint(size*rate).astype('i')
                take=np.minimum(ww,np.maximum(0,m[:,None]-np.cumsum(ww,axis=1,dtype='i')+ww))
                assert np.all(take.sum(1)==m)
                if k in R:
                    z=loss['adaptive' if k.startswith('A') else 'ST'][sl][ix]>20
                    R[k][a]+=take@z
                else:
                    hit[k][a]+=take@hi[sl][ix]
                    lose[k][a]+=take@lo[sl][ix]
            # Fixed list paired errors: preserve the original list and resample its groups with the rest.
            keep=np.zeros(len(iv));ix=ranks['RF'][:round(len(iv)*.10)];keep[ix]=1
            nf[a]+=w@keep
            fixed[a]+=w@(keep*(loss['RF']-loss['adaptive'])[sl])
    for k in POL:
        m=picks(v,k,.1)
        assert hit[k][0]==hi[m].sum() and lose[k][0]==lo[m].sum()
    for k in R:
        m=picks(v,k,.2)
        assert R[k][0]==(loss['adaptive' if k.startswith('A') else 'ST'][m]>20).sum()
    out=[]
    def pair(a,b,metric,vec,primary=False):
        z=vec[1:];assert np.isfinite(z).all()
        l,h=np.quantile(z,[.025,.975])
        raw=min(1.,2*(1+min(np.sum(z<=0),np.sum(z>=0)))/(N+1))
        out.append(dict(protocol=p,groups=len(set(v['g'])),reference=a,method=b,metric=metric,primary=int(primary and p=='recipe'),
             gain=vec[0],low=l,high=h,sign_tail=raw,holm=''))
    for i,(a,b) in enumerate(MAE):
        pair(a,b,'mae_reduction',sums[:,4+i]/sums[:,0],i in [0,2])
    if sums[:,1].min()>0 and p!='recipe':
        pair('ST','adaptive','novel_mae_reduction',sums[:,-2]/sums[:,1])
        pair('Kadd','K','novel_mae_reduction',sums[:,-1]/sums[:,1])
    pair('RF','adaptive','fixed_mae_reduction',fixed/nf)
    for i,(a,b) in enumerate([('Abbad','Afbad'),('Sbbad','Sfbad')]):
        pair(a,b,'recall_gain_pp',100*(R[b]-R[a])/sums[:,2+i],i==0)
        pair('random20',b,'recall_gain_pp',100*R[b]/sums[:,2+i]-20)
    for a,b in DEC:
        dh=hit[b]-hit[a];dl=lose[a]-lose[b]
        pair(a,b,'extra_hits',dh,a=='STprob' and b=='Afhi')
        pair(a,b,'avoided_low',dl)
        pair(a,b,'utility_gain',dh+.5*dl)
    return out
def adjust(rows):
    r=sorted([v for v in rows if v['primary']],key=lambda v:v['sign_tail'])
    assert len(r)==4
    last=0
    for i,v in enumerate(r):
        last=max(last,min(1,(4-i)*v['sign_tail']));v['holm']=last
if __name__=='__main__':
    verified()
    tables=[[] for _ in range(5)]
    for p in P:
        v=collect(p)
        for dest,rows in zip(tables,[*metrics(p,v),resample(p,v)]):dest.extend(rows)
        print('scored',p,flush=True)
    adjust(tables[-1])
    files=['performance','alarms','selection','folds','paired']
    for name,rows in zip(files,tables):dump(name,rows)
    save(D/'verification.json',dict(protocol=digest(D/'protocol.json'),scoring=digest(Path(__file__)),lock=digest(D/'lock.json'),
        outputs={k:digest(D/(k+'.csv')) for k in files},lists={p:digest(O/('lists_'+p+'.npz')) for p in P},test_folds=30,group_resamples=N))
