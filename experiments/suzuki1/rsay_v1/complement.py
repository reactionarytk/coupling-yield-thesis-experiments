from nested import archived
"""P3. No held-out outcome is used for expert selection or support construction."""
from forest import *
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

generic=['Gess','Less','Gsd','Lsd','diff','overlap','B','pg','pl']
role=['Gleft','Gright','Gjoint','seenA','seenB','LAess','LBess','GAess','GBess']
site=['Lleft','Lright','Ljoint','valid']
full=generic+role+site+['JG','JL']

def score(grid,cdf,y):
    # Integrate the step functions exactly, splitting also at the response.
    lo=np.r_[0.,grid]/100
    hi=np.r_[grid,100.]/100
    f=np.column_stack([np.zeros(len(cdf)),cdf])
    u=np.minimum(np.maximum(np.asarray(y)[:,None]/100-lo,0),hi-lo)
    return np.sum(f*f*u+(1-f)**2*(hi-lo-u),axis=1)

def p1(name):
    base='p1' if (P/'p1'/name).exists() else 'replay'
    return get(base+'/'+name)

def pair_weights(task):
    key,i,a,b=task
    g=p1(f'pred/{key}-{i}.pkl')['weights'].astype(float)
    rec=get(f'p2/library/{key}-{i}.pkl')
    if i:l=rec['nested3'][0]
    else:
        tr,te,arms=rec['standard']
        assert np.array_equal(tr,a) and np.array_equal(te,b)
        l=arms['R3'][0]
    assert l.shape==g.shape==(len(b),len(a))
    assert np.allclose(g.sum(1),1) and np.allclose(l.sum(1),1)
    return g,l.astype(float)

def cdfs(w,l,y):
    grid,G=distribution(w,y)
    _,L=distribution(l,y)
    return grid,G,L

def ess(w):
    return 1/w.multiply(w).sum(1).A1

def project(w,e):
    return w@sp.csr_matrix((np.ones(len(e)),(np.arange(len(e)),e)),shape=(len(e),int(e.max())+1))

def data(task):
    key,i,a,b=task
    group=db.plans[key][3]
    assert set(group[a]).isdisjoint(group[b])
    db.info(task)
    _,v,band,_=db.supports(task)
    g,l=pair_weights(task)
    y=db.y[a]
    grid,G,L=cdfs(g,l,y)
    d=pd.DataFrame(v,columns=['Gleft','Gright','Gjoint','JG','Lleft','Lright','Ljoint','JL','seenA','seenB','valid'])
    d['idx']=b
    d['band']=band
    for prefix,m,f in [('G',g,G),('L',l,L)]:
        d[prefix+'ess']=ess(m)
        d[prefix+'sd']=np.sqrt(np.maximum(0,m@(y*y)-(m@y)**2))/100
        for side,label in enumerate('AB'):
            d[prefix+label+'ess']=ess(project(m,db.entities[a,side]))
        d['p'+prefix.lower()]=np.clip(p80(grid,f),0,1)
        d[prefix]=quant(grid,f,.5)
    d['overlap']=g.minimum(l).sum(1).A1
    d['covered']=(g.sign().multiply(l)).sum(1).A1
    d['diff']=abs(d.G-d.L)/100
    d['B']=(L-G)**2@np.diff(np.r_[grid,100])/100
    # Test data stop here. Both the response and A are excluded.
    if i:
        y=db.y[b]
        d['y']=y
        d['cg']=score(grid,G,y)
        d['cl']=score(grid,L,y)
        d['A']=(d.cg-d.cl+d.B)/2
        d['dm']=abs(d.G-y)-abs(d.L-y)
        d['dc']=d.cg-d.cl
        d['db']=(d.pg-(y>=80))**2-(d.pl-(y>=80))**2
    return d

def load_bank(key,i):
    return get(f'p3/observable/{key}-{i}.pkl')

def build(task):
    key,i,a,b=task
    name=f'p3/observable/{key}-{i}.pkl'
    if not (P/name).exists():put(name,data(task))

def cross(key,i):
    fit=pd.concat([load_bank(key,i+j) for j in (10,20)],ignore_index=True)
    val=load_bank(key,i)
    a,b=db.plans[key][4][i-1]
    assert sorted(fit.idx)==sorted(a) and np.array_equal(val.idx,b)
    assert set(db.plans[key][3][a]).isdisjoint(db.plans[key][3][b])
    return fit,val

def corr(a,b):
    return np.corrcoef(a,b)[0,1] if len(a)>1 and np.std(a)>1e-12 and np.std(b)>1e-12 else np.nan

def diagnostic(d):
    truth=d.y.ge(80).astype(float)
    ac=(d.A/d.B.clip(lower=1e-15)).clip(0,1)
    ab=(truth-d.pg)/np.where(abs(d.pl-d.pg)>1e-14,d.pl-d.pg,1)
    ma=(abs(d.G-d.y)+abs(d.L-d.y)-abs(d.G-d.L))/2
    out=dict(n=len(d),global_mae=abs(d.G-d.y).mean(),local_mae=abs(d.L-d.y).mean(),
             global_crps=d.cg.mean(),local_crps=d.cl.mean(),global_brier=((d.pg-truth)**2).mean(),
             local_brier=((d.pl-truth)**2).mean(),residual_r=corr(d.G-d.y,d.L-d.y),
             oracle_mae=ma.mean(),oracle_crps=(d.cg+d.B*ac**2-2*d.A*ac).mean(),
             oracle_brier=((truth-(d.pg+ab.clip(0,1)*(d.pl-d.pg)))**2).mean())
    for col in ['Gess','Less','GAess','GBess','LAess','LBess','Gsd','Lsd','overlap','covered','pg','pl','Gjoint','Ljoint','JG','JL']:
        out[col]=d[col].mean()
    for t in ['dm','dc','db']:
        out[t]=d[t].mean()
        out['gain_r_'+t]=corr(d[t],d['fit_'+t])
        out['gain_mse_reduction_'+t]=((d[t]-d['ref_'+t])**2-(d[t]-d['fit_'+t])**2).mean()
    for col in ['Gjoint','Ljoint','JG','JL']:
        z=d[d.valid==1]
        out[col+'_local_error_r']=corr(z[col],abs(z.L-z.y))
    return out

def main():
    plans=db.setup()
    for j,task in enumerate(archived(plans)):
        build(task)
        if j%13==12:print(task[0],flush=True)
    rows=[]
    for key in plans:
        vals=[]
        for i in range(1,5):
            tr,va=cross(key,i)
            sc=StandardScaler().fit(tr[full])
            for t in ['dm','dc','db']:
                reg=Ridge(alpha=100).fit(sc.transform(tr[full]),tr[t])
                va['fit_'+t]=reg.predict(sc.transform(va[full]))
                va['ref_'+t]=tr[t].mean()
            vals.append(va)
        v=pd.concat(vals,ignore_index=True)
        for k,z in [('all',v),*list(v.groupby('band'))]:
            rows.append(dict(key=key,region=k,**diagnostic(z)))
    f=pd.DataFrame(rows)
    f.to_csv('p3_complementarity.csv',index=False)
    from figures import chart
    f=f[f.region=='all'].copy()
    chart(f.groupby(f.key.str[:-2])[['global_mae','local_mae','oracle_mae']].mean(),
          'Development OOF: oracle uses observed outcomes','MAE (percentage points)','p3.png')

if __name__=='__main__':main()
