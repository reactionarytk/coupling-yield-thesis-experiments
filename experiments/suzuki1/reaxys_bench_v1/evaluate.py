"""Evaluate frozen estimates, never train. Pooled across disjoint folds, separate repeated splits."""
import os,json,sys,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from collections import defaultdict
H=Path(os.environ['BENCH']);D=Path(__file__).parent
q=np.load(H/'data.npz');y=q['y'];ids=q['ids'];keep=q['keep']
spl=json.loads((D/'splits.json').read_text())
digest=lambda x:hashlib.sha256(json.dumps(ids[x].tolist(),separators=(',',':')).encode()).hexdigest()
td=Path(os.environ['TD_OUT']);locks=json.loads((D.parent/'transfer_decision_v2/lock.json').read_text())['fitfiles']
pairs=[('Rea','DRFP'),('Rea','RXNFP'),('Rea','Q9mean'),('Rea','Q9'),('Q9','K'),('NWcv','K'),('NW1','K'),('NWmean','Kmean'),('Kmean','K'),('Kadd','K'),('RF','K'),('K','ST'),('J','ST'),('RF','ST'),('equal','ST'),('single','ST'),
 ('coarseLig','ST'),('fineLig','ST'),('coarse','ST'),('fine','ST'),('DRFP','ST'),('RXNFP','ST'),
 ('coarseLig','Xjoint'),('Xridge','Xmean'),('Xadd','Xjoint'),('Xmean','Xjoint'),
 ('papercoarseLig','Xjoint'),('papercoarseLig','ST'),('paperfineLig','ST'),('paperfine','ST'),('papercoarse','ST'),('DRFP','K'),('RXNFP','K'),
 ('coarseLig','K'),('fineLig','K'),('Rea','K'),('Rea43','Rea'),('Rea43','K')]
F=[];agg=[];results=[];checks=[];selections=[];saved={}
def check(name,key,b):
    f=H/(name+'_'+key+'.npz')
    if not f.exists():return {}
    with np.load(f) as z:
        assert np.array_equal(z['b'],b)
        if name in ('DRFP','RXNFP'):assert z['rounds']==999
        if name.startswith('paper'):
            assert int(z['epochs'])==30 and int(z['optimizer_start'])==0
            assert int(z['updates'])==30*((spl[key]['n_train']+19)//20)
        if name=='solver':
            assert float(z['maxdiff'])<1e-4
            return {m:z[m] for m in ('NW1','NWcv','Kmean','NWmean')}
        if name=='bank':
            assert z['bank'].shape==(len(b),33)
            assert np.allclose(z['bank'][:,z['choices']].mean(1),z['ST'],atol=1e-4)
            assert np.allclose(z['bank'][:,z['choices'][0]],z['single'])
            for i,j in enumerate(z['choices']):
                selections.append(dict(split=key,round=i+1,kernel=['S','add','J','J65','exact','U','U65','V','W','W65','Z'][j//3],readout=['mean','median','average'][j%3]))
            return {m:z[m] for m in z.files if m not in ['b','bank','choices','STprob']}
        return {name:z['p']}
def getrows(k,tag):
    z=np.load(H/('part_'+k+'.npz'));a,b,g=z['a'],z['b'],z['g']
    assert digest(a)==spl[k]['fit'] and digest(b)==spl[k]['test']
    repeated=k.startswith('R90')
    if tag=='common':
        fn=H/('RF023_'+k+'.npz')
        if not fn.exists():return None
        r=np.load(fn);aux=np.load(H/('Rea_'+k+'.npz'))
        if not repeated:
            mask=np.isfinite(np.load(H/'rea43.npy',mmap_mode='r')).all(1)
            assert np.array_equal(a[mask[a]],r['a']) and np.array_equal(b[mask[b]],r['b'])
            g=g[mask[b]]
        else:g=r['b']
        a,b=r['a'],r['b']
        assert np.array_equal(a,aux['a']) and np.array_equal(b,aux['b'])
        p={'Rea':r['Rea'],'Rea43':r['Rea43'],'Rea161':aux['Rea'],'Rea43_161':aux['Rea43']}
        if k.startswith(('recipe_','R90_')):
            for name in ['DRFP','RXNFP']:
                f=H/('sub_'+name+'_'+k+'.npz')
                if not f.exists():continue
                with np.load(f) as sub:
                    assert np.array_equal(a,sub['a']) and np.array_equal(b,sub['b']) and sub['rounds']==999
                    p[name]=sub['p']
        if (H/('same9_'+k+'.npz')).exists():
            s=np.load(H/('same9_'+k+'.npz'))
            assert np.array_equal(a,s['a']) and np.array_equal(b,s['b'])
            p.update(Q9mean=s['Q9mean'],Q9=s['Q9'])
        if (H/('Common_'+k+'.npz')).exists():
            s=np.load(H/('Common_'+k+'.npz'))
            assert np.array_equal(a,s['a']) and np.array_equal(b,s['b'])
            p.update(K=s['K'],Kadd=s['Kadd'])
    else:
        p={}
        if not k.startswith(('B80','R90')):
            file=td/('dec_'+k+'.npz')
            assert hashlib.sha256(file.read_bytes()).hexdigest()==locks[file.name]
            z0=np.load(file);assert np.array_equal(z0['idx'][-len(b):],b)
            p.update({m:z0[m][-len(b):] for m in ('K','Klinear','Kadd','ST','J','RF')})
        for name in ['bank','solver','fine','coarse','fineLig','coarseLig','paperfine','papercoarse','paperfineLig','papercoarseLig','RXNFP','DRFP']:
            p.update(check(name,k,b))
    assert set(a).isdisjoint(b) and keep[a].all() and keep[b].all()
    checks.append(dict(sample=tag,split=k,n_fit=len(a),n_test=len(b),fit=digest(a),test=digest(b),test_groups=len(np.unique(g))))
    if not p:return None
    assert all(v.shape==b.shape and np.isfinite(v).all() for v in p.values())
    return b,g,p
def rank(v,b):
    i=np.lexsort((ids[b],-v))[:int(np.ceil(.10*len(b)))]
    return i
def raw(p,b,ix,rf):
    e=p-y[b]
    return np.array([len(e),abs(e).sum(),np.square(e).sum(),e.sum(),sum(abs(e)>20),len(ix),sum(y[b[ix]]>=80),abs(e[rf]).sum(),len(rf),sum(y[b]>=80),y[b[ix]].sum()])
def metrics(z,ix):
    n,e,m,u,se,k,h,ae,c,pos,ty=z
    return dict(n=int(n),mae=e/n,rmse=np.sqrt(m/n),r2=1-m/(len(ix)*np.var(y[ix])),bias=u/n,severe=se/n,budget=int(k),hits=int(h),precision=h/k,recall=h/pos,selected_y=ty/k,rf_list_mae=ae/c if c else None)
def score(tag,prot,group):
    if any(x is None for x in group):return
    nm=sorted(set.intersection(*[set(z[2]) for z in group]))
    R=prot=='R90'
    assert len(group)==5
    allb=np.concatenate([d[0] for d in group])
    if not R:assert len(np.unique(allb))==len(allb)
    if tag=='full' and not R:assert len(allb)==(4609 if prot in ('boryl_unseen','leaving_unseen') else 4613)
    tests=[(x,y0) for x,y0 in pairs if x in nm and y0 in nm]
    totals=defaultdict(list)
    base=dict(sample=tag,protocol=prot)
    sums=np.zeros((3000,len(tests)+1));tot=np.zeros(len(tests)+1)
    rng=np.random.default_rng(5241225);wins=defaultdict(int);ng=0
    for j,(b,g,p) in enumerate(group):
        rf=rank(p['RF'],b) if 'RF' in p else np.array([],int)
        for name in nm:
            pred=p[name];ix=rank(pred,b)
            s=raw(pred,b,ix,rf);totals[name].append(s)
            F.append(dict(**base,model=name,fold=j+1,**metrics(s,b)))
        if R or not tests:continue
        _,idx=np.unique(g,return_inverse=True)
        z=np.array([abs(p[x]-y[b])-abs(p[q]-y[b]) for x,q in tests]+[np.ones(len(b))]).T
        grad=np.stack([np.bincount(idx,weights=t) for t in z.T]).T
        m=len(grad);ng+=m
        tot+=grad.sum(0)
        for i,t in enumerate(tests):wins[t]+=int(grad.sum(0)[i]>0)
        for start in range(0,3000,100):
            draw=rng.integers(0,m,size=(100,m))
            weights=np.bincount((draw+np.arange(100)[:,None]*m).ravel(),minlength=100*m).reshape(100,m)
            sums[start:start+100]+=weights@grad
    for name,s in totals.items():
        if R:
            df=pd.DataFrame([metrics(row,group[i][0]) for i,row in enumerate(s)])
            metric=df.mean(numeric_only=True).to_dict()
        else:metric=metrics(np.sum(s,0),allb)
        agg.append(dict(**base,model=name,aggregate='split_mean' if R else 'pooled',**metric,fold_mae_sd=np.std([r[1]/r[0] for r in s]),fold_r2_sd=np.std([metrics(row,group[i][0])['r2'] for i,row in enumerate(s)])))
    if R:return
    for i,t in enumerate(tests):
        lo,hi=np.quantile(sums[:,i]/sums[:,-1],[.025,.975])
        results.append(dict(**base,reference=t[0],target=t[1],gain=tot[i]/tot[-1],lo=lo,hi=hi,groups=ng,won= wins[t]))
for tag in ['full','common']:
    for prot in ('recipe','product_scaffold','boryl_unseen','leaving_unseen','block','random','B80','R90'):
        if tag=='common' and prot=='B80':continue
        score(tag,prot,[getrows(prot+'_'+str(j),tag) for j in range(1,6)])
for name,r in [('metrics',agg),('fold_metrics',F),('paired',results),('checks',checks),('greedy_choices',selections)]:
    pd.DataFrame(r).to_csv(D/(name+'.csv'),index=False,float_format='%.7f')
df=pd.DataFrame(results)
df.loc[df.reference.isin(['NW1','NWcv','NWmean','Kmean','Q9'])|df.target.isin(['Q9','Q9mean'])].to_csv(D/'solver_paired.csv',index=False,float_format='%.7f')
print(pd.DataFrame(agg).pivot(index=['sample','model'],columns='protocol',values='mae').round(3).to_string())
