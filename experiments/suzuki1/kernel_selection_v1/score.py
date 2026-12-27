"""Label scoring and paired, fold-stratified group uncertainty. Positive gains favor target."""
from test import *
import pandas as pd
from collections import defaultdict
def rank(z,b):
    chosen=np.zeros(len(b),bool)
    chosen[np.lexsort((ids[b],-z))[:int(np.ceil(.1*len(b)))]]=True
    return chosen
def stats(yt,v,rf,r):
    e=v-yt
    return dict(n=len(e),mae=np.abs(e).mean(),rmse=np.sqrt(np.mean(e*e)),r2=1-np.mean(e*e)/yt.var(),bias=e.mean(),
                severe=(abs(e)>20).mean(),budget=r.sum(),hits=(yt[r]>=80).sum(),precision=(yt[r]>=80).mean(),
                recall=(yt[r]>=80).sum()/(yt>=80).sum(),selected_y=yt[r].mean(),rf_list_mae=abs(e[rf]).mean())
def resample(rows,primary=False):
    # Each tuple is one test fold: group labels and a matrix of paired differences.
    rng=np.random.default_rng(P['seed'])
    boot=np.zeros((3000,rows[0][1].shape[1]+1))
    count=0
    for labels,x in rows:
        _,ix=np.unique(labels,return_inverse=True)
        mat=np.stack([np.bincount(ix,weights=row) for row in [*x.T,np.ones(len(ix))]],axis=1)
        n=len(mat);count+=n
        for off in range(0,len(boot),100):
            draw=rng.integers(0,n,(100,n))
            freq=np.bincount((draw+np.arange(100)[:,None]*n).ravel(),minlength=100*n).reshape(100,n)
            boot[off:off+100]+=freq@mat
    lo,hi=np.percentile(boot[:,:-1]/boot[:,[-1]],[2.5,97.5],axis=0)
    d=np.concatenate([x for _,x in rows])
    win=(np.vstack([x.mean(0) for _,x in rows])>0).sum(0)
    return [dict(n=len(d),groups=count,folds=len(rows),gain=g,lo=l,hi=h,wins=w) for g,l,h,w in zip(d.mean(0),lo,hi,win)]
def label(cols):
    return next((k for k,v in groups.items() if v==tuple(cols)),'+'.join(NAMES[c] for c in cols if c<46))
def describe(path):
    return '|'.join(f'{label(cols)}:{op}:{eta}' for cols,op,eta in path) or 'base'
def development():
    choices=[];diag=[];fits=0
    for k in keys:
        p,f=k.rsplit('_',1)
        info=read(O/('fit_'+k+'.json'))
        fits+=info['fits']
        ref=read(O/('ref_'+k+'.json'))
        for model,path in info['paths'].items():
            choices.append(dict(split=p,fold=f,model=model,selection=describe(path),width=sum(len(c) for c,_,_ in path),
                                inner_mae=np.mean(info['dev_loss'][model]),dev_gain=np.mean(info['dev_loss']['E0'])-np.mean(info['dev_loss'][model])))
        for candidate in info['trace']:
            if candidate['step'] or 'drop' in candidate:continue
            n=candidate['name']
            rr=ref['ridge'].get(n)
            diag.append(dict(split=p,fold=f,arm=candidate['arm'],feature=n,op=candidate['op'],eta=candidate['eta'],
                             gain=candidate['delta'][0],wins=candidate['delta'][1],net=candidate['net'][0],maskwins=candidate['net'][1],
                             decision=candidate['why'],first=candidate['accepted'],ridge_gain=rr['increment'][0] if rr else None,
                             ridge_ok=int(rr['reason']=='pred_eligible') if rr else None,rf_top5=int(n in [NAMES[i] for i in ref['rf_order'][:5]]) if rr else None))
    pd.DataFrame(choices).to_csv(D/'selection.csv',index=False,float_format='%.8f')
    cols=['split','arm','feature','op','eta']
    table=pd.DataFrame(diag).groupby(cols,as_index=False).agg(dev_gain=('gain','mean'),net_of_masks=('net','mean'),
        passes=('decision',lambda v:sum(v=='eligible')),fails_gain=('decision',lambda v:sum(v=='increment')),
        fails_mask=('decision',lambda v:sum(v=='mask')),first=('first','sum'),ridge_gain=('ridge_gain','mean'),
        ridge_pass_rate=('ridge_ok','mean'),rf_top5_rate=('rf_top5','mean'))
    table.to_csv(D/'diagnostics.csv',index=False,float_format='%.8f')
    return fits
def score():
    stamp=locks()
    manifest=read(O/'prediction_lock.json')
    assert manifest['signature']==stamp
    fits=development()
    models=['RF','K','ST','MKL6','MKL14','E0','E1','E2','E2m','E3','E3s','E3path','E4','E4flat','E4mask','E5','E6','E6mask']
    pairs=[('E0','E6'),('E0','E4'),('E0','E5'),('E0','E1'),('E0','E2'),('E0','E3'),('E1','E4'),('E1','E6'),
           ('E2','E4'),('E2m','E4'),('E3','E4'),('E3','E6'),('E3s','E4flat'),('E3s','E4'),('E3path','E4'),
           ('E4','E5'),('E4','E6'),('E5','E6'),('E6mask','E6'),('E4mask','E4'),('RF','E6'),('RF','E4'),('K','E6'),('K','E4'),
           ('ST','E6'),('MKL14','E6'),('E8','E6'),('scalar_random','E4')]
    summary=[];folds=[];paired=[];deletes=[];sites=[];cpu=[];old=[]
    historical=pd.read_csv(m.D/'metrics.csv')
    for p in splits:
        allv=defaultdict(list);rows=[];sub=defaultdict(list)
        for j in range(1,6):
            k=p+'_'+str(j)
            f=O/('out_'+k+'.npz')
            assert digest(f)==manifest['files'][k]
            z=dict(np.load(f))
            a,c,b,g,cv=checks(k)
            assert np.array_equal(z['idx'],b)
            paths=read(O/('fit_'+k+'.json'))['paths']
            cpu.extend(float(z[h+'_cpu']) for h in ('E0','E4','E6'))
            old.append(float(z['max_base']))
            y=td.y[b];allv['b'].append(b)
            loss={}
            for name in models:
                v=z[name];loss[name]=abs(v-y)
                r=rank(v,b)
                if name=='RF':rf=r
                folds.append(dict(split=p,fold=j,model=name,**stats(y,v,rf,r)))
                allv[name].append(v);allv[name+'mask0'].append(r)
            for arm,rand,tag in [('E6','E8','E7'),('E4','scalar_random','scalar')]:
                loss[rand]=loss[arm]
                if rand in z:
                    loss[rand]=abs(z[rand]-y).mean(0)
                    sub[(rand+'_active',arm)].append((g[b],(loss[rand]-loss[arm])[:,None]))
                for d,(cols,op,e) in enumerate(paths[arm]):
                    diff=abs(z[arm+'_drop'+str(d)]-y)-loss[arm]
                    deletes.append(dict(split=p,fold=j,model=arm,feature=label(cols),op=op,eta=e,n=len(b),removal_cost=diff.mean()))
                if tag+'_ok' not in z:continue
                ok=z[tag+'_ok']
                if not ok.any():continue
                ae=abs(z[tag+'_right'][ok]-y[ok])
                for v in ('near','far'):
                    wrong=abs(z[tag+'_'+v][ok]-y[ok])
                    sub[(tag+'_'+v,tag+'_right')].append((g[b][ok],(wrong-ae)[:,None]))
                    sites.append(dict(split=p,fold=j,model=arm,rule=v,eligible=int(ok.sum()),full=len(b),
                             train_eligible=int(z[tag+'_n_train']),value_changed=z[tag+'_'+v+'_changed'][ok].mean(),
                             right=ae.mean(),wrong=wrong.mean(),gain=(wrong-ae).mean()))
            rows.append((g[b],np.stack([loss[l]-loss[r] for l,r in pairs],axis=1)))
        u={l:np.concatenate(v) for l,v in allv.items()}
        yt=td.y[u['b']]
        assert len(np.unique(u['b']))==len(yt)==(4609 if p in ('boryl_unseen','leaving_unseen') else 4613)
        for name in models:
            s=stats(yt,u[name],u['RFmask0'],u[name+'mask0'])
            summary.append(dict(split=p,model=name,**s))
            if name in ['RF','K','ST','MKL6','MKL14','E0']:
                prev=historical[(historical['split']==p)&(historical.model==('Eq6' if name=='E0' else name))].iloc[0]
                assert all(abs(prev[q]-s[q])<1.e-5 for q in s),(p,name)
        for j,((l,r),result) in enumerate(zip(pairs,resample(rows))):
            paired.append(dict(split=p,reference=l,target=r,primary=int(p=='recipe' and j==0),**result))
        for (l,r),row in sub.items():
            paired.append(dict(split=p,reference=l,target=r,primary=0,**resample(row)[0]))
        print(p,'verified',flush=True)
    for name,x in [('metrics',summary),('folds',folds),('paired',paired),('physics',deletes),('site',sites)]:
        pd.DataFrame(x).to_csv(D/(name+'.csv'),index=False,float_format='%.8f')
    save(D/'validation.json',dict(cases=len(keys),inner=4*len(keys),group_overlap=0,calibration_fitted=False,
        dev_krr_fits=fits,base_replay_max=max(old),baseline_rows_reproduced=36,cpu_checks=len(cpu),cpu_max=max(cpu),
        locked_predictions=digest(O/'prediction_lock.json'),scoring_source=digest(Path(__file__)),dev_sig=read(D/'lock.json')['signature']))
if __name__=='__main__':score()
