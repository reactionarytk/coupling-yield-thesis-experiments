"""Fold-preserving paired analysis of predictions, no model selection."""
from train import *
import csv,collections,math
from sklearn.metrics import r2_score,average_precision_score
from geometry import export
def emit(name,rows):
    assert rows
    with (HERE/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)
def load(key,i,m):
    with np.load(out/f'fit_{key}_{i}_{m}.npz') as z:
        assert str(z['stamp'])==stamp
        t,c,v,g,banks=plans[key]
        a,b=banks[i-1] if i else (t,v)
        assert np.array_equal(z['a'],a) and np.array_equal(z['b'],b)
        flag=roles(key,i,a,b)&unique
        ok=flag&available
        assert np.array_equal(z['eligible'],ok[b]) and np.array_equal(z['fit_rows'],a[ok[a]])
        assert np.array_equal(z['has'],flag[b])
        pred=z['pred']
        if not i:
            assert np.allclose(pred[:,2:,:][:,:,~ok[b]],pred[:,1:2,:][:,:,~ok[b]])
            assert np.allclose(pred[:,1,:][:,~flag[b]],pred[:,0,:][:,~flag[b]])
        return b,ok[b],pred,z['seen']
def dev():
    records=[]
    for key in plans:
        for m in ('RF','XGB'):
            diff=[];cc=nn=0
            for i in range(1,5):
                b,mask,pred,_=load(key,i,m)
                errors=abs(pred[0][:,mask]-y[b[mask]])
                d=errors[4]-errors[5]
                nn+=len(b);cc+=mask.sum()
                diff.append((d.sum(),len(b)))
            gain=sum(x[0] for x in diff)/nn
            wins=sum(x[0]>0 for x in diff)
            records.append(dict(key=key,model=m,n=nn,common=cc,**{'gain'+str(k+1):a/b for k,(a,b) in enumerate(diff)},
                full_gain=gain,common_gain=gain*nn/cc,positive_banks=wins,advance=int(gain>=.2 and wins>=3)))
    emit('development',records)
    print('advance',sum(r['advance'] for r in records),'of',len(records))
    for k in sorted(set(r['key'][:-2] for r in records)):
        for m in ('RF','XGB'):
            z=[r['full_gain'] for r in records if r['model']==m and r['key'][:-2]==k]
            print(k,m,np.round(z,4))
def boot(d,fold,g):
    # Rows are paired error differences. Draw only groups present in the selected subset.
    rng=np.random.default_rng(524)
    d=np.atleast_2d(d).T
    B=3000
    sums=np.zeros((B,d.shape[1]));counts=np.zeros(B)
    ng=0
    for f in np.unique(fold):
        sel=fold==f
        _,idx=np.unique(g[sel],return_inverse=True)
        n=np.bincount(idx);ng+=len(n)
        ds=np.array([np.bincount(idx,weights=a) for a in d[sel].T]).T
        for lo in range(0,B,200):
            w=rng.multinomial(len(n),np.full(len(n),1/len(n)),size=min(B-lo,200))
            sums[lo:lo+len(w)]+=w@ds;counts[lo:lo+len(w)]+=w@n.astype(float)
    lo,hi=np.quantile(sums/counts[:,None],[.025,.975],axis=0)
    return ng,lo,hi
def rank(idx,pred):
    k=math.ceil(0.10*len(idx))
    return np.lexsort((ids[idx],-pred))[:k]
ARM=['B0','B1','E00','E01','E10','E11']
def metrics(idx,pred):
    t=y[idx];r=pred-t
    return dict(n=len(t),MAE=abs(r).mean(),RMSE=np.sqrt((r*r).mean()),R2=r2_score(t,pred),bias=r.mean(),over10=(r>10).mean(),under10=(r< -10).mean())
def effects(records,protocol,m,scope,idx,fold,g,deltas):
    if not len(idx):return
    ng,lo,hi=boot(np.array(list(deltas.values())),fold,g)
    for k,(name,d) in enumerate(deltas.items()):
        by=[d[fold==f].mean() if (fold==f).any() else np.nan for f in range(1,6)]
        records.append(dict(protocol=protocol,model=m,scope=scope,contrast=name,n=len(d),groups=ng,
            gain=d.mean(),low=lo[k],high=hi[k],positive_folds=sum(x>0 for x in by),**{'fold'+str(z+1):v for z,v in enumerate(by)}))
def main():
    scores=[];paired=[];seed_res=[];screen=[];folds=[];scopes=[];sanity=[]
    for proto in ('product_scaffold','boryl_unseen','leaving_unseen'):
        keys=[proto+'_'+str(i) for i in range(1,6)]
        for m in ('RF','XGB'):
            bank=[load(k,0,m) for k in keys]
            idx,mask,P,seen=[np.concatenate(t,axis=-1) for t in zip(*bank)]
            mean=P.mean(0)
            assert len(set(idx))==len(idx)==(4627 if proto=='product_scaffold' else 4623)
            f=np.concatenate([np.repeat(j+1,len(b[0])) for j,b in enumerate(bank)])
            g=np.concatenate([plans[k][3][b[0]] for k,b in zip(keys,bank)])
            assert len(set(zip(g,f)))==len(set(g))
            if m=='RF':lockedRF=mean[0].copy();ref_idx=idx.copy()
            assert np.array_equal(ref_idx,idx)
            chosen=np.concatenate([np.flatnonzero(f==j)[rank(idx[f==j],lockedRF[f==j])] for j in range(1,6)])
            fixed=np.zeros(len(idx),bool);fixed[chosen]=True
            prefix=dict(protocol=proto,model=m)
            for a,arm in enumerate(ARM):
                pred=mean[a]
                picks=[]
                for j in range(1,6):
                    use=f==j;sel=np.flatnonzero(use)[rank(idx[use],pred[use])]
                    picks.extend(sel)
                    folds.append(dict(**prefix,arm=arm,fold=j,**metrics(idx[use],pred[use]),common=int(sum(mask&use)),K=len(sel),
                       hits=int(sum(y[idx[sel]]>=80)),fixed_MAE=abs(pred[use&fixed]-y[idx[use&fixed]]).mean()))
                for scope,sel in [('all',np.ones(len(idx),bool)),('common',mask),('fixed',fixed)]:
                    scores.append(dict(**prefix,arm=arm,scope=scope,**metrics(idx[sel],pred[sel])))
                true=y[idx]>=80
                hits=true[picks].sum()
                screen.append(dict(**prefix,arm=arm,K=len(picks),hits=hits,precision=hits/len(picks),recall=hits/true.sum(),
                    enrichment=hits/len(picks)/true.mean(),AP=average_precision_score(true,pred),mean_y=y[idx[picks]].mean(),
                    fixed_MAE=abs(pred[fixed]-y[idx[fixed]]).mean()))
            err=abs(mean-y[idx])
            for scope,s in [('all',np.ones(len(idx),bool)),('common',mask),('fixed',fixed),
                         ('both_unseen',mask&(seen==0)),('one_unseen',mask&(seen==1)),('both_seen',mask&(seen==2)),
                         ('both_ortho',mask&(feat[idx,1,:2].min(1)>0)),('continued',mask&(st[idx]==1).any(1))]:
                if s.sum()==0:continue
                de={ARM[a]+'-'+ARM[b]:err[a,s]-err[b,s] for a,b in [(4,5),(2,3),(2,4),(3,5),(0,5),(1,5),(1,4),(0,1)]}
                de['interaction']=de['E10-E11']-de['E00-E01']
                effects(paired,proto,m,scope,idx[s],f[s],g[s],de)
            for no,se in enumerate(cfg['seeds']['outer']):
                e=abs(P[no]-y[idx])
                seed_res.append(dict(**prefix,seed=se,**{ARM[a]+'-'+ARM[b]:(e[a]-e[b]).mean() for a,b in [(4,5),(2,3),(2,4),(3,5),(0,5),(1,5)]}))
            sanity.append(dict(**prefix,n=len(idx),unique=len(set(idx)),common=int(mask.sum()),fallback=int((~mask).sum()),
                all_groups=len(set(g)),fixed_candidates=len(chosen),shared_fallback_verified=True))
            print(proto,m,'MAEs',abs(mean-y[idx]).mean(1).round(4),flush=True)
    emit('performance',scores);emit('paired_bootstrap',paired);emit('seeds',seed_res);emit('screening',screen);emit('folds',folds)
    export(HERE/'leakage_checks.json',dict(**boundaries(),protocol=digest(HERE/'protocol.json'),binding=stamp,models=sanity,calibration_used=False,notes='Refits use training-only condition vocabulary and RSAY bank-specific role approvals. Unlabelled reverse cuts, cached geometries and specified products are computed per row.'))
def controls():
    items=[];meta=[];per_repeat=[]
    for fold in range(1,6):
        key=f'product_scaffold_{fold}'
        b,elig,pred,_=load(key,0,'RF')
        z=np.load(out/f'ctrl_{key}.npz')
        chosen=b[elig]
        assert np.array_equal(z['b'],chosen)
        assert np.allclose(z['correct'],pred[0,-1,elig],atol=1e-6)
        assert np.allclose(z['flat'],pred[0,-2,elig],atol=1e-6)
        assert not set(z['donor_fit_ids']) & set(b)
        meta.append(dict(fold=fold,n=len(chosen),changed_fraction=z['changed'].mean(),site_train=int(z['site_train']),site_test=int(z['moved'].sum()),product=int(z['prodmask'].sum())))
        for label,sel,ref,test in [('U_no_simple-U',np.ones(len(chosen),bool),z['without'],z['flat']),
             ('product_only_addMD',z['prodmask'],z['pp0'],z['pp1']),
             ('wrong_pair-correct',z['matched'],z['wrong'],z['correct_m']),
             ('alternate_X-correct',z['moved'],z['site'][z['moved']],z['correct'][z['moved']])]:
            ii=chosen[sel]
            err=abs(np.atleast_2d(ref)-y[ii])
            pe=abs(test-y[ii])
            if len(err)==10:per_repeat.append(err-pe)
            items.append((label,ii,fold,plans[key][3][ii],err.mean(0),pe))
    pairs=[]
    for label in sorted(set(t[0] for t in items)):
        k=[v for v in items if v[0]==label]
        ii,g,a,b=[np.concatenate([z[p] for z in k]) for p in (1,3,4,5)]
        f=np.concatenate([np.repeat(z[2],len(z[1])) for z in k])
        effects(pairs,'product_scaffold','RF524','matched',ii,f,g,{label:a-b})
        pairs[-1].update(control_mae=a.mean(),treatment_mae=b.mean())
    emit('controls',pairs);emit('control_counts',meta)
    emit('donor_repeats',[dict(repeat=i+1,gain=a.mean()) for i,a in enumerate(np.hstack(per_repeat))])
    print([(row['contrast'],row['gain']) for row in pairs])
if __name__=='__main__':
    for step in sys.argv[1:]:{'inner':dev,'outer':main,'controls':controls}[step]()
