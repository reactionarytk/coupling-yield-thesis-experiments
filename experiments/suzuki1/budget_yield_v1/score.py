"""Read the locked outer predictions only. Aggregate across test records within each protocol."""
from lock import *
from history import read_archive
from sklearn.metrics import r2_score,balanced_accuracy_score,confusion_matrix,f1_score
from evaluate import boot
import warnings
oldnames=['historical','XGB','F1','F2','F4','Qmed','RF','R3','target']
baselines=['historical','XGB','F1','F2','F4','Qmed','RF','target','XGBclass','RFclass']
pn=['ens','best','soft','hard','site0mean','site0median','ordered_median','rawQ','Gfull','Qfull']
pn+=['m_'+name for name in names]+[a+'_'+q for a in ('G','Q') for q in ('freq','value','complete','disagree','deploy')]
def reg(t,p):
    e=p-t
    return dict(n=len(t),mae=abs(e).mean(),rmse=np.sqrt((e**2).mean()),bias=e.mean(),r2=r2_score(t,p),
           over10=(e>10).mean(),under10=(e< -10).mean())
def pred_file(key):
    pth=H/('locked_'+key+'.npz')
    assert digest(pth)==json.loads((D/'locked.json').read_text())['test'][key]
    l=get('locked_'+key);b=l['idx']
    assert np.array_equal(b,plans[key][2])
    bag=read_archive(key);ref=bag['all','historical']
    assert np.array_equal(ref.idx.values,b) and np.allclose(ref.y.values,y[b])
    locked=ref.locked.to_numpy(bool)
    pred={m:l[m] for m in pn}
    slo=dict(lowAP=l['low'],lowBrier=l['tri'][:,0],ens=-l['ens'])
    shi=dict(highAP=l['high'],highBrier=l['tri'][:,2],ens=l['ens'])
    for m in set(oldnames+baselines):
        old=bag['all',m]
        assert np.array_equal(old.idx.values,b) and np.array_equal(old.locked.to_numpy(bool),locked)
        if m in oldnames:pred[m]=old.point.values
        if m in baselines:
            shi[m]=old.score.values
            assert np.array_equal(top(shi[m],b,.1),old.selected.to_numpy(bool)),(key,m)
    assert np.array_equal(top(shi['historical'],b,.1),locked)
    slo['historical']=-pred['historical'];slo['F2']=-pred['F2']
    r=read_bank(key,0);slo['QRF']=r['pred'][:,qidx,3]
    return l,pred,shi,slo,locked,r
def cost_summary(key,r,l):
    for a,act in enumerate(('G','Q')):
        base=abs(y[r['b']]-r['b0']);other=abs(y[r['b']]-r['expense'][:,a])
        delta=base-other;valid=r['ok'][:,a]
        for x in cfg['budgets']:
            for k in ['freq','value','complete','random','disagree']:
                tag=act+'_'+str(int(x*100))+'_'+k
                used=l[tag+'_use']
                if x==1 and k!='value':assert (used==valid).all()
                v=(used*delta).mean()
                yield dict(protocol=key[:-2],fold=int(key[-1]),action=act,budget=x,policy=k,
                    n=len(delta),eligible=valid.sum(),cost=int(l[act+'N']),spent=float(l[tag+'_cost']),
                    received=used.sum(1).mean(),mae=base.mean()-v,gain=v,
                    oracle=np.maximum(delta,0).mean(),rho=spearmanr(l[act+'value'][valid],delta[valid]).statistic)
def rank_metrics(idx,chosen,score,target):
    label=(y[idx]>=80 if target=='high' else y[idx]<=30)
    hits=int(label[chosen].sum());K=int(chosen.sum())
    result=dict(n=len(idx),total=int(label.sum()),K=K,hits=hits,precision=hits/K,recall=hits/label.sum(),
           enrichment=(hits/K)/label.mean(),ap=average_precision_score(label,score),mean_y=y[idx][chosen].mean())
    if np.min(score)>=0 and np.max(score)<=1:result['brier']=np.mean((score-label)**2)
    else: result['brier']=np.nan
    return result

def bootstrap_ranks(proto,target,idx,f,g,scores,chosen):
    N=3000;rng=np.random.default_rng(524)
    if target=='high': active=['highAP','historical','F2','target','Qmed','XGBclass','highBrier']
    else:active=['lowAP','historical','F2','QRF','lowBrier']
    ref=active[0];truth=(y[idx]>=80 if target=='high' else y[idx]<=30)
    hit={k:np.zeros(N+1) for k in active};budget=np.zeros(N+1)
    for j in range(1,6):
        use=f==j
        vals,inv=np.unique(g[use],return_inverse=True)
        o={k:order(scores[k][use],idx[use]) for k in active}
        n=len(vals)
        for st in range(0,N+1,250):
            end=min(st+250,N+1)
            w=rng.multinomial(n,np.full(n,1/n),size=end-st)[:,inv].astype(np.int32)
            if not st:w[0]=1
            K=np.maximum(1,np.rint(.1*w.sum(1))).astype('i')
            budget[st:end]+=K
            for k,jj in o.items():
                wj=w[:,jj]
                left=K[:,None]-np.cumsum(wj,axis=1,dtype=np.int32)+wj
                take=np.minimum(wj,np.maximum(0,left))
                assert np.all(take.sum(1)==K)
                hit[k][st:end]+=take@truth[use][jj].astype('i')
    for k in active:
        assert hit[k][0]==truth[chosen[k]].sum()
        if k==ref:continue
        for name,x in [('hits',hit[ref]-hit[k]),('precision',(hit[ref]-hit[k])/budget)]:
            lo,hi=np.quantile(x[1:],[.025,.975])
            yield dict(protocol=proto,tail=target,method=ref,control=k,metric=name,n=len(idx),gain=x[0],low=lo,high=hi)
def gate_metrics(prob,t):
    true=band(t);hard=prob.argmax(1)
    return dict(n=len(t),accuracy=(hard==true).mean(),balanced=balanced_accuracy_score(true,hard),
        macro_f1=f1_score(true,hard,average='macro'),brier=np.mean(((prob-np.eye(3)[true])**2).sum(1)))

def paired(rows,proto,scope,idx,fold,g,delta):
    ng,lo,hi=boot(np.array(list(delta.values())),fold,g)
    for u,((ref,k),v) in enumerate(delta.items()):
        diffs=[v[fold==i].mean() for i in range(1,6)]
        rows.append(dict(protocol=proto,scope=scope,control=ref,method=k,n=len(idx),groups=ng,gain=v.mean(),low=lo[u],high=hi[u],
            positive_folds=sum(d>0 for d in diffs),**{'fold'+str(j+1):z for j,z in enumerate(diffs)}))
def main():
    metr=[];effect=[];bands=[];cls=[];conf=[];ranks=[];rboot=[];cost=[];sel=[];oldrep=[];orn=[]
    ref=pd.read_csv(D.parent/'rsay_v1/p5_performance.csv')
    for proto in cfg['protocols']:
        batches=[]
        for j in range(1,6):
            k=proto+'_'+str(j)
            l,pr,shi,slo,locked,r=pred_file(k)
            cost.extend(cost_summary(k,r,l))
            sel0={}
            for frac in (.25,.5,.75,1.):
                for m,score in [('risk',-l['risk']),('disagree',-l['disagreement']),('point',pr['ens'])]:
                    sel0[(frac,m)]=top(score,l['idx'],frac)
            batches.append((l['idx'],np.repeat(j,len(l['idx'])),plans[k][3][l['idx']],locked,pr,shi,slo,
                {m:top(v,l['idx'],.1) for m,v in shi.items()},{m:top(v,l['idx'],.1) for m,v in slo.items()},sel0,
                l['tri'],r['pred'][:,qidx,3:],r['pred'][:,fa,3:],l['expert']))
        vectors=list(zip(*batches))
        idx,f,g,lock=[np.concatenate(vec) for vec in vectors[:4]]
        pr,hi,lo,hc,lc,accepted=[{m:np.concatenate([j[m] for j in a]) for m in a[0]} for a in vectors[4:10]]
        probs,qrf,site,expert=[np.vstack(a) for a in vectors[10:]]
        t=y[idx];cl=band(t)
        assert len(t)==len(set(idx))==(4627 if proto=='product_scaffold' else 4623)
        assert len(set(zip(f,g)))==len(set(g))
        for m in oldnames:
            rec=ref[(ref.protocol==proto)&(ref.key=='pooled')&(ref.cohort=='all')&(ref.model==m)].iloc[0]
            residual=abs(pr[m]-t)
            assert abs(rec.MAE-residual.mean())<1e-5 and abs(rec.locked_MAE-residual[lock].mean())<1e-5
            oldrep.append(dict(protocol=proto,model=m,mae=residual.mean(),locked=residual[lock].mean(),verified=True))
        # Oracle uses revealed outcomes and is deliberately separate.
        oracle=expert[np.arange(len(idx)),cl]
        orn.append(dict(protocol=proto,unusable_true_band_MAE=abs(t-oracle).mean(),hard=abs(t-pr['hard']).mean(),soft=abs(t-pr['soft']).mean()))
        for j in range(6):
            use=(f==j) if j else np.ones(len(idx),bool)
            pp=dict(protocol=proto,fold=j)
            for m,pred in pr.items():
                metr.append(dict(**pp,model=m,**reg(t[use],pred[use]),locked_n=(lock&use).sum(),locked_mae=abs(t-pred)[lock&use].mean()))
                if j==0:
                    for j0,rng in enumerate(['low','middle','high']):
                        s=cl==j0;bands.append(dict(**pp,model=m,band=rng,**reg(t[s],pred[s])))
            for m,prob in [('tri',probs),('qrf',qrf),('site0',site)]:
                cls.append(dict(**pp,model=m,**gate_metrics(prob[use],t[use])))
                matx=confusion_matrix(cl[use],prob[use].argmax(1),labels=[0,1,2])
                for z,row in enumerate(matx):
                    conf.append(dict(**pp,model=m,true=z,low=row[0],middle=row[1],high=row[2]))
            for target,scores,chosen in [('high',hi,hc),('low',lo,lc)]:
                for m,v in scores.items():
                    ranks.append(dict(**pp,tail=target,model=m,**rank_metrics(idx[use],chosen[m][use],v[use],target)))
                if not j:rboot.extend(bootstrap_ranks(proto,target,idx,f,g,scores,chosen))
        for (cov,m),mask in accepted.items():
            err=abs(t-pr['ens'])
            sel.append(dict(protocol=proto,requested=cov,rule=m,n=mask.sum(),all_mae=err.mean(),accepted=err[mask].mean(),
                rejected=err[~mask].mean() if (~mask).any() else np.nan,rf_same=abs(t-pr['historical'])[mask].mean(),
                f2_same=abs(t-pr['F2'])[mask].mean(),high_frac=(cl[mask]==2).mean(),low_frac=(cl[mask]==0).mean()))
        for scope,subset in [('all',np.ones(len(f),bool)),('locked',lock),('low',cl==0),('middle',cl==1),('high',cl==2),('risk50',accepted[.5,'risk'])]:
            pairs=[(a,'ens') for a in ('historical','RF','XGB','F1','F2','F4','best','soft','hard','site0mean')]
            if scope=='all':
                pairs.extend([('site0mean',v) for v in ('Gfull','Qfull','rawQ','G_value','Q_value','G_deploy','Q_deploy')])
                pairs.extend([(a+'_'+kind,a+'_value') for a in ['G','Q'] for kind in ['freq','disagree','complete']])
                pairs.extend([('m_unordered1','m_joint1'),('m_add1','m_joint1'),('m_joint1','m_site1'),('m_S1','m_joint1')])
            paired(effect,proto,scope,idx[subset],f[subset],g[subset],{(m,n):(abs(t-pr[m])-abs(t-pr[n]))[subset] for m,n in pairs})
        print('scored',proto,len(idx),flush=True)
    for name,rows in [('metrics',metr),('bands',bands),('classification',cls),('confusion',conf),('screening',ranks),
        ('screening_intervals',rboot),('paired_intervals',effect),('cost_fold',cost),('coverage_risk',sel),('history_replay',oldrep),('diagnostic_only',orn)]:
        emit(name,rows)
    costdf=pd.DataFrame(cost)
    out=[]
    for (proto,act,budget,rule),v in costdf.groupby(['protocol','action','budget','policy']):
        w=lambda col:np.average(v[col],weights=v.n)
        out.append(dict(protocol=proto,action=act,budget=budget,rule=rule,mae=w('mae'),gain=w('gain'),n=v.n.sum(),eligible=v.eligible.sum(),
                        enabled=v.received.sum(),cost=v.spent.sum(),total=v.cost.sum(),oracle=w('oracle'),rho=w('rho')))
    emit('cost',out)
    print(pd.DataFrame(metr).query("fold==0 and model in ['ens','best','F2','historical','soft','hard']").pivot(index='model',columns='protocol',values='mae'))
    print(pd.DataFrame(orn).to_string(index=False))
if __name__=='__main__':main()
