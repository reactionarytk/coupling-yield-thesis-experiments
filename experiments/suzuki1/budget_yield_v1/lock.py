"""Exploratory pre-test addendum. Only cheap, available states at query time."""
from policy import *
def reliability(k,r):
    folds=[read_bank(k,i) for i in range(1,5)]
    a=np.concatenate([x['b'] for x in folds])
    assert sorted(a)==sorted(r['a']) and not set(a)&set(r['b'])
    z=np.vstack([x['states'] for x in folds])
    fixed=np.concatenate([x['b0'] for x in folds])
    model=make_pipeline(StandardScaler(),Ridge(alpha=100))
    loss=abs(y[a]-fixed)
    return model.fit(z,loss).predict(r['states'])
def order(scores,idx):
    tid=np.asarray(ids[idx],dtype=np.uint64)*np.uint64(11400714819323198485)
    return np.lexsort((tid,np.asarray(scores)))[::-1]
def top(scores,idx,frac):
    take=max(1,round(frac*len(idx)))
    result=np.zeros(len(idx),bool)
    result[order(scores,idx)[:take]]=True
    return result
def test_policy(k):
    r=read_bank(k,0);b=r['b']
    wts=json.loads((D/'choices.json').read_text())[k]
    dec=pd.read_csv(D/'decisions.csv')
    pt,prob=edges(r['pred']);u=r['states']
    pts=pt[:,wts['point']].mean(1)
    pr=prob[:,wts['prob']].mean(1)
    scorehi=prob[:,wts['high'],2].mean(1);scorelo=prob[:,wts['low'],0].mean(1)
    assert np.allclose(pr.sum(1),1) and np.min(pr)>=-1e-8
    res=dict(idx=b,ens=pts,best=pt[:,wts['best']],tri=pr,high=scorehi,low=scorelo,expert=r['experts'],
         risk=reliability(k,r),disagreement=u[:,17],site0mean=r['b0'],site0median=r['pred'][:,fa,1],
         ordered_median=r['pred'][:,names.index('joint1'),1],soft=(r['experts']*pr).sum(1),
         hard=r['experts'][np.arange(len(pr)),np.argmax(pr,1)],
         low_guess=top(scorelo,b,.1),high_guess=top(scorehi,b,.1),
         rawQ=r['expense'][:,2],Gfull=r['expense'][:,0],Qfull=r['expense'][:,1])
    for j,name in enumerate(names):res['m_'+name]=r['pred'][:,j,2]
    for act in [0,1]:
        arm=ACTIONS[act]
        vv,n,pol=utility(k,0,[read_bank(k,i) for i in range(1,5)],r,act,True)
        res[arm+'value']=vv
        res[arm+'N']=n
        for (x,m),(hits,spent) in pol.items():
            s=arm+'_'+str(int(x*100))+'_'+m
            res[s+'_use']=hits
            res[s+'_cost']=spent
            if x==.25 and m!='random':
                estimate=np.where(hits[0],r['expense'][:,act],r['b0'])
                res[arm+'_'+m]=estimate
                if m=='value':
                    allow=int(dec.loc[(dec.key==k)&(dec.action==arm),'advance'].iloc[0])
                    res[arm+'_deploy']=estimate if allow else r['b0']
    save('locked_'+k,**res)
if __name__=='__main__':
    log={}
    for k in plans:
        test_policy(k)
        log[k]=digest(H/('locked_'+k+'.npz'))
        print('locked',k,flush=True)
    export(D/'locked.json',dict(choices=digest(D/'choices.json'),decisions=digest(D/'decisions.csv'),test=log))
