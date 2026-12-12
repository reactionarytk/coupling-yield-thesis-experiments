"""Only development yields are accessed in select()."""
from baseline import *
from sklearn.linear_model import QuantileRegressor
from scipy.spatial.distance import cdist
from scipy.special import softmax
K=spec['kappa']
arms=['A0','A1','A2']+['A3_'+str(k) for k in K]+['A3_raw']

def features(d,m,mode):
    x=state(d,m)
    if mode in ('B1','B2','B3','B4'):
        x=np.column_stack([x,d[['Gleft','Gright','Gjoint']]])
    if mode in ('B2','B3','B4'):
        prefix='wrong' if mode=='B3' else 'correct'
        x=np.column_stack([x,d[[prefix+'0',prefix+'1','matched']]])
    return x

def fit_shape(d,m,arm,mode='B0'):
    residual=(d.y-d[m]).values
    obj=dict(m=m,arm=arm,mode=mode,center=np.median(residual),indices=d.idx.values)
    if arm=='A1':obj['bins']=bin_shape(d,m,20)
    if arm=='A2' or arm.startswith('A3'):
        x=features(d,m,mode)
        sc=StandardScaler().fit(x)
        x=sc.transform(x)
        obj.update(scale=sc,x=x,r=residual)
        if arm=='A2':
            obj['reg']=QuantileRegressor(quantile=.5,alpha=.05,solver='highs',
                    solver_options={'presolve':True}).fit(x,residual)
    return obj
def weighted_median(w,r):
    o=np.argsort(r)
    return r[o][(np.cumsum(w[:,o],axis=1)>=.5).argmax(1)]
def shape(obj,q):
    arm=obj['arm'];m=obj['m'];c=obj['center']
    if arm=='A0':return np.full(len(q),c),{}
    if arm=='A1':return obj['bins'][bins(q)],{}
    x=obj['scale'].transform(features(q,m,obj['mode']))
    if arm=='A2':return obj['reg'].predict(x),{}
    z=obj['x']
    w=softmax(-cdist(x,z,'sqeuclidean')/(2*z.shape[1]),axis=1)
    ne=1/(w*w).sum(1)
    k=0 if arm=='A3_raw' else int(arm.split('_')[1])
    lam=ne/(ne+k)
    fallback=(ne<3)|((x<z.min(0)-1)|(x>z.max(0)+1)).any(1)
    lam[fallback]=0
    local=weighted_median(w,obj['r'])
    info=dict(ess=ne,shrink=lam,fallback=fallback)
    for s in (0,1):
        info['ess_side'+str(s)]=ess(project(sp.csr_matrix(w),db.entities[obj['indices'],s]))
    return c+lam*(local-c),info
def apply_shape(obj,intercept_pool,q):
    m=obj['m']
    raw,extra=shape(obj,q)
    adj=np.median(intercept_pool.y-intercept_pool[m]-shape(obj,intercept_pool)[0])
    return np.clip(q[m].values+raw+adj,0,100),adj,extra
def subtrain(k,i):
    halves=[]
    for j in (10,20):
        z=read(f'proxy/{k}-{i+j}.pkl')
        d=z['data'].copy()
        rf=read(f'base/{k}-{i+j}.pkl')
        assert np.array_equal(d.idx,rf['idx'])
        d['RF']=rf['RF']
        halves.append(with_y(d))
    a,b=db.plans[k][4][i-1]
    g=db.plans[k][3]
    assert sorted(stack(halves).idx)==sorted(a) and not set(g[a])&set(g[b])
    return stack(pick(x) for x in halves)
def select():
    plans=setup()
    triggers=read('p1/triggers.pkl')
    detail=[];decisions=[];all_scores=[]
    for k in plans:
        valid=development(k)
        for m in ['F2','RF']:
            go=bool(triggers[(triggers.key==k)&(triggers.estimate==m)].trigger.iloc[0])
            scores={};bank_loss={}
            for i,va in enumerate(valid,1):
                tr=subtrain(k,i)
                q=pick(va)
                for arm in arms if go else ['A0']:
                    obj=fit_shape(tr,m,arm)
                    pred,_,info=apply_shape(obj,tr,q)
                    e=abs(q.y.values-pred)
                    scores.setdefault(arm,[]).extend(e)
                    bank_loss.setdefault(arm,[]).append(e.mean())
                    detail.append(dict(key=k,estimate=m,bank=i,arm=arm,n=len(q),library_n=len(tr),MAE=e.mean(),
                                **{col:np.mean(vals) for col,vals in info.items()}))
            gain={arm:np.mean(scores['A0'])-np.mean(e) for arm,e in scores.items()}
            wins={arm:int(np.sum(np.array(bank_loss['A0'])>np.array(bank_loss[arm]))) for arm in scores}
            ok=[arm for arm in scores if arm!='A3_raw' and gain[arm]>=.2 and wins[arm]>=3]
            best=max(ok,key=gain.get) if ok else 'A0'
            kernel=max(['A3_'+str(kp) for kp in K],key=gain.get) if go else None
            for arm in scores:
                all_scores.append(dict(key=k,estimate=m,arm=arm,gain=gain[arm],wins=wins[arm],MAE=np.mean(scores[arm]),
                                  selected=arm==best,eligible=arm in ok))
            decisions.append(dict(key=k,estimate=m,trigger=go,selected=best,gain=gain[best],wins=wins[best],
                         kernel=kernel,P5=bool(ok),reason='advance' if ok else ('below gain or consistency threshold' if go else 'no development trigger')))
    pd.DataFrame(detail).to_csv('strict_banks.csv',index=False)
    pd.DataFrame(all_scores).to_csv('adaptive_validation.csv',index=False)
    df=pd.DataFrame(decisions)
    df.to_csv('decisions.csv',index=False)
    save('p4/decisions.pkl',df)
    print(df.groupby([df.key.str[:-2],'estimate','selected']).size())
if __name__=='__main__':select()
