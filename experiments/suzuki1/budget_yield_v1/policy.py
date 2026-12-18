"""Purchase order never uses realized loss, extra values, or true bands at prediction time."""
from fit import *
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.stats import spearmanr
from math import ceil

def read_bank(k,i):
    r=get('base_'+prefix(k,i))
    assert str(r['sig'])==signature()
    return r

def curve_order(units,mode,weight=None,enabled=None):
    # Work per substrate, credit only when all missing prerequisites are complete.
    # Lexicographic integer codes are deterministic, no label-based tie breaks.
    n=len(keys)
    if enabled is None:enabled=np.ones(len(units),bool)
    pairs=[tuple(sorted(set(r)-{-1})) for r in units]
    vals=np.ones(len(pairs)) if weight is None else np.asarray(weight).clip(0)
    future=np.zeros(n)
    finish=np.zeros(n)
    linked={}
    for j,e in enumerate(pairs):
        if not enabled[j]:continue
        for node in e:
            future[node]+=vals[j]
            if len(e)==1:finish[node]+=vals[j]
            if len(e)==2:linked.setdefault(node,[]).append((e[1] if e[0]==node else e[0],vals[j]))
    pool=np.unique(units[units>=0])
    if mode=='fixed':return pool[np.lexsort((pool,-future[pool]))]
    order=[]
    # Completion first or benefit split equally when both prerequisites missing.
    for _ in range(len(pool)):
        score=finish if mode=='complete' else .5*(future+finish)
        if mode=='value' and np.max(score[pool])<=0:break
        if mode=='complete':
            best=pool[score[pool]==np.max(score[pool])]
            node=best[np.argmax(future[best])]
        else:node=pool[np.argmax(score[pool])]
        order.append(node)
        for other,w in linked.get(node,()):finish[other]+=w
        pool=pool[pool!=node]
    return np.asarray(order,int)

def bought(units,order,limit):
    wallet=np.zeros(len(keys)+1,bool)
    wallet[-1]=True;wallet[order[:limit]]=True
    return wallet[units].all(axis=1)

def continuation():
    logs=[]
    for key,(a,c,b,g,_) in plans.items():
        mask=orig&roles(key,0,a,b)&(st!=2).all(1)
        fit=a[mask[a]];query=b[mask[b]]
        assert np.all(common[query])
        for warm in [False,True]:
            known=set(pair[fit][st[fit]==1]) if warm else set()
            u=pair[query].copy()
            u[(st[query]!=1)|np.isin(u,list(known))]=-1
            avail=(u<0).all(1);nr=len(np.unique(u[u>=0]))
            freq=curve_order(u,'fixed');dyn=curve_order(u,'complete')
            n1=int(((u>=0).sum(1)==1).sum());n2=int(((u>=0).sum(1)==2).sum())
            for x in cfg['budgets']:
                K=ceil(x*nr)
                fh=int(bought(u,freq,K).sum()-avail.sum())
                dh=int(bought(u,dyn,K).sum()-avail.sum())
                if x==1:assert fh==dh==n1+n2
                logs.append(dict(key=key,warm=warm,budget=x,n=len(query),ready=int(avail.sum()),requests=n1+2*n2,
                           unique_tasks=nr,cost=K,random_extra=n1*K/max(1,nr)+n2*K*(K-1)/max(1,nr*(nr-1)),
                           frequency_extra=fh,completion_extra=dh))
    emit('coverage',logs)
    a=pd.DataFrame(logs);a['protocol']=a.key.str[:-2]
    a.groupby(['protocol','warm','budget'],as_index=False).sum(numeric_only=True).to_csv(D/'coverage_summary.csv',index=False)

def utility(k,i,train,bank,act,allbudgets=False):
    q=bank['b'];g=plans[k][3];xx=[];deltas=[];seen=set()
    for r in train:
        a,b=r['a'],r['b']
        assert not (set(g[a])|set(g[b]))&set(g[q])
        assert not seen&set(b);seen.update(b)
        xx.append(r['states'])
        deltas.append(abs(r['b0']-y[b])-abs(r['expense'][:,act]-y[b]))
    assert seen==set(bank['a'])
    model=make_pipeline(StandardScaler(),Ridge(alpha=100))
    util=model.fit(np.vstack(xx),np.concatenate(deltas)).predict(bank['states'])
    # Eligibility before acquisition uses the known site, handles, FF status and cache metadata.
    # PG fixture had no failed FF continuations, do not use post-acquisition values for ordering.
    flag=roles(k,i,bank['a'],q)[q] & orig[q]
    pre=flag&((st[q]!=2).all(1) if act==0 else (st[q]==0).all(1))
    assert np.array_equal(pre,bank['ok'][:,act])
    units=pair[q].copy();units[~pre]=-1
    cost=len(set(units[units>=0]))
    orders={'freq':[curve_order(units,'fixed')],'value':[curve_order(units,'value',util)]}
    if allbudgets:
        rng=np.random.default_rng(524+act*1000+int(k[-1]))
        orders.update(complete=[curve_order(units,'complete')],disagree=[curve_order(units,'fixed',bank['states'][:,17])],
                      random=[rng.permutation(orders['freq'][0]) for _ in range(10)])
    policies={}
    for x in cfg['budgets'] if allbudgets else [.25]:
        for kind,ordlist in orders.items():
            K=ceil(x*cost)
            hits=np.stack([bought(units,o,K)&pre for o in ordlist])
            policies[(x,kind)]=(hits,sum(min(K,len(o)) for o in ordlist)/len(ordlist))
    return util,cost,policies
def develop():
    continuation()
    decisions=[];logs=[];weights={}
    for k in plans:
        for act in range(2):
            drows=[]
            for i in range(1,5):
                r=read_bank(k,i)
                value,n,policy=utility(k,i,[read_bank(k,i+10),read_bank(k,i+20)],r,act)
                b=r['b'];base=abs(r['b0']-y[b]);alt=abs(r['expense'][:,act]-y[b])
                delta=base-alt
                hits,spent=policy[(.25,'value')]
                freq=policy[(.25,'freq')][0][0]
                eligible=r['ok'][:,act]
                drows.append(dict(key=k,action=ACTIONS[act],inner=i,n=len(b),eligible=eligible.sum(),unique_cost=n,
                    spent=spent,coverage=hits.sum(),base=base.mean(),all_gain=delta.mean(),oracle=np.maximum(0,delta).mean(),
                    gain=(delta*hits[0]).mean(),freq=(delta*freq).mean(),rho=spearmanr(value[eligible],delta[eligible]).statistic))
            logs.extend(drows)
            avg=lambda f:float(np.average([l[f] for l in drows],weights=[l['n'] for l in drows]))
            wins=sum(l['gain']>0 for l in drows)
            decisions.append(dict(key=k,action=ACTIONS[act],gain=avg('gain'),freq=avg('freq'),full=avg('all_gain'),
                oracle=avg('oracle'),rho=avg('rho'),wins=wins,advance=int(wins>=3 and avg('gain')>=.2 and avg('gain')>avg('freq'))))
        weights[k]=select(k)
        print(k,'selected',weights[k]['best'],flush=True)
    emit('dev_checks',logs);emit('decisions',decisions);export(D/'choices.json',weights)
    log=pd.DataFrame(decisions)
    print(log.groupby([log.key.str[:-2],'action']).mean(numeric_only=True))
def edges(z):
    return z[:,:,:3].reshape((len(z),-1)),z[:,:,3:]
def greedy(x,loss):
    result=np.zeros_like(x[:,0])
    choice=[]
    for j in range(12):
        scores=loss((x+result[:,None])/(j+1))
        pos=int(np.argmin(scores))
        result+=x[:,pos];choice.append(pos)
    return choice
def select(key):
    banks=[read_bank(key,i) for i in range(1,5)]
    seq=np.concatenate([b['b'] for b in banks])
    assert sorted(seq)==sorted(plans[key][0])
    t=y[seq]
    points,prob=edges(np.vstack([b['pred'] for b in banks]))
    labels=np.eye(3)[band(t)]
    mae=lambda x:np.mean(abs(x-t[:,None]),0)
    brier=lambda x:np.mean(((x-labels[:,None,:])**2).sum(2),0)
    ap=lambda c:lambda x:np.array([-average_precision_score(labels[:,c],z) for z in x.T])
    return dict(best=int(np.argmin(mae(points))),point=greedy(points,mae),prob=greedy(prob,brier),
                high=greedy(prob[:,:,2],ap(2)),low=greedy(prob[:,:,0],ap(0)))
if __name__=='__main__':develop()
