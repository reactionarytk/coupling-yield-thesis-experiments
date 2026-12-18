"""Post-hoc decomposition of the exact condition term. Fixed coefficients. No model selection."""
from assessment import *
def one(k):
    a,c,b,g,_=tasks[k];seq=np.r_[a,b];n=len(a)
    A,B,P,C=[mat(s)[np.ix_(seq,a)] for s in 'ABPC']
    S=.3*A+.3*B+.4*P
    base=.3*S+.15*A*B
    scale=.075+.2*S
    common=base+scale*C
    R=(recipe[seq,None]==recipe[None,a])
    rhs=outputs(y[a])
    def point(M):
        return heads(predict(M,.12,rhs,n))[:,2]
    exp=read('out_'+k)
    sol={'J':exp['J'][-len(b):],'exact':exp['exact'][-len(b):],'half':point(common)}
    alt=common.copy()
    alt[np.arange(n),np.arange(n)]+=np.diag(scale[:n])
    sol['identity']=point(alt)
    alt=common+scale*R
    assert np.allclose(point(alt),sol['exact'],atol=1e-4)
    alt[n:]=common[n:]
    sol['fit_only']=point(alt)
    novel=~R[n:].any(1)
    assert np.array_equal(novel,exp['novel'][-len(b):])
    assert np.allclose(sol['fit_only'][novel],sol['exact'][novel],atol=1e-4)
    save('probe_'+k,idx=b,novel=novel,**sol)
def report():
    out=[]
    for proto in dict.fromkeys(k[:-2] for k in tasks):
        idx,f,g,v=combine(proto);t=y[idx]
        data=[read('probe_'+proto+'_'+str(j)) for j in range(1,6)]
        z={s:np.concatenate([d[s] for d in data]) for s in data[0]}
        assert np.array_equal(z['idx'],idx)
        for scope,keep in [('all',np.ones(len(t),bool)),('novel',z['novel']),('shared',~z['novel'])]:
            if keep.sum()<50:continue
            pairs=[('J','half'),('half','identity'),('identity','fit_only'),('fit_only','exact'),('J','exact'),('BY','MAE'),('RF','MAE'),('J','W')]
            pairs=[(m,n) for m,n in pairs if m in z or m in v]
            zz={**v,**z}
            e=lambda m:np.abs(zz[m]-t)
            a=np.array([e(m)-e(n) for m,n in pairs])
            rs=np.random.default_rng(524);num=np.zeros((N,len(pairs)));den=np.zeros(N)
            for j in range(1,6):
                mask=(f==j)&keep
                if not mask.any():continue
                groups,ix=np.unique(g[mask],return_inverse=True);ng=len(groups)
                bank=np.array([np.bincount(ix,weights=x) for x in a[:,mask]]).T
                for b in range(0,N,300):
                    w=rs.multinomial(ng,np.full(ng,1/ng),size=300)
                    num[b:b+300]+=w@bank;den[b:b+300]+=w@np.bincount(ix)
            for j,(m,n) in enumerate(pairs):
                ci(out,a[j,keep].mean(),'mae',num[:,j]/den,dict(protocol=proto,region=scope,n=keep.sum(),
                    control=m,method=n,control_mae=e(m)[keep].mean(),method_mae=e(n)[keep].mean()))
    write('term_diagnostic',out)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        if sys.argv[1]=='report':report()
        else:
            for k in list(tasks)[int(sys.argv[1])::2]:
                one(k); print(k,flush=True)
