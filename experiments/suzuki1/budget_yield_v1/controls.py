"""Additional post-hoc controls only. Never overwrite the P3 predictor or tune on test scores."""
from score import *
from fit import reg as lambdas

def controls(k):
    z=read_bank(k,0); a,b=z['a'],z['b'];n=len(a);ix=np.r_[a,b]
    ref=get('locked_'+k);r=get('mech_'+k)
    assert np.array_equal(ref['idx'],b) and np.array_equal(r['idx'],b)
    xx=edges(z['pred'])[0]
    folds=[read_bank(k,i) for i in range(1,5)]
    pool=edges(np.vstack([u['pred'] for u in folds]))[0]
    dev=np.concatenate([u['b'] for u in folds])
    assert sorted(dev)==sorted(a)
    loss=lambda x:np.mean(abs(x-y[dev,None]),0)
    result={'equal':xx.mean(1)}
    for arm,remove in [('ens',()),('no_site',('site',)),('no_qrf',('QRF',)),
                       ('no_cross',('joint','site','KNN','unordered'))]:
        cols=np.array([j for j in range(xx.shape[1]) if not names[j//3].startswith(remove)])
        chosen=cols[greedy(pool[:,cols],loss)]
        result[arm]=xx[:,chosen].mean(1)
    assert np.allclose(result['ens'],ref['ens'],atol=1e-7)
    A,B,P,C=[mat(s)[np.ix_(ix,a)] for s in ('A','B','P','C')]
    S=.3*A+.3*B+.4*P
    fixed=.30*S+.15*C+.15*A*B
    target=outputs(y[a])
    for name,block in [('squares',.2*(S*S+C*C)),('pooled',.1*(S+C)**2)]:
        gram=fixed+block
        for j,lam in enumerate(lambdas):
            result[name+str(j)]=heads(predict(gram,lam,target,n))[:,2]
            result['cross'+str(j)]=r['v11'+str(j)]
    save('control_'+k,idx=b,**result)
    return get('control_'+k)
def main():
    rows=[]
    for proto in cfg['protocols']:
        keys1=[proto+'_'+str(i) for i in range(1,6)]
        arr=[controls(k) for k in keys1]
        ix=np.concatenate([d['idx'] for d in arr])
        f=np.concatenate([np.repeat(i+1,len(d['idx'])) for i,d in enumerate(arr)])
        g=np.concatenate([plans[k][3][d['idx']] for k,d in zip(keys1,arr)])
        e={s:abs(y[ix]-np.concatenate([d[s] for d in arr])) for s in arr[0] if s!='idx'}
        tests=[(s,'ens') for s in ('equal','no_site','no_qrf','no_cross')]
        tests+=[(s+j,'cross'+j) for s in ('squares','pooled') for j in ('0','1')]
        paired(rows,proto,'posthoc',ix,f,g,{(s,t):e[s]-e[t] for s,t in tests})
        for row in rows[-len(tests):]:
            row.update(control_mae=e[row['control']].mean(),method_mae=e[row['method']].mean())
        print(proto,'replay ok',flush=True)
    emit('robustness',rows)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
