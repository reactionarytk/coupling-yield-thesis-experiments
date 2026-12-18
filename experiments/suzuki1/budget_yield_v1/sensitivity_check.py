"""Post-hoc sensitivity only; no model replacement or adjustment to frozen predictions."""
from score import *
from fit import reg as ridge_values
def mechanism(k):
    path='mech_'+k
    if (H/(path+'.npz')).exists():return get(path)
    z=read_bank(k,0)
    a=z['a'];b=z['b'];ix=np.r_[a,b];n=len(a);target=outputs(y[a])
    def sim(s):return mat(s)[np.ix_(ix,a)]
    A,B,P,C=[sim(s) for s in ('A','B','P','C')]
    S=.3*A+.3*B+.4*P
    basic=.30*S+.15*C
    grid={}
    for c,cc in enumerate([.2*(S+C),.4*S*C]):
        for j,ab in enumerate([.075*(A+B),.15*A*B]):
            gram=basic+cc+ab
            for r,s in enumerate(ridge_values):
                grid['v'+str(c)+str(j)+str(r)]=heads(predict(gram,s,target,n))[:,2]
    _,_,flag,_=gm.read('roles/'+k+'-0')
    swap=flag[ix,0]&flag[ix,1]
    cross=swap[:,None]^swap[None,:n]
    X=sim('AB');Z=mat('AB')[np.ix_(a,ix)].T
    # Symmetric role weights; only xor of reversals changes a pair score.
    rev=.3*(X+Z)+.4*P
    other=np.where(cross,.3*rev+.15*C+.4*rev*C+.15*X*Z,gram)
    for r,s in enumerate(ridge_values):
        assert np.max(abs(grid['v11'+str(r)]-z['pred'][:,names.index('joint'+str(r)),2]))<.001
        grid['learned'+str(r)]=heads(predict(other,s,target,n))[:,2] if cross.any() else grid['v11'+str(r)]
        for label in ['unordered','site','add']:
            grid[label+str(r)]=z['pred'][:,names.index(label+str(r)),2]
    save(path,idx=b,swaps=np.array([swap[:n].sum(),swap[n:].sum(),flag[b,0].sum(),len(b)]),**grid)
    return get(path)
def mechanism_test():
    rows=[];coverage=[]
    for proto in cfg['protocols']:
        banks=[mechanism(proto+'_'+str(i)) for i in range(1,6)]
        for j,d in enumerate(banks):
            coverage.append(dict(protocol=proto,fold=j+1,swapped_train=int(d['swaps'][0]),swapped_query=int(d['swaps'][1]),learned_query=int(d['swaps'][2]),n=len(d['idx'])))
        ix=np.concatenate([q['idx'] for q in banks]);f=np.concatenate([np.repeat(i+1,len(d['idx'])) for i,d in enumerate(banks)])
        g=np.concatenate([plans[proto+'_'+str(i+1)][3][d['idx']] for i,d in enumerate(banks)])
        abs_err={name:abs(y[ix]-np.concatenate([q[name] for q in banks])) for name in banks[0] if name not in ['swaps','idx']}
        for i in ('0','1'):
            deltas={}
            for ctrl,cand in [('v00','v10'),('v01','v11'),('v00','v01'),('v10','v11'),('v00','v11'),
                              ('add','v11'),('unordered','v11'),('v11','learned'),('v11','site')]:
                deltas[ctrl,cand]=abs_err[ctrl+i]-abs_err[cand+i]
            paired(rows,proto,'lambda_'+str(ridge_values[int(i)]),ix,f,g,deltas)
        print(proto,'checked',flush=True)
    emit('factorial',rows);emit('role_change',coverage)
def retention():
    rows=[]
    for proto in cfg['protocols']:
        nboot=3000;rng=np.random.default_rng(524)
        loss={};den={}
        for i in range(1,6):
            k=proto+'_'+str(i)
            z,pr,hi,lo,locked,r=pred_file(k)
            ix=z['idx'];t=y[ix];e=abs(t-z['ens']);g=plans[k][3][ix]
            val,inv=np.unique(g,return_inverse=True);m=len(val)
            base={'risk':(-z['risk'],e),'point':(z['ens'],e),'disagree':(-z['disagreement'],e)}
            for frac in [.25,.5,.1]:
                if frac==.1:
                    scores={'H_'+l:(hi[l],(t>=80).astype(float)) for l in ('ens','historical','F2','highAP','target')}
                    scores.update({'L_'+l:(lo[l],(t<=30).astype(float)) for l in ('ens','historical','F2','lowAP')})
                else:scores=base
                orders={l:order(score,ix) for l,(score,_) in scores.items()}
                denom=den.setdefault(frac,np.zeros(nboot+1))
                for start in range(0,nboot+1,300):
                    end=min(start+300,nboot+1)
                    w=rng.multinomial(m,np.full(m,1/m),size=end-start)[:,inv].astype(np.int32)
                    if not start:w[0]=1
                    K=np.maximum(1,np.rint(w.sum(1)*frac)).astype('i')
                    denom[start:end]+=K
                    for l,idx in orders.items():
                        h=w[:,idx];remain=K[:,None]-np.cumsum(h,axis=1,dtype=np.int32)+h
                        chosen=np.minimum(h,np.maximum(0,remain))
                        assert np.all(chosen.sum(1)==K)
                        loss.setdefault((frac,l),np.zeros(nboot+1))[start:end]+=chosen@scores[l][1][idx]
        for (frac,l),v in loss.items():
            if frac==.1:
                ref=l[:2]+'ens';diff=loss[frac,ref]-v;metric='extra_hits'
            else:
                ref='risk';diff=(v-loss[frac,ref])/den[frac];metric='MAE_reduction'
            if l==ref:continue
            low,high=np.quantile(diff[1:],[.025,.975])
            rows.append(dict(protocol=proto,coverage=frac,control=l,method=ref,metric=metric,gain=diff[0],low=low,high=high))
    emit('posthoc_rerank',rows)
def timing():
    gm.read_xyz()
    gm.kinds=gm.kinds_array();gm.zval=[gm.diaryl(i) for i in range(len(y))]
    records=[]
    for j in range(1,6):
        k='product_scaffold_'+str(j)
        z=get('locked_'+k);idx=z['idx']
        for mode in (['100_freq','25_value'] if j%2 else ['25_value','100_freq']):
            picked=idx[z['G_'+mode+'_use'][0]]
            gm.get_part.cache_clear();gm.unit_features.cache_clear()
            start=time.perf_counter();s=time.process_time()
            rebuilt=np.asarray([gm.make(t,True) for t in picked])
            elapsed=time.perf_counter()-start;cpu=time.process_time()-s
            assert np.allclose(rebuilt,feat[picked,1],atol=1e-6)
            records.append(dict(fold=j,arm=mode,n=len(picked),wall_seconds=elapsed,cpu_seconds=cpu))
    emit('timing',records)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        for job in sys.argv[1:]:{'time':timing,'mechanism':mechanism_test,'rank':retention}[job]()
