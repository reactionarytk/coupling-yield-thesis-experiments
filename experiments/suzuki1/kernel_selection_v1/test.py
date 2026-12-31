"""Locked inference. No test targets used, no fitting on the reserved calibration pool."""
from kernels import *
import runpy
# Upstream source_transfer_v1 already owns the short module name train.
sig=runpy.run_path(str(D/'train.py'),run_name='ks_train')['sig']
def locks():
    z=read(D/'lock.json')
    assert z['signature']==sig and z['splits']==digest(td.src/'splits.json')
    for k in keys:
        f=O/('fit_'+k+'.json')
        assert digest(f)==z['files'][k] and read(f)['ref']==digest(O/('ref_'+k+'.json'))
    return sha(sig,digest(D/'lock.json'),digest(Path(__file__)))
def site_test(path,bank,tag,out):
    relevant=[tuple(cols) for cols,op,eta in path if any(local(j) for j in cols)]
    if not relevant:return
    ok=np.logical_and.reduce([matched(bank.i,cols).any(1) for cols in relevant])
    out[tag+'_ok']=ok[bank.n:]
    out[tag+'_n_train']=ok[:bank.n].sum()
    for j,lab in enumerate(['right','near','far']):
        out[tag+'_'+lab]=bank.solve(bank.mixed(path,j)).cpu().numpy()
        if j:
            changed=[]
            for cols in relevant:
                if cols[0]>=46:
                    s=side(cols[0])
                    v=(F[0,bank.i,s]!=F[j,bank.i,s]).any(1)
                else:
                    v=((abs(Z[0,bank.i][:,cols]-Z[j,bank.i][:,cols])>1e-6)&matched(bank.i,cols)).any(1)
                changed.append(v)
            out[tag+'_'+lab+'_changed']=np.logical_or.reduce(changed)[bank.n:]
def one(k,stamp):
    f=O/('out_'+k+'.npz')
    if f.exists():
        with np.load(f) as z:assert str(z['signature'])==stamp
        return
    a,c,b,g,cv=checks(k)
    z=read(O/('fit_'+k+'.json'))
    assert z['dev']==gm.sha(ids[a])
    hist=m.O/('test_'+k+'.npz')
    receipt=O/'historical_receipt.json'
    assert digest(receipt)=='de163a7d19df34364991b13d0aba58903b6667c1e1787b313cd381ca436e8997'
    prior=read(receipt)
    assert prior['sig']==m.SIG and prior['inference']==digest(m.D/'predict.py')
    assert digest(hist)==prior['files'][k]
    prev=m.load(hist)
    assert np.array_equal(prev['idx'],b)
    out={n:prev[n] for n in ['RF','K','ST','MKL6','MKL14']}
    out.update(idx=b,signature=stamp)
    bank=Bank(a,b,True)
    if k.startswith('recipe'):assert not set(st.recipe[b])&set(st.recipe[a])
    paths=z['paths']
    cache={}
    for name,path in paths.items():
        label=json.dumps(path)
        if label not in cache:
            kernel=bank.mixed(path)
            assert (kernel[:len(a)]-kernel[:len(a)].T).abs().max()<2.e-6
            cache[label]=bank.solve(kernel).cpu().numpy()
        out[name]=cache[label]
        if name in ('E0','E4','E6'):
            K=bank.mixed(path).cpu().numpy()
            cpu=st.heads(st.predict(K,P['ridge'],st.outputs(td.y[bank.i[:len(a)]]),len(a)))[:,2]
            out[name+'_cpu']=np.max(abs(cpu-out[name]))
            assert out[name+'_cpu']<.00001,(k,name,out[name+'_cpu'])
        if name in ('E4','E6'):
            # Same path, weights and interactions, with only the availability pattern retained.
            K=bank.K
            for cols,op,e in path:K=t.lerp(K,bank.extra(tuple(cols),op,True),e)
            out[name+'mask']=bank.solve(K).cpu().numpy()
            site_test(path,bank,'E7' if name=='E6' else 'scalar',out)
            for j in range(len(path)):
                out[name+'_drop'+str(j)]=bank.solve(bank.mixed(path[:j]+path[j+1:])).cpu().numpy()
    out['max_base']=np.max(abs(prev['Eq6']-out['E0']))
    assert out['max_base']<1.e-7
    for which,label,offset in [('E6','E8',0),('E4','scalar_random',100)]:
        path=paths[which]
        if not any(cols[0]<46 for cols,op,e in path):continue
        rng=np.random.default_rng(P['seed']+keys.index(k)+offset)
        random=[]
        for rep in range(10):
            seq=iter(rng.permutation(46).tolist())
            draw=[([next(seq) for i in cols] if cols[0]<46 else cols,op,e) for cols,op,e in path]
            random.append(bank.solve(bank.mixed(draw)).cpu().numpy())
        out[label]=np.stack(random)
    assert all(np.isfinite(x).all() for n,x in out.items() if n!='signature')
    tmp=f.with_suffix('.part')
    with tmp.open('wb') as h:np.savez_compressed(h,**out)
    tmp.replace(f)
    print(k,'inferred',flush=True)
if __name__=='__main__':
    stamp=locks()
    for k in keys:one(k,stamp)
    data=dict(signature=stamp,files={k:digest(O/('out_'+k+'.npz')) for k in keys})
    f=O/'prediction_lock.json'
    if f.exists():assert read(f)==data
    else:save(f,data)
