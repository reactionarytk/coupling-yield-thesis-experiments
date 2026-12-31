"""Fixed-role held-out kernel and solver contrasts. No access to calibration labels."""
from kernels import *
import haywood as hv
def models(X,a,ix):
    s,h,ab,e=factors(X)
    yield 'K0',s
    yield 'K1',h
    yield 'K2',(s+h)/2
    yield 'Kadd',m.kernel(X,[T(m.P['old'])],'Add6')
    yield 'K3',s*h
    yield 'K4',ab*X[2]*h
    rows=np.ix_(st.recipe[ix],st.recipe[a])
    mol,raw,_=hv.extra()
    yield 'K4c',ab*X[2]*T(raw[rows])*X[6]
    yield 'K5',.25*s+.25*h+.5*s*h
    yield 'K6',combine(s,h,ab,e)
    yield 'K7',combine(s,h,s,e)
    yield 'K8',combine(s,h,ab,h)
    yield 'K9',(s+h+s*h+ab+ab*h+s*e)/6
    yield 'K10',combine(s,h,s,h)
    yield 'Hay',ab*X[2]*T(mol[rows])
def run(k):
    freeze=read(D/'selection.json')
    assert freeze['sig']==hv.stamp and freeze['completed']==2880
    f=O/('grid_'+k+'.json')
    assert digest(f)==freeze['grid'][k]
    sel=read(f);path=O/('kernel_'+k+'.npz')
    sig=stamp('selection.json','infer.py','haywood.py')
    if path.exists():
        assert str(np.load(path)['sig'])==sig
        return
    t0=time.perf_counter()
    a,b,ix,X,Y=setup(k);n=len(a)
    assert sel['train']==gm.sha(ids[a])
    ref=old(k,b)
    vals=dict(idx=b,sig=sig,RF=ref['RF'],ST=ref['ST'])
    detailed=[];weights={}
    for name,M in models(X,a,ix):
        gram=M[:n];Z=M[n:]
        assert (gram-gram.T).abs().max()<2.e-6
        eig=np.linalg.eigvalsh(gram[:256,:256].cpu().numpy()).min()
        assert eig>=-1.e-5
        sync();start=time.perf_counter()
        raw,w,chol=m.solve(gram.clone(),Z,Y)
        pred=m.readout(raw).cpu().numpy()
        sec=time.perf_counter()-start
        assert np.isfinite(pred).all()
        vals[name]=pred
        vals[name+'_mean']=raw[:,0].clamp(0,100).cpu().numpy()
        weights[name]=w.cpu().numpy()
        row=dict(split=k[:-2],fold=k[-1],method=name,fit=n,test=len(b),solve_seconds=round(sec,6),
            min_eig_256=round(eig,9),zero_cell=round(float((Z==0).double().mean()),8),
            no_hit=int((Z.max(1).values==0).sum()),mean_top=round(float(Z.max(1).values.mean()),7),
            participation_rank=round(float(gram.trace()**2/(gram**2).sum()),4),
            diagonal=round(float(gram.diagonal().mean()),6),reference_max='',svr_seconds='',svr_iter='',svr_support='')
        if name in ['K6','Kadd']:
            delta=abs(pred-ref['K' if name=='K6' else name])
            assert delta.max()<.1 and delta.mean()<.001
            row['reference_max']=delta.max()
        if name=='K6':
            prev=np.load(O/('orient_'+k+'.npz'))
            assert np.array_equal(prev['idx'],b) and abs(prev['R3']-pred).max()<1.e-6
        if name in hv.p['models']:
            A=gram.cpu().numpy();B=Z.cpu().numpy()
            assert np.max(abs(hv.gram(a,name)-A))<1.e-7
            start=time.perf_counter()
            vals[name+'SVR'],it,sv=hv.fit_sv(A,td.y[a],B,*sel['best'][name])
            row.update(svr_seconds=round(time.perf_counter()-start,6),svr_iter=it,svr_support=len(sv.support_))
            # Numeric checkpoints, no serialized estimators.
            weights[name+'_dual']=sv.dual_coef_.ravel()
            weights[name+'_intercept']=sv.intercept_
            weights[name+'_sv']=sv.support_
            assert abs((B[:,sv.support_]@sv.dual_coef_.ravel()+sv.intercept_[0]).clip(0,100)-vals[name+'SVR']).max()<1e-7
        detailed.append(row)
    npz(O/('weights_'+k+'.npz'),sig=sig,train=a,mu=Y.mean(0).cpu().numpy(),**weights)
    save(O/('timing_'+k+'.json'),detailed)
    npz(path,**vals,seconds=time.perf_counter()-t0)
    print(k,'OK',round(time.perf_counter()-t0,2),flush=True)
def seal():
    rows=[];lock={}
    for k in keys:
        rows+=read(O/('timing_'+k+'.json'))
        for prefix in ['kernel','weights','orient','role','model','timing','grid']:
            f=O/(prefix+'_'+k+('.json' if prefix in ['model','timing','grid'] else '.npz'))
            lock[f.name]=digest(f)
    assert len(rows)==420
    table(D/'diagnostics.csv',rows)
    save(D/'validation.json',dict(frozen=lock,cohort=td.sign,splits=digest(td.src/'splits.json'),device=m.device,
        gpu=t.cuda.get_device_name() if m.device=='cuda' else '',torch=t.__version__,scoring=digest(D/'score.py'),
        controls=dict(same_queries=True,inner_only_grid=True,reference_and_K6_verified=30,calibration_labels_read=False,
            paired_roles=270,paired_krr=420,paired_svr=60,cv_svr=2880)))
if __name__=='__main__':
    for k in sys.argv[1:] or keys:run(k)
    if len(sys.argv)==1:seal()
