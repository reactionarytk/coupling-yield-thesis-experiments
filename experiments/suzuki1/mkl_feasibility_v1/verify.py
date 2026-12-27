"""Independent NumPy/SciPy replay of both learned joint models, no new model selection."""
from predict import *
def verify():
    all_locked()
    m=read(D/'prediction_lock.json')
    errors=[];loss=[];exact_count=[]
    for k in keys():
        a,c,b,g,cv=checks(k)
        a=a[np.argsort(ids[a])];n=len(a)
        ii=np.r_[a,b]
        raw=load(O/('train_'+k+'.npz'))
        f=O/('test_'+k+'.npz')
        assert digest(f)==m['files'][k]
        result=load(f)
        y=td.y[a]
        ABP=[st.mat(t)[np.ix_(ii,a)].astype('d') for t in ['A','B','P']]
        A,B,_=ABP
        ri=np.ix_(st.recipe[ii],st.recipe[a])
        c0,e0,l0,d0=td.components()
        C,E,D2=[x[ri].astype('d') for x in (c0,e0,d0)]
        exact_count.append(int(E[n:].sum()) if k.startswith('recipe_') else 0)
        N=st.jac[np.ix_(st.reagent[ii],st.reagent[a])].astype('d')
        Tm=np.exp(-5*np.abs(st.temp[ii,None]-st.temp[a]))*st.ok[ii,None]*st.ok[a]*(st.typ[ii,None]==st.typ[a])
        assert np.allclose(.5*C+.25*E+.15*N+.10*Tm,l0[ri],atol=1.e-6)
        for mode in ('MKL6','MKL14'):
            vals=raw[mode]
            row=vals[np.argmin(vals[:,1]),6:]
            s,h=(row[6:9],row[9:]) if mode=='MKL14' else (P['structure'],P['condition'])
            S=sum(w*M for w,M in zip(s,ABP))
            H=sum(w*M for w,M in zip(h,[C,E,N,Tm,D2]))
            K=row[0]*S+row[1]*H+row[2]*S*H+row[3]*A*B+row[4]*A*B*H+row[5]*S*E
            cpu=st.heads(st.predict(K,P['ridge'],st.outputs(y),n))[:,2]
            diff=abs(cpu-result[mode])
            errors.append(float(diff.max()));loss.append(float(diff.mean()))
            assert diff.max()<1.e-5, (k,mode,diff.max())
        print(k,'ok',flush=True)
    assert sum(exact_count)==0
    report=dict(refits=len(errors),max_point=max(errors),max_fold_average=max(loss),recipe_shared_pairs=sum(exact_count))
    td.save(D/'replay.json',report);print(report)
if __name__=='__main__':verify()
