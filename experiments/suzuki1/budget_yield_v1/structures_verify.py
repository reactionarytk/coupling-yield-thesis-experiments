"""Verify archived Tanimoto matrices and condition data without labels."""
def check():
    from common_data import mat,digest,root,gm,np
    from sklearn.feature_extraction import DictVectorizer
    def jac(x,y=None):
        y=x if y is None else y
        n=(x @ y.T).toarray()
        return n/np.maximum(1,x.sum(1).A+y.sum(1).A.T-n)
    a,b,p=[gm.whole[:,s:s+1024] for s in range(0,3072,1024)]
    q=np.arange(0,len(gm.rows),11)
    arrays=dict(A=a,B=b,P=p,L200=gm.mats['L200'],L210=gm.mats['L210'])
    for s,x in arrays.items():assert np.allclose(mat(s)[q],jac(x[q],x))
    assert np.allclose(mat('AB')[q],jac(a[q],b))
    temp=np.array([r['temperature'][0] for r in gm.rows],dtype='f')
    ok=np.array([r['temperature'][-1] not in ['missing','unparsed'] for r in gm.rows])
    v=np.exp(-abs(temp[q,None]-temp[None,:])*5)*ok[q,None]*ok
    for field in ['Reagent','CatalystSMILES','SolventSMILES']:
        desc=[{k:1 for k in r['typed'] if k.startswith(field+'=') and not k.endswith('=<missing>')} for r in gm.rows]
        c=DictVectorizer(dtype=np.float32).fit_transform(desc)
        v+=jac(c[q],c)
    assert np.allclose(mat('C')[q],v/4)
    return dict(checked_rows=len(q),matrix_sha256={k:digest(root/'rsay/scratch'/(k+'.npy')) for k in [*arrays,'AB','C']})
