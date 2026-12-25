"""Exploratory estimator swap, deliberately no target product nor extra chemistry.
Run after reading the shared-cohort systems results. No parameter selection."""
from match import H,D,read,store,st,y
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
cols=read(D/'rea_coverage.json')['selected_zero_based']
X=np.load(H/'rea43.npy')[:,cols]
assert X.shape[1]==9
for key in read(D/'splits.json'):
    if key.startswith('B80'):continue
    f=H/('same9_'+key+'.npz')
    if f.exists():continue
    z=np.load(H/('RF023_'+key+'.npz'))
    a,b=z['a'],z['b']
    assert not set(a)&set(b)
    x=StandardScaler().fit(X[a]).transform(X[np.r_[a,b]])
    k=np.exp(-cdist(x,x[:len(a)],'sqeuclidean')/9)
    h=st.heads(st.predict(k,.12,st.outputs(y[a]),len(a)))
    store(f,a=a,b=b,Q9mean=h[:,0],Q9=h[:,2])
    print(key,flush=True)
