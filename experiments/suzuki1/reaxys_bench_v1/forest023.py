"""Use the published scikit-learn version in a separate Python 3.8 environment."""
from pathlib import Path
import numpy as np,os,sys,sklearn
from sklearn.ensemble import RandomForestRegressor
import json
assert sklearn.__version__=='0.23.1'
H=Path(os.environ['BENCH'])
D=Path(__file__).resolve().parent
z=np.load(H/'data.npz');x=np.load(H/'rea43.npy');y=z['y']
cols=json.loads((D/'rea_coverage.json').read_text())['selected_zero_based']
print(sklearn.__version__,flush=True)
for key in json.loads((D/'splits.json').read_text()):
    if key.startswith('B80'):continue
    src=H/('Rea_'+key+'.npz');f=H/('RF023_'+key+'.npz')
    if f.exists() or not src.exists():continue
    q=np.load(src);a,b=q['a'],q['b']
    assert not set(a)&set(b)
    outputs={}
    for m,xx in [('Rea',x[:,cols]),('Rea43',x)]:
        model=RandomForestRegressor(oob_score=True,n_estimators=500,random_state=42,n_jobs=2)
        model.fit(xx[a],y[a]);assert len(model.estimators_)==500
        outputs[m]=model.predict(xx[b])
    with f.with_suffix('.part').open('wb') as h:np.savez_compressed(h,a=a,b=b,**outputs)
    f.with_suffix('.part').replace(f)
    print(key,len(a),len(b),flush=True)
