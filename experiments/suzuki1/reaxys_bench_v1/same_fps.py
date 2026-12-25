"""Sensitivity after main analysis: same 1,950 eligible rows as the nine-column RF.
Use only the primary held-out condition task and the original-style repeated split.
No modification to the full-cohort protocol or reuse of full-cohort fitted objects.
"""
from fps import vec,H,D
import json,os,sys,time,numpy as np
import xgboost as xgb
assert xgb.__version__=='1.5.0'
def run():
    todo=[(n,k) for k in json.loads((D/'splits.json').read_text()) if k.startswith(('recipe_','R90_')) for n in ['DRFP','RXNFP']]
    for name,key in todo:
        f=H/('sub_'+name+'_'+key+'.npz')
        if f.exists():continue
        mark=f.with_suffix('.claim')
        try:mark.touch(exist_ok=False)
        except FileExistsError:continue
        try:
            if f.exists():continue
            t=time.time()
            with np.load(H/('RF023_'+key+'.npz')) as z:a,b=z['a'],z['b']
            x=vec(name);y=np.load(H/'data.npz')['y']
            print(name,key,len(a),len(b),flush=True)
            fit=xgb.XGBRegressor(n_estimators=999,learning_rate=.01,max_depth=12,min_child_weight=6,colsample_bytree=.6,subsample=.8,random_state=42,n_jobs=2)
            fit.fit(x[a],y[a],verbose=False)
            pred=fit.predict(x[b])
            assert fit.get_booster().num_boosted_rounds()==999 and np.isfinite(pred).all()
            with f.with_suffix('.part').open('wb') as h:
                np.savez_compressed(h,p=pred,b=b,a=a,rounds=999,model=np.frombuffer(fit.get_booster().save_raw(),dtype='uint8'))
            f.with_suffix('.part').replace(f)
            print('saved',name,key,round(time.time()-t,2),flush=True)
        finally:mark.unlink()
if __name__=='__main__':run()
