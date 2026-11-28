from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
import sys
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'suzuki_evidence_completion_20261016'))
import feature_experiments as fe
HERE=Path(__file__).resolve().parent
ARMS=['B','B+Glocal','B+Xlocal','B+Dlocal','B+Xlocal+Dlocal','B+Glocal+Xlocal','B+Glocal+Dlocal','B+Glocal+Xlocal+Dlocal','B+Xcommon+Dcommon','B+Xcommon+Dcommon+Glocal','B+Xcommon+Dcommon+Xlocal+Dlocal','B+Xcommon+Dcommon+Glocal+Xlocal+Dlocal']
EXTRA={
'B':[], 'B+Glocal':['glocal'], 'B+Xlocal':['xl'], 'B+Dlocal':['dl'], 'B+Xlocal+Dlocal':['xl','dl'],
'B+Glocal+Xlocal':['glocal','xl'], 'B+Glocal+Dlocal':['glocal','dl'], 'B+Glocal+Xlocal+Dlocal':['glocal','xl','dl'],
'B+Xcommon+Dcommon':['x','d'], 'B+Xcommon+Dcommon+Glocal':['x','d','glocal'],
'B+Xcommon+Dcommon+Xlocal+Dlocal':['x','d','xl','dl'], 'B+Xcommon+Dcommon+Glocal+Xlocal+Dlocal':['x','d','glocal','xl','dl']}
COST={'B':0,'B+Glocal':10,'B+Xlocal':12,'B+Dlocal':12,'B+Xlocal+Dlocal':24,'B+Glocal+Xlocal':22,'B+Glocal+Dlocal':22,'B+Glocal+Xlocal+Dlocal':34,'B+Xcommon+Dcommon':24,'B+Xcommon+Dcommon+Glocal':34,'B+Xcommon+Dcommon+Xlocal+Dlocal':48,'B+Xcommon+Dcommon+Glocal+Xlocal+Dlocal':58}

def model(name):
    if name=='XGB_08': cs=.8
    elif name=='XGB_10': cs=1.
    elif name=='RF_07': return RandomForestRegressor(n_estimators=200,max_features=.7,min_samples_leaf=2,random_state=20261003,n_jobs=4)
    else: raise ValueError(name)
    return XGBRegressor(objective='reg:squarederror',n_estimators=300,max_depth=6,learning_rate=.05,subsample=.8,colsample_bytree=cs,reg_lambda=1.,tree_method='hist',n_jobs=4,random_state=20261003)

def load_inputs(ds):
    df,blocks,c,z,audit=fe.make_features(ds)
    tab=pd.read_csv(ROOT/'suzuki_geometry_ensemble_20261017/geometry/component_features.csv')
    tab=tab[tab.dataset==ds].set_index('component_id')
    cols=[f'G4_{i}' for i in [3,4,5,6,7]]
    parts=[]
    for role in ['boryl','leaving']:
        parts.append(tab.loc[df[f'{role}_component_id'],cols].to_numpy(float))
    blocks['glocal']=np.hstack(parts).astype(np.float32)
    return df,blocks,c,z,audit

def build(blocks,c,z,tr,te,arm):
    enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False,dtype=np.float32)
    a=[enc.fit_transform(c.iloc[tr]),blocks['fp'][tr]]
    b=[enc.transform(c.iloc[te]),blocks['fp'][te]]
    nt=[z[tr]] if z.shape[1] else []; ne=[z[te]] if z.shape[1] else []
    nt.append(blocks['cheap'][tr]); ne.append(blocks['cheap'][te])
    for k in EXTRA[arm]: nt.append(blocks[k][tr]); ne.append(blocks[k][te])
    im=SimpleImputer(strategy='median'); sc=MinMaxScaler()
    a.append(sc.fit_transform(im.fit_transform(np.hstack(nt))).astype(np.float32))
    b.append(sc.transform(im.transform(np.hstack(ne))).astype(np.float32))
    aa,bb=np.hstack(a),np.hstack(b); keep=np.ptp(aa,axis=0)>0
    return aa[:,keep],bb[:,keep]

def score(y,p): return {'mae':float(mean_absolute_error(y,p)),'rmse':float(np.sqrt(mean_squared_error(y,p))),'r2':float(r2_score(y,p))}
def model_specs(): return [('XGB_08','XGB_10','RF_07')]
def run_outer():
    out=HERE/'outer';out.mkdir(parents=True,exist_ok=True)
    for ds in ['perera','angello','aircp']:
        df,blocks,c,z,audit=load_inputs(ds); y=df.yield_pct.to_numpy(float)
        rows=[];preds=[]
        for scheme,fid,tr,te in fe.splits(ds,df):
            for mn in ['XGB_08','XGB_10','RF_07']:
                for arm in ARMS:
                    xx,xt=build(blocks,c,z,tr,te,arm); est=model(mn); est.fit(xx,y[tr]); p=np.clip(est.predict(xt),0,100)
                    rows.append(dict(dataset=ds,scheme=scheme,fold=str(fid),model=mn,arm=arm,n_train=len(tr),n_test=len(te),n_features=xx.shape[1],**score(y[te],p)))
                    preds.extend(dict(dataset=ds,scheme=scheme,fold=str(fid),model=mn,arm=arm,row_id=int(i),pair_key=str(df.iloc[i].pair_key),boryl=str(df.iloc[i].boryl_component_id),leaving=str(df.iloc[i].leaving_component_id),y_true=float(y[i]),y_pred=float(v)) for i,v in zip(te,p))
            pd.DataFrame(rows).to_csv(out/f'{ds}_metrics.csv',index=False,encoding='utf-8-sig')
            pd.DataFrame(preds).to_csv(out/f'{ds}_predictions.csv.gz',index=False,compression='gzip')
            print(f'{ds}/{scheme}/{fid} complete; total_fits={len(rows)}',flush=True)
        pd.DataFrame(rows).to_csv(out/f'{ds}_metrics.csv',index=False,encoding='utf-8-sig')
        pd.DataFrame(preds).to_csv(out/f'{ds}_predictions.csv.gz',index=False,compression='gzip')
        (out/f'{ds}_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')

def run_nested_perera():
    out=HERE/'nested';out.mkdir(parents=True,exist_ok=True)
    ds='perera';df,blocks,c,z,audit=load_inputs(ds); y=df.yield_pct.to_numpy(float)
    outer_rows=list(fe.splits(ds,df)); choices=[]; all_scores=[]
    for scheme,fid,tr,te in outer_rows:
        if scheme=='leave_boryl': groups=df.iloc[tr].boryl_component_id.astype(str).to_numpy()
        elif scheme=='leave_leaving': groups=df.iloc[tr].leaving_component_id.astype(str).to_numpy()
        else: groups=df.iloc[tr].pair_key.astype(str).to_numpy()
        if len(set(groups))<3: continue
        inner=list(GroupKFold(3).split(np.arange(len(tr)),groups=groups))
        arm_maes={a:[] for a in ARMS}
        for j,(itr,ival) in enumerate(inner):
            tin=tr[itr]; vin=tr[ival]
            for arm in ARMS:
                xx,xt=build(blocks,c,z,tin,vin,arm); est=model('XGB_08'); est.fit(xx,y[tin]); p=np.clip(est.predict(xt),0,100)
                arm_maes[arm].append(float(mean_absolute_error(y[vin],p)))
        means={a:float(np.mean(v)) for a,v in arm_maes.items()}; ses={a:float(np.std(v,ddof=1)/np.sqrt(len(v))) for a,v in arm_maes.items()}
        best=min(means,key=means.get); threshold=means[best]+ses[best]
        eligible=[a for a in ARMS if means[a]<=threshold]
        chosen=min(eligible,key=lambda a:(COST[a],ARMS.index(a)))
        choices.append(dict(dataset=ds,scheme=scheme,fold=str(fid),chosen=chosen,best_inner=best,best_inner_mae=means[best],one_se_threshold=threshold,chosen_inner_mae=means[chosen],n_inner=3))
        all_scores.extend(dict(dataset=ds,scheme=scheme,fold=str(fid),arm=a,inner_mean_mae=means[a],inner_se=ses[a]) for a in ARMS)
        pd.DataFrame(choices).to_csv(out/'choices.csv',index=False,encoding='utf-8-sig')
        pd.DataFrame(all_scores).to_csv(out/'inner_scores.csv',index=False,encoding='utf-8-sig')
        print(f'nested/perera/{scheme}/{fid} chose {chosen}; best={best}',flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['outer','nested'],required=True);a=ap.parse_args()
    start=time.time(); run_outer() if a.mode=='outer' else run_nested_perera()
    (HERE/f'{a.mode}_complete.json').write_text(json.dumps({'mode':a.mode,'completed':True,'elapsed_s':time.time()-start},indent=2),encoding='utf-8')
if __name__=='__main__': main()
