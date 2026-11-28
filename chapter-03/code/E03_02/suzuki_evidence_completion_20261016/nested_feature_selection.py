"""Select candidate blocks inside training data; baseline remains eligible."""
import argparse,json,time
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold,train_test_split
from feature_experiments import HERE,make_features,splits,build_x,estimator,score

ARMS=['F1_cheap','F2_xTB','F3_DFT','F4_joint','S_xTB_local','S_DFT_local']
COST={'F1_cheap':0,'F2_xTB':1,'S_xTB_local':1,'F3_DFT':2,'S_DFT_local':2,'F4_joint':3}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',required=True);args=ap.parse_args()
    out=HERE/'feature_results_v2'/args.dataset/'nested_selection';out.mkdir(exist_ok=True)
    df,b,c,z,audit=make_features(args.dataset);y=df.yield_pct.to_numpy(float);rows=[];preds=[];detail=[];start=time.time()
    for scheme,fid,tr,te in splits(args.dataset,df):
        # Further development on historical Perera/Angello; new AI_RCP outcomes
        # remain outside all block choices for their corresponding outer fold.
        if 'boryl' in scheme:groupcol='boryl_component_id'
        elif 'leaving' in scheme:groupcol='leaving_component_id'
        else:groupcol='pair_key'
        groups=df.iloc[tr][groupcol].to_numpy();n=min(3,len(set(groups)))
        inner=[(tr[a],tr[v]) for a,v in GroupKFold(n).split(tr,groups=groups)]
        scores={}
        for arm in ARMS:
            fold_scores=[]
            for k,(fit,val) in enumerate(inner):
                cache=out/f'{scheme}_{fid}_{arm}_inner{k}.npz'
                if cache.exists():p=np.load(cache)['pred']
                else:
                    xx,vv=build_x(b,c,z,fit,val,arm);m=estimator('xgboost');m.fit(xx,y[fit]);p=np.clip(m.predict(vv),0,100);np.savez_compressed(cache,pred=p)
                s=score(y[val],p);fold_scores.append(s['mae']);detail.append(dict(scheme=scheme,fold=fid,arm=arm,inner_fold=k,**s))
            scores[arm]=(float(np.mean(fold_scores)),float(np.std(fold_scores,ddof=1)/np.sqrt(n)))
        best=min(scores,key=lambda arm:scores[arm][0]);limit=scores[best][0]+scores[best][1]
        eligible=[arm for arm in ARMS if scores[arm][0]<=limit]
        chosen=min(eligible,key=lambda arm:(COST[arm],scores[arm][0],arm))
        outercache=HERE/'feature_results_v2'/args.dataset/f'cache_xgboost_{scheme}_{fid}_{chosen}.npz'
        if outercache.exists():p=np.load(outercache)['pred']
        else:
            xx,vv=build_x(b,c,z,tr,te,chosen);m=estimator('xgboost');m.fit(xx,y[tr]);p=np.clip(m.predict(vv),0,100)
        rows.append(dict(scheme=scheme,fold=fid,selected_arm=chosen,inner_best_arm=best,inner_mae=scores[chosen][0],one_se_limit=limit,n_train=len(tr),n_test=len(te),**score(y[te],p)))
        preds.extend(dict(scheme=scheme,fold=fid,row_id=int(i),selected_arm=chosen,y_true=float(y[i]),y_pred=float(v),boryl=df.iloc[i].boryl_component_id,leaving=df.iloc[i].leaving_component_id) for i,v in zip(te,p))
        pd.DataFrame(rows).to_csv(out/'selection_by_outer_split.csv',index=False,encoding='utf-8-sig')
        print(args.dataset,scheme,fid,chosen,f'{time.time()-start:.1f}s',flush=True)
    pd.DataFrame(preds).to_csv(out/'predictions.csv.gz',index=False,compression='gzip');pd.DataFrame(detail).to_csv(out/'inner_results.csv',index=False)
    summary=pd.DataFrame(rows).groupby('scheme').agg(n_splits=('fold','size'),mae_mean=('mae','mean'),rmse_mean=('rmse','mean'),r2_mean=('r2','mean')).reset_index()
    summary.to_csv(out/'summary.csv',index=False,encoding='utf-8-sig')
    (out/'completion.json').write_text(json.dumps(dict(status='completed',elapsed_seconds=time.time()-start,selection='train-only group CV; one-SE prefer cheap; random controls ineligible'),indent=2),encoding='utf-8')
if __name__=='__main__':main()
