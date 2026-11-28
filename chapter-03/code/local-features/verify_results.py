from pathlib import Path
import numpy as np,pandas as pd,json
ROOT=Path(__file__).resolve().parent.parent; HERE=Path(__file__).resolve().parent
arms=['B','B+Glocal','B+Xlocal','B+Dlocal','B+Xlocal+Dlocal','B+Glocal+Xlocal','B+Glocal+Dlocal','B+Glocal+Xlocal+Dlocal','B+Xcommon+Dcommon','B+Xcommon+Dcommon+Glocal','B+Xcommon+Dcommon+Xlocal+Dlocal','B+Xcommon+Dcommon+Glocal+Xlocal+Dlocal']
expected_splits={'perera':21,'angello':11,'aircp':13};result={'status':'passed','datasets':{}}
for ds,ns in expected_splits.items():
 m=pd.read_csv(HERE/'outer'/f'{ds}_metrics.csv',dtype={'fold':str});p=pd.read_csv(HERE/'outer'/f'{ds}_predictions.csv.gz',dtype={'fold':str})
 assert m.groupby(['scheme','fold']).ngroups==ns
 assert len(m)==ns*12*3 and not m.duplicated(['dataset','scheme','fold','model','arm']).any()
 assert np.isfinite(m[['mae','rmse','r2']].to_numpy()).all()
 assert np.isfinite(p[['y_true','y_pred']].to_numpy()).all() and p.y_pred.between(0,100).all()
 for (scheme,fold,mn),g in m.groupby(['scheme','fold','model']):
  assert set(g.arm)==set(arms) and g.arm.nunique()==12
 for (scheme,fold,mn),g in p.groupby(['scheme','fold','model']):
  baseline=g[g.arm=='B'].set_index('row_id').sort_index()
  assert len(baseline)>0
  for arm in arms:
   q=g[g.arm==arm].set_index('row_id').sort_index()
   assert q.index.equals(baseline.index),(ds,scheme,fold,mn,arm,'test row alignment')
 # Replayed B predictions vs old fixed-baseline caches where available.
 oldmodels={'XGB_08':'xgboost','RF_07':'random_forest'}; parity=0;maxdiff=0.0
 for (scheme,fold,mn),g in p.groupby(['scheme','fold','model']):
  oldmn=oldmodels.get(mn)
  if not oldmn: continue
  cache=ROOT/'suzuki_evidence_completion_20261016'/'feature_results_v2'/ds/f'cache_{oldmn}_{scheme}_{fold}_F1_cheap.npz'
  if cache.exists():
   a=np.load(cache); rows=np.asarray(a['test_rows']); q=g[g.arm=='B'].set_index('row_id').loc[rows]
   diff=float(np.max(np.abs(q.y_pred.to_numpy()-a['pred'])));maxdiff=max(maxdiff,diff);parity+=1
 result['datasets'][ds]={'outer_settings':ns,'fits':len(m),'prediction_records':len(p),'baseline_parity_checks':parity,'max_abs_baseline_prediction_difference':maxdiff,'metric_and_prediction_checks':'passed'}
ch=pd.read_csv(HERE/'nested'/'choices.csv');sel=pd.read_csv(HERE/'nested'/'selected_outer_comparison.csv')
assert len(ch)==21 and len(sel)==21 and np.isfinite(sel[['delta_mae','delta_rmse','delta_r2']].to_numpy()).all()
result['nested_choices']={str(k):int(v) for k,v in ch.chosen.value_counts().items()};result['nested_selected_outer_splits']=len(sel)
(HERE/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False,indent=2))
