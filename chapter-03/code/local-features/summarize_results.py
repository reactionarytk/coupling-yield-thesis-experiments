from pathlib import Path
import pandas as pd, numpy as np, json
root=Path(__file__).resolve().parent
allm=[]; allp=[]
for ds in ['perera','angello','aircp']:
    m=pd.read_csv(root/'outer'/f'{ds}_metrics.csv',dtype={'fold':str}); p=pd.read_csv(root/'outer'/f'{ds}_predictions.csv.gz',dtype={'fold':str})
    allm.append(m); allp.append(p)
m=pd.concat(allm,ignore_index=True); p=pd.concat(allp,ignore_index=True)
# Fold-paired differences vs B
b=m[m.arm=='B'][['dataset','scheme','fold','model','mae','rmse','r2']].rename(columns={'mae':'mae_B','rmse':'rmse_B','r2':'r2_B'})
d=m.merge(b,on=['dataset','scheme','fold','model'],how='inner')
d['delta_mae']=d.mae-d.mae_B; d['delta_rmse']=d.rmse-d.rmse_B; d['delta_r2']=d.r2-d.r2_B
summ=d.groupby(['dataset','scheme','model','arm'],as_index=False).agg(n_splits=('fold','nunique'),mae_mean=('mae','mean'),mae_sd=('mae','std'),rmse_mean=('rmse','mean'),r2_mean=('r2','mean'),delta_mae_mean=('delta_mae','mean'),delta_rmse_mean=('delta_rmse','mean'),delta_r2_mean=('delta_r2','mean'),mae_winning_splits=('delta_mae',lambda x:int((x<0).sum())))
# pooled scores with test rows concatenated; separate by dataset/scheme/model/arm
po=[]
for key,g in p.groupby(['dataset','scheme','model','arm']):
    po.append(dict(zip(['dataset','scheme','model','arm'],key),**{'pooled_'+k:v for k,v in {'mae':float(np.mean(np.abs(g.y_true.to_numpy()-g.y_pred.to_numpy()))),'rmse':float(np.sqrt(np.mean((g.y_true.to_numpy()-g.y_pred.to_numpy())**2))),'r2':float(1-np.sum((g.y_true.to_numpy()-g.y_pred.to_numpy())**2)/np.sum((g.y_true.to_numpy()-g.y_true.mean())**2))}.items()}))
po=pd.DataFrame(po); summ=summ.merge(po,on=['dataset','scheme','model','arm'],how='left')
summ.to_csv(root/'outer'/'summary_paired.csv',index=False,encoding='utf-8-sig')
# XGB feature-column sampling comparison
x=m[m.model.isin(['XGB_08','XGB_10'])].pivot(index=['dataset','scheme','fold','arm'],columns='model',values=['mae','rmse','r2']).reset_index()
cols=['dataset','scheme','fold','arm']; x.columns=[c if isinstance(c,str) else '_'.join(str(v) for v in c if v) for c in x.columns]
x['dMAE_XGB10_minus_XGB08']=x['mae_XGB_10']-x['mae_XGB_08'];x['dRMSE_XGB10_minus_XGB08']=x['rmse_XGB_10']-x['rmse_XGB_08'];x['dR2_XGB10_minus_XGB08']=x['r2_XGB_10']-x['r2_XGB_08']
xs=x.groupby(['dataset','scheme','arm'],as_index=False).agg(n=('fold','nunique'),delta_mae=('dMAE_XGB10_minus_XGB08','mean'),delta_rmse=('dRMSE_XGB10_minus_XGB08','mean'),delta_r2=('dR2_XGB10_minus_XGB08','mean'),xgb10_mae_wins=('dMAE_XGB10_minus_XGB08',lambda a:int((a<0).sum())))
xs.to_csv(root/'outer'/'colsample_sensitivity.csv',index=False,encoding='utf-8-sig')
# Nested choices evaluated on held-out outer folds
ch=pd.read_csv(root/'nested'/'choices.csv',dtype={'fold':str}); ch.to_csv(root/'nested'/'choices.csv',index=False,encoding='utf-8-sig')
per=m[m.dataset=='perera']; chosen=ch.merge(per,on=['dataset','scheme','fold'],how='inner') if False else None
# explicit join by chosen arm and model
sel=ch.merge(per[per.model=='XGB_08'],on=['dataset','scheme','fold'],how='inner')
# merge includes all arms; retain chosen prediction and baseline, then compare
selc=sel[sel.arm==sel.chosen][['dataset','scheme','fold','mae','rmse','r2','chosen']].rename(columns={'mae':'selected_mae','rmse':'selected_rmse','r2':'selected_r2'})
selb=per[(per.model=='XGB_08')&(per.arm=='B')][['dataset','scheme','fold','mae','rmse','r2']].rename(columns={'mae':'base_mae','rmse':'base_rmse','r2':'base_r2'})
selc=selc.merge(selb,on=['dataset','scheme','fold']); selc['delta_mae']=selc.selected_mae-selc.base_mae; selc['delta_rmse']=selc.selected_rmse-selc.base_rmse;selc['delta_r2']=selc.selected_r2-selc.base_r2
selc.to_csv(root/'nested'/'selected_outer_comparison.csv',index=False,encoding='utf-8-sig')
# compact JSON of key summaries
out={
 'outer_fits':int(len(m)), 'prediction_records':int(len(p)),
 'nested_choices':{str(k):int(v) for k,v in ch.chosen.value_counts().items()},
 'nested_best_inner':{str(k):int(v) for k,v in ch.best_inner.value_counts().items()},
 'nested_selected_outer':{'n':int(len(selc)),'mean_delta_mae':float(selc.delta_mae.mean()),'mean_delta_rmse':float(selc.delta_rmse.mean()),'mean_delta_r2':float(selc.delta_r2.mean()),'mae_win_splits':int((selc.delta_mae<0).sum()),'n_splits':int(len(selc))},
 'perera_official_main':summ[(summ.dataset=='perera')&(summ.scheme=='official70_30')&(summ.model.isin(['XGB_08','XGB_10','RF_07']))&(summ.arm.isin(['B','B+Glocal','B+Xlocal','B+Dlocal','B+Xlocal+Dlocal','B+Glocal+Xlocal+Dlocal','B+Xcommon+Dcommon','B+Xcommon+Dcommon+Glocal+Xlocal+Dlocal']))].to_dict('records'),
 'adoption_rule':'pre-frozen project-specific; internal selection, paired outer MAE with non-regressing secondary metrics, directional external support required',
}
(root/'results_summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in out.items() if k!='perera_official_main'},ensure_ascii=False,indent=2))
print('\nPerera official selected arms:')
print(summ[(summ.dataset=='perera')&(summ.scheme=='official70_30')&(summ.model=='XGB_08')&(summ.arm.isin(['B','B+Glocal','B+Xlocal','B+Dlocal','B+Xlocal+Dlocal','B+Glocal+Xlocal','B+Glocal+Dlocal','B+Glocal+Xlocal+Dlocal','B+Xcommon+Dcommon','B+Xcommon+Dcommon+Glocal+Xlocal+Dlocal']))][['arm','mae_mean','rmse_mean','r2_mean','pooled_r2','delta_mae_mean','delta_rmse_mean','mae_winning_splits']].to_string(index=False))

