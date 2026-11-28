from pathlib import Path
import numpy as np
import pandas as pd
import json
from hashlib import sha256

out=Path(__file__).resolve().parent
root=out.parents[1]
role_ids=pd.read_csv(out.parent/'1127_Perera位点贡献验证/paired_predictions.csv.gz',usecols=['row_id','pair_key']).drop_duplicates().set_index('row_id').sort_index()
keys=pd.read_csv(out.parent/'1127_Perera位点贡献验证/paired_predictions.csv.gz',usecols=['scheme','fold','row_id','y_true'],dtype={'fold':str})
key_schemes={'official':'official70_30','boryl':'leave_boryl','leaving':'leave_leaving'}
targets=[]
summary=[]
for file in sorted((out/'pred').glob('*.npz')):
    with np.load(file) as p:
        task,fold=str(p['task']),str(p['fold'])
        if task=='pair':continue
        y=100*p['yield_true'].astype(float)
        test=p['te']
        source_fold=fold if task=='official' else f'substrate_{int(fold):02d}'
        baseline=keys[(keys.scheme==key_schemes[task])&(keys.fold==source_fold)].set_index('row_id')
        assert set(baseline.index)==set(test)
        assert np.allclose(y,baseline.loc[test].y_true,atol=0.0001)
        error=np.abs(np.clip(p['pred'],0.,1.)*100-y)
        item=dict(task=task,fold=fold,seed=int(p['seed']),arm=str(p['name']),params=int(p['parameters']),
                  epochs=int(p['epochs']),max_swap_error=float(p['invariant_error']),train_s=float(p['seconds']))
        summary.append(dict(item,mae=error.mean(),n_test=len(test)))
        targets.append(pd.DataFrame(dict(item,row=test,y=y,error=error,pair=role_ids.loc[test].pair_key.to_numpy())))
m=pd.DataFrame(summary)
assert len(m)==84 and m[['task','fold','seed','arm']].duplicated().sum()==0
assert m.params.nunique()==1 and m.epochs.nunique()==1
assert m.max_swap_error.max()<1e-6
p=pd.concat(targets,ignore_index=True).pivot(index=['task','fold','seed','row','y','pair'],columns='arm',values='error')
assert not p.isna().any().any()
p['delta']=p.no_aux-p.no_aux_symmetric
m.to_csv(out/'role_metrics_by_fold.csv',index=False,encoding='utf-8-sig')
means=m.groupby(['task','arm'])['mae'].mean().unstack()
comparisons=[]
for task,g in p.groupby(level='task'):
    fold=g.groupby(level='fold').delta.mean()
    col='pair' if task=='official' else 'fold'
    vals=g.groupby(level=col).delta.mean().to_numpy()
    boot=np.random.default_rng(20261128).choice(vals,(20000,len(vals)),replace=True).mean(1)
    comparisons.append(dict(task=task,role_mae=means.loc[task,'no_aux'],
       symmetric_mae=means.loc[task,'no_aux_symmetric'],matched_fold_delta=fold.mean(),
       better_folds=int(sum(fold<0)),n_folds=len(fold),bootstrap_unit=col,
       bootstrap_n=len(vals),low=np.quantile(boot,.025),high=np.quantile(boot,.975),
       max_swap_error_fraction=m.loc[m.task==task,'max_swap_error'].max()))
summary=pd.DataFrame(comparisons)
summary.to_csv(out/'role_summary.csv',index=False,encoding='utf-8-sig')
print(summary.round(4).to_string(index=False))

