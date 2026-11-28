from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr

out = Path(__file__).resolve().parent
root = out.parents[1]
archive = root / '00_当前论文/07_分章代码数据与结果'
dataset = archive/'第三章/数据/E03_01_三套数据与角色特征接口/results'
raw = pd.read_csv(dataset/'categorical_baselines/suzuki_hte_5760_normalized.csv',keep_default_na=False)
archive_preds = pd.read_csv(out.parent/'1127_Perera位点贡献验证/paired_predictions.csv.gz',dtype={'fold':str})
keys = archive_preds[['row_id','original_index','pair_key']].drop_duplicates().set_index('row_id').sort_index()
assert len(keys)==len(raw)==5760 and np.array_equal(keys.original_index,raw.original_index)
design = pd.DataFrame(index=raw.index)
design[['B','L']]=keys.pair_key.str.split('||',regex=False,expand=True)
design['P']=keys.pair_key
conditions = ['ligand','base','solvent']
for key,col in zip(conditions,['Ligand_Short_Hand','Reagent_1_Short_Hand','Solvent_Normalized']):
    design[key]=raw[col].astype(str)
design['C']=design[conditions].astype(str).agg('|'.join,axis=1)
for axis in ['B','L','P']:
    for key in conditions:
        design[f'{axis}_{key}'] = design[axis]+'|'+design[key]
# Two nested controls. Use the same fixed penalty for all held-out rows.
additive=['B','L','P','C']+conditions
xterms=[f'{axis}_{key}' for axis in ['B','L'] for key in conditions]
arms={'additive':additive,'role_condition_interactions':additive+xterms}
source = next((archive/'第四章/结果').rglob('单模型完整结果'))
y = raw.yield_pct.to_numpy()
r=[];k=[];points=[]
for path in sorted(source.glob('*/predictions.npz')):
    tag=path.parent.name
    if tag.startswith('official'):
        scheme='official70_30'; fold=tag.removeprefix('official')
    else:
        scheme='leave_boryl' if tag[5]=='b' else 'leave_leaving';fold=f'substrate_{int(tag[6:]):02d}'
    with np.load(path) as archive_fold:
        tr,te=archive_fold['outer_train'],archive_fold['test']
        assert not np.intersect1d(tr,te).size and len(np.union1d(tr,te))==len(y)
        assert np.allclose(archive_fold['y_true']*100,y[te],atol=.0001)
        predictions={name:vals*100 for name,vals in zip(archive_fold['names'].astype(str),archive_fold['clipped']) if name in ('original','stable_graph','RF')}
    aligned=archive_preds[(archive_preds.scheme==scheme)&(archive_preds.fold==fold)].set_index('row_id').loc[te]
    assert np.array_equal(aligned.original_index,raw.iloc[te].original_index)
    predictions['XGB_Morgan']=aligned.A_Morgan.to_numpy()
    for name,columns in arms.items():
        enc=OneHotEncoder(handle_unknown='ignore')
        train=enc.fit_transform(design.iloc[tr][columns]); test=enc.transform(design.iloc[te][columns])
        model=Ridge(alpha=1.0,solver='lsqr',tol=1e-9).fit(train,y[tr])
        predictions[name]=np.clip(model.predict(test),0.,100.)
    for name,pred in predictions.items():
        r.append(dict(scheme=scheme,fold=fold,model=name,n_test=len(te),mae=np.mean(np.abs(pred-y[te]))))
    snapshot=pd.DataFrame(predictions)
    snapshot['scheme']=scheme;snapshot['fold']=fold;snapshot['row_id']=te;snapshot['y']=y[te]
    points.append(snapshot)
    if scheme!='official70_30':continue
    for pair,grp in design.iloc[te].groupby('P'):
        ids=grp.index.to_numpy();case=raw.iloc[ids][['original_index','yield_pct']].copy()
        for name,pred in predictions.items():
            case['score']=pd.Series(pred,index=te).loc[ids]
            ordered=case.sort_values(['score','original_index'],ascending=[False,True])
            gap=case.yield_pct.max()-ordered.iloc[:5].yield_pct.max()
            k.append(dict(fold=fold,pair=pair,model=name,n_candidates=len(case),top5_gap=gap,top1_gap=case.yield_pct.max()-ordered.iloc[0].yield_pct))
r=pd.DataFrame(r);k=pd.DataFrame(k)
pd.concat(points,ignore_index=True).to_csv(out/'predictions.csv.gz',index=False,compression='gzip')
r.to_csv(out/'逐折误差.csv',index=False,encoding='utf-8-sig');k.to_csv(out/'逐底物对前五筛选.csv',index=False,encoding='utf-8-sig')
print(r.groupby(['scheme','model']).mae.mean().unstack().round(4).to_string())
print(k.groupby('model')[['top5_gap','top1_gap']].mean().round(4).to_string())
print(design[['B','L','P','C']].nunique().to_dict())

