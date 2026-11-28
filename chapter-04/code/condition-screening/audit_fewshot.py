"""Exploratory offline few-shot condition selection, fixed before reading outcomes."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

out = Path(__file__).resolve().parent
root = out.parents[1]
raw = pd.read_csv(root/'reaction-center-platform/experiments/suzuki_feature_validation/results/categorical_baselines/suzuki_hte_5760_normalized.csv',keep_default_na=False)
pred = pd.read_csv(out.parent/'1127_Perera位点贡献验证/paired_predictions.csv.gz',usecols=['row_id','original_index','pair_key'])
keys = pred.drop_duplicates().set_index('row_id').sort_index()
assert np.array_equal(raw.original_index,keys.original_index)
conditions = ['Ligand_Short_Hand','Reagent_1_Short_Hand','Solvent_Normalized']
raw['condition']=list(map(tuple,raw[conditions].to_numpy()))
raw['pair']=keys.pair_key
t=raw.pivot(index='pair',columns='condition',values='yield_pct').sort_index(axis=1)
assert t.shape==(15,384) and t.notna().all().all()
Y=t.to_numpy()
# Outcome-free coverage control with balanced weights for the three categorical factors.
catalog=pd.DataFrame(list(t.columns),columns=conditions)
onehot=pd.get_dummies(catalog.astype(str),dtype=float).to_numpy()
rows=[]
traces=[]
for target,name in enumerate(t.index):
    history=np.delete(Y,target,axis=0)
    avg=history.mean(axis=0)
    residual=history-avg
    residual-=residual.mean(axis=1,keepdims=True)
    # Predict deviation from average response using 3 leading response patterns.
    _,_,vh=np.linalg.svd(residual,full_matrices=False)
    basis=vh[:3].T*np.sqrt(t.shape[1])
    design=np.column_stack([np.ones(t.shape[1]),basis])
    for repeat in range(10):
        rng=np.random.default_rng(20261127+repeat)
        order=rng.permutation(t.shape[1])
        bank=order[:192]; panel=np.sort(order[192:])
        # Both sampling strategies share exactly the same evaluation panel.
        G=np.eye(4);chosen=[]
        for k in range(8):
            scores=np.einsum('ij,jk,ik->i',design[bank],np.linalg.inv(G),design[bank])
            scores[np.isin(bank,chosen)]=-np.inf
            nxt=bank[np.argmax(scores)]
            chosen.append(nxt); G+=np.outer(design[nxt],design[nxt])
        coverage=[]
        inverse=np.eye(onehot.shape[1])
        for k in range(8):
            rows_bank=onehot[bank]
            diversity=np.sum((rows_bank@inverse)*rows_bank,axis=1)
            diversity[np.isin(bank,coverage)]=-np.inf
            cond_id=bank[np.argmax(diversity)]
            coverage.append(cond_id)
            v=inverse@onehot[cond_id]
            inverse-=np.outer(v,v)/(1.+onehot[cond_id]@v)
        for selection,idx in [('random',bank[:8]),('designed',np.array(chosen)),('factor_coverage',np.array(coverage))]:
            assert len(set(idx))==8 and not np.intersect1d(idx,panel).size
            yobs=Y[target,idx]; offset=(yobs-avg[idx]).mean()
            beta=np.linalg.solve(design[idx].T@design[idx]+np.diag([0.,1.,1.,1.]),design[idx].T@(yobs-avg[idx]))
            # Closest historical profile after fitting one mean offset from the same 8 runs.
            h=history[:,idx]; a=yobs.mean()-h.mean(axis=1)
            neighbor=np.argmin(np.mean((h+a[:,None]-yobs)**2,axis=1))
            scores={'mean':avg,'offset':avg+offset,'neighbor':history[neighbor]+a[neighbor],
                    'rank3':avg+design@beta}
            for method,est in scores.items():
                picks=panel[np.argsort(-est[panel],kind='stable')[:5]]
                best=Y[target,panel].max()
                rows.append(dict(pair=name,repeat=repeat,sampling=selection,method=method,
                                 top5_gap=best-Y[target,picks].max(),mae=np.abs(np.clip(est[panel],0,100)-Y[target,panel]).mean()))
            traces.append(dict(pair=name,repeat=repeat,sampling=selection,probe_ids=' '.join(map(str,idx)),panel_ids=' '.join(map(str,panel))))
df=pd.DataFrame(rows)
assert len(df)==1800
df.to_csv(out/'新搭配八次测量回放.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(traces).to_csv(out/'探测条件与评价候选.csv.gz',index=False,compression='gzip')
pd.DataFrame({'condition_id':range(t.shape[1]),'condition':list(t.columns)}).to_csv(out/'条件编号.csv',index=False,encoding='utf-8-sig')
print(df.groupby(['sampling','method'])[['top5_gap','mae']].mean().round(3).to_string())
z=df.groupby(['pair','sampling','method']).top5_gap.mean().unstack(['sampling','method'])
for w in [('designed','mean'),('designed','neighbor'),('random','rank3'),('factor_coverage','rank3')]:
 diff=z['designed','rank3']-z[w]
 boot=np.random.default_rng(27).choice(diff,(20000,len(diff)),replace=True).mean(1)
 print('rank3 designed minus',w,round(diff.mean(),3),np.round(np.quantile(boot,[.025,.975]),3),'win/tie/loss',sum(diff<-.000001),sum(abs(diff)<=.000001),sum(diff>.000001))


totals=df.groupby(['sampling','method'])[['top5_gap','mae']].mean()
totals.to_csv(out/'八次测量回放汇总.csv',encoding='utf-8-sig')
pair_names=df.pair.drop_duplicates().str.split('||',regex=False,expand=True)
seen_b=pair_names[0].value_counts()
df['history_scope']=np.where(df.pair.str.split('||',regex=False,expand=True)[0].map(seen_b)==1,'new_boryl','known_components')
strata=df.groupby(['history_scope','sampling','method'])[['top5_gap','mae']].mean()
strata.to_csv(out/'八次测量按底物覆盖分层.csv',encoding='utf-8-sig')
print(strata.loc[(slice(None),slice(None),'rank3'),:].round(3))
