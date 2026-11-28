from pathlib import Path
import numpy as np
import pandas as pd
import json
from hashlib import sha256
import argparse

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
ARCH=ROOT/'00_当前论文/07_分章代码数据与结果/第三章/数据/E03_01_三套数据与角色特征接口'

def fit_basis(history):
    mean=history.mean(0)
    centered=history-mean
    centered-=centered.mean(1,keepdims=True)
    _,_,vh=np.linalg.svd(centered,full_matrices=False)
    return mean,np.column_stack([np.ones(history.shape[1]),vh[:3].T*np.sqrt(history.shape[1])])

def correction(design,probe,labels,baseline):
    x=design[probe]
    resid=labels[probe]-baseline[probe]
    return design@np.linalg.solve(x.T@x+np.diag([0.,1.,1.,1.]),x.T@resid)

def score(record,y,panel,models):
    rows=[]
    for name,est in models.items():
        # Rank unrounded predictions. Clip only for MAE so adding an offset
        # does not introduce saturation ties or change the selected conditions.
        ranked=panel[np.argsort(-est[panel],kind='stable')]
        best=y[panel].max()
        rows.append(dict(record,model=name,mae=np.abs(np.clip(est[panel],0,100)-y[panel]).mean(),
                         gap1=best-y[ranked[0]],gap3=best-y[ranked[:3]].max(),
                         gap5=best-y[ranked[:5]].max()))
    return rows

def save(df,tag,metric):
    df.to_csv(OUT/f'{tag}_detail.csv',index=False,encoding='utf-8-sig')
    stats=df.groupby(['selection','model'])[['mae','gap1','gap3','gap5']].mean()
    stats.to_csv(OUT/f'{tag}_summary.csv',encoding='utf-8-sig')
    primary='designed'
    arm='graph_residual' if tag=='perera_joint' else 'historical_components'
    g=df[df.selection==primary].groupby(['pair','model'])[metric].mean().unstack()
    comparisons=[]
    for baseline in g.columns:
        if baseline==arm:continue
        diff=(g[arm]-g[baseline]).to_numpy()
        bootstrap=np.random.default_rng(20261128).choice(diff,(20000,len(diff)),replace=True).mean(1)
        comparisons.append(dict(arm=arm,baseline=baseline,metric=metric,n_pairs=len(diff),delta=diff.mean(),
                                low=np.quantile(bootstrap,.025),high=np.quantile(bootstrap,.975),
                                better=int(sum(diff<-1e-9)),worse=int(sum(diff>1e-9))))
    pd.DataFrame(comparisons).to_csv(OUT/f'{tag}_paired.csv',index=False,encoding='utf-8-sig')
    print(tag,stats.round(3),pd.DataFrame(comparisons).round(3),sep='\n')

def angello():
    file=ARCH/'Angello/dataset_with_pair_ids.csv'
    raw=pd.read_csv(file)
    cols=['solvent','base','ligand','palladium source','temperature']
    raw['condition']=list(map(tuple,raw[cols].to_numpy()))
    assert raw['yield'].between(0,100).all()
    wide=raw.groupby(['pair_id','condition'])['yield'].mean().unstack()
    coverage=wide.notna().sum(1)
    core=wide.loc[coverage>=13].dropna(axis=1)
    assert core.shape==(11,14)
    assert set(raw.loc[raw.round_id=='Test set','pair_id']).isdisjoint(core.index)
    cover=pd.get_dummies(pd.DataFrame(list(core.columns),columns=cols).astype(str),dtype=float).to_numpy()
    result=[]
    def select(bank,d):
        picked=[]
        G=np.eye(d.shape[1])
        for _ in range(8):
            strength=np.einsum('ij,jk,ik->i',d[bank],np.linalg.inv(G),d[bank])
            strength[np.isin(bank,picked)]=-np.inf
            ix=bank[np.argmax(strength)]
            picked.append(ix)
            G+=np.outer(d[ix],d[ix])
        return np.asarray(picked)
    for i,key in enumerate(core.index):
        y=core.iloc[i].to_numpy()
        history=np.delete(core.to_numpy(),i,axis=0)
        mean,design=fit_basis(history)
        for rep in range(10):
            order=np.random.default_rng(20261127+rep).permutation(14)
            bank=order[:9]
            panel=np.sort(order[9:])
            for strategy,probe in [('random',bank[:8]),('coverage',select(bank,cover)),('designed',select(bank,design))]:
                assert len(probe)==8 and len(panel)==5 and not np.intersect1d(probe,panel).size
                offset=(y[probe]-mean[probe]).mean()
                hist_obs=history[:,probe]
                shift=y[probe].mean()-hist_obs.mean(1)
                neighbor=np.argmin(np.mean((hist_obs+shift[:,None]-y[probe])**2,axis=1))
                modes={'historical_mean':mean,'historical_offset':mean+offset,
                       'historical_neighbor':history[neighbor]+shift[neighbor],
                       'historical_components':mean+correction(design,probe,y,mean)}
                result.extend(score(dict(pair=key,repeat=rep,selection=strategy,probe=' '.join(map(str,probe)),
                                         panel=' '.join(map(str,panel))),y,panel,modes))
    pd.DataFrame({'condition_index':range(len(core.columns)),'condition':core.columns}).to_csv(OUT/'angello_conditions.csv',index=False,encoding='utf-8-sig')
    save(pd.DataFrame(result),'angello_external','gap1')
    (OUT/'angello_protocol.json').write_text(json.dumps(dict(source_sha256=sha256(file.read_bytes()).hexdigest(),
                   n_raw=len(raw),eligible_pairs=len(core),shared_conditions=core.shape[1],condition_fields=cols,
                   excluded_low_support=int((coverage<13).sum()),probes=8,probe_bank=9,evaluation_candidates=5,
                   main_metric='gap1',comparison='Angello cross-dataset evaluation of historical response selection only'),
                   ensure_ascii=False,indent=2),encoding='utf-8')

def perera():
    raw=pd.read_csv(ARCH/'results/categorical_baselines/suzuki_hte_5760_normalized.csv',keep_default_na=False)
    k=pd.read_csv(OUT.parent/'1127_Perera位点贡献验证/paired_predictions.csv.gz',usecols=['row_id','pair_key','original_index']).drop_duplicates().set_index('row_id').sort_index()
    assert np.array_equal(k.original_index,raw.original_index)
    raw['pair']=k.pair_key
    cols=['Ligand_Short_Hand','Reagent_1_Short_Hand','Solvent_Normalized']
    raw['condition']=list(map(tuple,raw[cols].to_numpy()))
    raw['row_id']=raw.index
    ymat=raw.pivot(index='pair',columns='condition',values='yield_pct').sort_index(axis=1)
    ids=raw.pivot(index='pair',columns='condition',values='row_id').reindex(index=ymat.index,columns=ymat.columns)
    assert ymat.shape==(15,384) and ymat.notna().all().all()
    traces=pd.read_csv(OUT.parent/'1127_答辩对照_底物与条件/探测条件与评价候选.csv.gz')
    results=[]
    for i,pair in enumerate(ymat.index):
        pair_ids=ids.iloc[i].to_numpy()
        subs=pair.split('||')
        graph_file=OUT/'pred'/f"pair_{int(subs[0][-2:]):02d}-{int(subs[1][-2:]):02d}_20261128_no_aux.npz"
        f=np.load(graph_file)
        assert set(pair_ids)==set(f['te']) and not np.intersect1d(f['tr'],pair_ids).size
        graph=pd.Series(np.clip(f['pred'],0,1)*100,index=f['te']).loc[pair_ids].to_numpy()
        y=ymat.iloc[i].to_numpy()
        assert np.allclose(pd.Series(f['yield_true']*100,index=f['te']).loc[pair_ids],y,atol=1e-4)
        historical_mean,design=fit_basis(np.delete(ymat.to_numpy(),i,axis=0))
        for row in traces.loc[traces.pair==pair].itertuples():
            probe=np.fromstring(row.probe_ids,sep=' ',dtype=int)
            panel=np.fromstring(row.panel_ids,sep=' ',dtype=int)
            assert not np.intersect1d(probe,panel).size and len(probe)==8 and len(panel)==192
            modes={'graph':graph,'graph_offset':graph+(y[probe]-graph[probe]).mean(),
                   'graph_residual':graph+correction(design,probe,y,graph),
                   'historical_mean':historical_mean,
                   'historical_components':historical_mean+correction(design,probe,y,historical_mean)}
            results.extend(score(dict(pair=pair,repeat=row.repeat,selection=row.sampling),y,panel,modes))
    df=pd.DataFrame(results)
    assert len(df)==2250
    p=df.pivot(index=['pair','repeat','selection'],columns='model',values='gap5')
    assert np.array_equal(p.graph,p.graph_offset)
    save(df,'perera_joint','gap5')
    known_b = ymat.index.str.split('||',regex=False).str[0].value_counts()
    n = df.pair.str.split('||',regex=False).str[0].map(known_b)
    df['history_scope']=np.where(n==1,'new_boryl','known_components')
    strata=df.groupby(['history_scope','selection','model'])[['mae','gap1','gap5']].mean()
    strata.to_csv(OUT/'perera_joint_strata.csv',encoding='utf-8-sig')
    print(strata.loc[(slice(None),'designed',slice(None)),:].round(3))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=['angello','perera'])
    {'angello':angello,'perera':perera}[parser.parse_args().task]()

