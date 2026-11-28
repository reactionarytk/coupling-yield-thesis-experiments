"""Re-score author-published outputs after exact row/split verification.

The public output is a fresh MC-dropout interpretation pass in the author's
run.py. It is not advertised as a new training run or an exact table replay.
"""
from pathlib import Path
import json
import numpy as np,pandas as pd
from feature_experiments import HERE,ROOT,SOURCE,score
SRC=HERE/'literature/gnan';OUT=HERE/'literature/comparison';OUT.mkdir(exist_ok=True)
def main():
    rows=[];preds=[];audit=[]
    old=pd.read_csv(ROOT/'chapter4_role_model_20261009/runs/role_graph_blend_official10_v1/predictions.csv.gz')
    for sid in range(10):
        a=np.load(SRC/f'data/split/dataset_2_{sid}.npz',allow_pickle=False)
        official=pd.read_csv(SOURCE/f'data/random_split_{sid}.tsv',sep='\t',index_col=0)
        out=pd.read_csv(SRC/f'result/output_2_{sid}_4032.csv',header=None)
        yy=a['yld'];rx=a['rxn'];n=len(yy);ncomp=(out.shape[1]-3)//2
        if n!=5760 or out.shape[0]!=n or ncomp!=5:raise RuntimeError('Unexpected GNAN dimensions')
        if not np.allclose(yy,official.y.to_numpy()*100,atol=1e-7):raise RuntimeError('GNAN official split label order mismatch')
        if not np.allclose(out.iloc[:,-1].to_numpy(float),yy,atol=1e-4):raise RuntimeError('GNAN published output label mismatch')
        varying=[j for j in range(rx.shape[1]-1) if len(np.unique(rx[:,j]))>1]
        if not np.array_equal(out.iloc[:,:ncomp].fillna('').astype(str).to_numpy(),rx[:,varying]):raise RuntimeError('GNAN output reactant order mismatch')
        # Full role-partitioned strings reconstruct the same source reaction.
        source_parts=[sorted(t for t in s.split('>>')[0].split('.') if t) for s in official.rxn]
        author_parts=[sorted(t for t in '.'.join(r[:-1]).split('.') if t) for r in rx]
        if source_parts!=author_parts:raise RuntimeError('GNAN structures differ from official source')
        reconstructed=out.iloc[:,ncomp].to_numpy(float)+out.iloc[:,ncomp+1:ncomp+1+ncomp].to_numpy(float).sum(1)
        if not np.allclose(reconstructed,out.iloc[:,-2].to_numpy(float),atol=3e-5):raise RuntimeError('GNAN additive reconstruction mismatch')
        testids=official.index.to_numpy()[4032:];testy=yy[4032:];gp=np.clip(out.iloc[4032:,-2].to_numpy(float),0,100)
        rows.append(dict(split_id=sid,model='GNAN_author_public_output',**score(testy,gp)))
        predframe=pd.DataFrame(dict(split_id=sid,original_index=testids,y_true=testy,GNAN=gp)).set_index('original_index')
        for family in ('role_graph','blend'):
            sub=old[(old.split_id==sid)&(old.family==family)].set_index('original_index').loc[testids]
            if not np.allclose(sub.y_true,testy,atol=1e-4):raise RuntimeError('Local prediction target mismatch')
            pp=sub.y_pred.to_numpy();predframe[family]=pp;rows.append(dict(split_id=sid,model=f'local_historical_{family}',**score(testy,pp)))
        preds.append(predframe.reset_index());audit.append(dict(split=sid,all_5760_labels_matched=True,all_reactant_component_multisets_matched=True,output_role_strings_matched=True,test_rows=1728,max_sum_error=float(np.max(np.abs(reconstructed-out.iloc[:,-2].to_numpy(float))))))
    m=pd.DataFrame(rows);p=pd.concat(preds,ignore_index=True)
    m.to_csv(OUT/'metrics_by_split.csv',index=False);p.to_csv(OUT/'paired_predictions.csv.gz',index=False,compression='gzip')
    summary=m.groupby('model').agg(n_splits=('split_id','size'),mae_mean=('mae','mean'),mae_sd=('mae','std'),rmse_mean=('rmse','mean'),r2_mean=('r2','mean')).reset_index();summary.to_csv(OUT/'metrics_summary.csv',index=False)
    # Repeated test appearances of the same reaction are averaged first. This
    # remains descriptive on a matrix sharing eleven substrates, not an IID CI.
    mapping=pd.read_csv(SOURCE/'results/categorical_baselines/suzuki_hte_5760_normalized.csv').set_index('original_index')
    p['pair']=[str(mapping.loc[i,'Reactant_1_Short_Hand'])+'||'+str(mapping.loc[i,'Reactant_2_Name']) for i in p.original_index]
    effects=[]
    for model in ('role_graph','blend'):
        p['delta']=np.abs(p.y_true-p[model])-np.abs(p.y_true-p.GNAN)
        d=p.groupby(['original_index','pair']).delta.mean().reset_index().groupby('pair').delta.mean().to_numpy()
        rng=np.random.default_rng(20261016);boot=rng.choice(d,size=(10000,len(d)),replace=True).mean(1)
        effects.append(dict(model=model,mae_delta_vs_author_output=float(p.delta.mean()),n_shared_component_pairs=len(d),descriptive_95_low=float(np.quantile(boot,.025)),descriptive_95_high=float(np.quantile(boot,.975)),note='not independent molecules; source public output uses an MC dropout pass different from the authors test-inference summary'))
    pd.DataFrame(effects).to_csv(OUT/'paired_effects.csv',index=False)
    (OUT/'alignment_audit.json').write_text(json.dumps(dict(status='completed',fold_audits=audit,source_type='author published 30-pass MC interpretation CSV, re-scored on official test rows; not a matched-budget retraining',scope='same target, reactions, train/test rows; historical human model-development exposure still applies'),indent=2),encoding='utf-8')
    print(summary.to_string(index=False),flush=True)
if __name__=='__main__':main()
