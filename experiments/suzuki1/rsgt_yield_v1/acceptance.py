"""Cross-check private replay receipts, outer coverage, bootstrap controls and fold identities."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from intervals import ranking,ap,ranks,top
def main():
    rng=np.random.default_rng(524)
    y=rng.choice([15.,62.,79.,80.,92.],size=100)
    score=np.arange(len(y))//3
    ids=np.arange(len(y))+7
    weights=rng.multinomial(100,np.full(100,.01),size=50)
    curves=ranking(score,y,ids,weights)
    aps=ap(score,y,weights)
    for j,w in enumerate(weights):
        ix=np.repeat(np.arange(100),w)
        picked=ix[top(score[ix],ids[ix])]
        assert np.allclose(curves[:,j],[len(picked),sum(y[picked]>=80),sum(y[picked])])
        assert np.isclose(aps[j],average_precision_score(y[ix]>=80,score[ix]))
    fold=pd.read_csv('fold_metrics.csv')
    nn=fold[fold.model.isin(['M3','M4'])]
    assert len(nn)==90 and (nn.groupby(['model','seed','protocol']).size()==5).all()
    assert len(fold[fold.model.str.startswith('no')])==60
    logs=pd.read_csv('training_diagnostics.csv')
    assert len(logs)==158 and (logs.epochs==16).all()
    assert np.isfinite(logs.max_gradient_norm).all()
    ref=pd.read_csv('high_yield_metrics.csv')
    for (protocol,model,seed),d in fold.groupby(['protocol','model','seed']):
        q=ref[(ref.protocol==protocol)&(ref.model==model)&(ref.seed==seed)].iloc[0]
        assert len(d)==5 and d.n.sum()==q.n and q.n==(4627 if protocol=='product_scaffold' else 4623)
        assert np.isclose(np.average(d.MAE,weights=d.n),q.MAE)
        assert q.K==d.K.sum() and q.hits==d.hits.sum()
        assert np.isclose(q.fixed_MAE,np.average(d.fixed_MAE,weights=d.fixed_n))
    paired=pd.read_csv('paired_bootstrap.csv')
    assert (paired.draws==3000).all() and np.isfinite(paired[['value','low','high']]).all().all()
    z=paired[(paired.metric=='MAE')&paired.control.str.startswith('no')]
    assert len(z)==12
    df=pd.concat([pd.read_csv(f'restored_{key}.csv') for key in ['seed526','ablate','extra']])
    assert len(df)==188 and df.max_diff.max()<.0001
    assert not df.duplicated(['key','bank','model','seed']).any()
    audit=pd.read_csv('target_replay.csv')
    assert (audit.exact==audit.both_verified).all()
    check=json.loads(Path('leakage_checks.json').read_text())
    check.update(outer_gnn=len(nn),outer_ablation=60,dev_gnn=8,projected_tree=30,
         restored_models=len(df),max_replay_difference=float(df.max_diff.max()),checks_rerank_and_AP=50,
         primary_and_control_intervals=len(paired),all_modules_intervals_include_zero=bool(((z.low<0)&(z.high>0)).all()),
         blind_reconstruction='all active correspondences reproduce with target and two substrates; not a test of proposal recall',
         temperature='mean and std from valid training temperatures',term='fixed epochs; no outer tuning')
    Path('leakage_checks.json').write_text(json.dumps(check,indent=2)+'\n')
    print('PASS',len(df),len(fold),len(paired))
if __name__=='__main__':main()
