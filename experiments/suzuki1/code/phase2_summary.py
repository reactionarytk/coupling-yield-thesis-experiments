"""Prepare release-ready aggregate tables from the local follow-up folds."""

import json

import numpy as np
import pandas as pd

from config import FOLLOWUP_OUTPUT
from phase2_features import stats_ci
from phase2_inputs import OUTPUT, ROLE_ARCHIVE


def weighted(t, metric, weight="n"):
    rows=t[t[metric].notna()]
    return float(np.average(rows[metric],weights=rows[weight])) if len(rows) else np.nan


def candidates(files):
    table=pd.concat([pd.read_csv(p,encoding="utf-8-sig") for p in files],ignore_index=True)
    summary=[]
    keys=["protocol","model","seed","scope","budget","method"]
    for key,t in table.groupby(keys,sort=True):
        assert not t.fold.duplicated().any(), key
        counts = [json.loads(x) for x in t.supports]
        summary.append(dict(zip(keys,key),folds=len(t),n=int(t.n.sum()),pool=int(t.pool.sum()),
                            high_fraction=weighted(t,"high_fraction"),
                            baseline_high_fraction=weighted(t,"baseline_high_fraction","pool"),
                            recall=t.recall.mean(),enrichment=t.enrichment.mean(),pr_auc=t.pr_auc.mean(),
                            actual_ge90=weighted(t,"actual_ge90"),mean_y=weighted(t,"mean_y"),
                            mae=weighted(t,"mae"),rmse=float(np.sqrt(np.average(t.rmse**2,weights=t.n))),
                            bias=weighted(t,"bias"),over10=weighted(t,"over10"),spearman=t.spearman.mean(),
                            shift_candidate=t.candidate_shift.mean(), shift_global=t.global_shift.mean(),
                            min_score_bin_group_support=min(min(x) for x in counts)))
    return pd.DataFrame(summary)


def graph_budget():
    old = sorted(ROLE_ARCHIVE.glob("graph_long_product_scaffold_original_*.csv"))
    new = sorted(FOLLOWUP_OUTPUT.glob("graph_long_product_scaffold_original_*.csv"))
    if len(old)!=5 or len(new)!=5 or old==new:
        return
    a=pd.concat(map(pd.read_csv,old),ignore_index=True)
    b=pd.concat(map(pd.read_csv,new),ignore_index=True)
    assert a.budget_epochs.eq(36).all() and b.budget_epochs.eq(72).all()
    stats=[]
    for key,t in [(36,a),(72,b)]:
        for fold,g in t.groupby("fold"):
            stats.append(dict(budget=key,fold=fold,n=len(g),chosen_epoch=g.selected_epoch.iloc[0],
                              mae=abs(g.prediction-g.y).mean()))
    pd.DataFrame(stats).to_csv(OUTPUT/"graph_budget_by_fold.csv",index=False)
    m=a.merge(b,on=["fold","old_csv_row_index","y","scaffold"],suffixes=("_36","_72"),validate="one_to_one")
    assert (len(m)==len(a)==len(b)==4627)
    e1,e2=abs(m.prediction_36-m.y),abs(m.prediction_72-m.y)
    result=dict(n=len(m),mae_36=e1.mean(),mae_72=e2.mean(),**stats_ci(m.scaffold,e2-e1))
    (OUTPUT/"graph_budget_comparison.json").write_text(json.dumps(result,indent=2),encoding="utf-8")


def run():
    candidate_files=sorted(OUTPUT.glob("candidate_metrics_*.csv"))
    if candidate_files:
        candidates(candidate_files).to_csv(OUTPUT/"candidate_summary.csv",index=False)
        pd.concat([pd.read_csv(p) for p in sorted(OUTPUT.glob("candidate_paired_*.csv"))],
                  ignore_index=True).to_csv(OUTPUT/"candidate_paired.csv",index=False)
    encoding_files=sorted(OUTPUT.glob("encoding_metrics_*.csv"))
    if encoding_files:
        table=pd.concat([pd.read_csv(p) for p in encoding_files],ignore_index=True)
        rows=[]
        for keys,t in table.groupby(["protocol","model","seed","encoding"]):
            assert not t.fold.duplicated().any(),keys
            rows.append(dict(protocol=keys[0],model=keys[1],seed=keys[2],encoding=keys[3],
                             n=int(t.n.sum()),mae=weighted(t,"mae"),bias=weighted(t,"bias"),
                             rmse=float(np.sqrt(np.average(t.rmse**2,weights=t.n))),
                             unseen_reagent=weighted(t,"unseen_Reagent"),
                             unseen_catalyst=weighted(t,"unseen_CatalystSMILES"),
                             unseen_solvent=weighted(t,"unseen_SolventSMILES"),
                             r2_fold_mean=t.r2.mean()))
        pd.DataFrame(rows).to_csv(OUTPUT/"encoding_summary.csv",index=False)
    if (OUTPUT/"external_candidates.csv").exists():
        candidates([OUTPUT/"external_candidates.csv"]).to_csv(OUTPUT/"external_summary.csv",index=False)
    graph_budget()


if __name__=="__main__":
    run()
