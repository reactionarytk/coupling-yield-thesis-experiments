"""Summarize fixed-fold out-of-fold errors, high-yield decisions and paired differences."""

import argparse
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, brier_score_loss, r2_score

from config import PILOT_OUTPUT
from cohort import BANDS, RESULTS, yield_band
from test_role_site_yield import take_top

KEYS = ["old_csv_row_index","fold"]
FRAC = (.05,.10,.20,.30,.50)
METADATA = {"protocol","fold","reaction_id","old_csv_row_index","scaffold","group","y",
            "yield_band","role_status","site_status"}


def metrics(y, pred):
    e = pred-y
    rho = float(spearmanr(y,pred).statistic) if np.ptp(pred) > 0 and np.ptp(y) > 0 else np.nan
    return dict(n=len(y),mae=np.abs(e).mean(),rmse=np.sqrt(np.square(e).mean()),
                bias=e.mean(),r2=r2_score(y,pred),spearman=rho)


def pair_ci(table,a,b,w=None):
    delta = abs(table[a]-table.y)-abs(table[b]-table.y)
    if w is None:
        w = np.ones(len(delta))
    blocks = pd.DataFrame({"group":table.group,"weighted":delta*w,"n":w}).groupby("group")[["weighted","n"]].sum().to_numpy()
    rng = np.random.default_rng(524)
    draw = blocks[rng.integers(len(blocks),size=(3000,len(blocks)))].sum(1)
    return dict(diff=(delta*w).sum()/sum(w), lower=np.quantile(draw[:,0]/draw[:,1],.025),
                upper=np.quantile(draw[:,0]/draw[:,1],.975),n_groups=len(blocks))


def prior():
    split = pd.read_csv(PILOT_OUTPUT/"suzuki_role_split_manifest.csv")
    data = pd.read_csv(PILOT_OUTPUT/"suzuki_role_oof_predictions.csv").merge(split,on=KEYS,validate="one_to_one")
    other = pd.read_csv(PILOT_OUTPUT/"suzuki_fixed_role_baselines.csv").rename(columns={"ridge":"ridge_fixed","xgb":"xgb_fixed"})
    data = data.merge(other[[*KEYS,"ridge_fixed","xgb_fixed","y"]],on=[*KEYS,"y"],validate="one_to_one")
    data = data.assign(group=data.scaffold,yield_band=yield_band(data.y))
    assert len(data)==4627
    out, comparisons = [],[]
    for band, series in data.groupby("yield_band"):
        for family in ("ridge","xgb"):
            cols = ("symmetric","fixed","role","correct_center","wrong_center")
            for col in cols:
                out.append(dict(band=band, model=f"{family}_{col}",**metrics(series.y,series[f"{family}_{col}"])))
            for left,right in (("role","fixed"),("correct_center","wrong_center"),("correct_center","role")):
                a,b = f"{family}_{left}",f"{family}_{right}"
                comparisons.append(dict(band=band,a=a,b=b,**pair_ci(series,a,b)))
    pd.DataFrame(out).to_csv(RESULTS/"prior_oof_by_yield.csv",index=False)
    pd.DataFrame(comparisons).to_csv(RESULTS/"prior_oof_by_yield_paired.csv",index=False)
    fig,ax = plt.subplots(figsize=(6.8,5.4),layout="constrained")
    bins = ax.hexbin(data.y,data.xgb_fixed,gridsize=35,mincnt=1,cmap="viridis",extent=(0,100,0,100),bins="log")
    ax.plot([0,100],[0,100],color="#dd5849",lw=1.5,label="Perfect prediction")
    ax.axvline(80,color="#6c7089",ls="--",label="Observed yield = 80%")
    ax.set(xlabel="Reported yield (%)",ylabel="Out-of-fold prediction (%)",xlim=(0,100),ylim=(0,100),
           title="Suzuki1 | Fixed-role ECFP–XGBoost")
    ax.legend(loc="upper left",frameon=False)
    fig.colorbar(bins,ax=ax,label="Records per bin (log scale)")
    fig.savefig(RESULTS/"prior_xgb_reported_vs_predicted.png",dpi=200)
    plt.close(fig)


def expert_evaluation(table, protocol):
    y = table.y
    yhigh = y>=80
    base = ("plain","weighted","mixed","median")
    conditional = (*base,"high_expert","high_median")
    extra = tuple(k for k in ("candidate_shift","candidate_median") if k in table)
    overall = [dict(protocol=protocol,subset="all",model=k,**metrics(y,table[k])) for k in base]
    detail = [dict(protocol=protocol,subset="reported_ge80",model=k,**metrics(y[yhigh],table.loc[yhigh,k]))
              for k in conditional]
    checks = [dict(protocol=protocol,test="all",a=k,b="plain",**pair_ci(table,k,"plain"))
              for k in ("weighted","mixed")]
    for k in ("high_expert","mixed","weighted"):
        for b in ("plain","high_median"):
            checks.append(dict(protocol=protocol,test="reported_ge80",a=k,b=b,**pair_ci(table[yhigh],k,b)))
    out = []
    for fraction in FRAC:
        common = pd.Series(0.,index=table.index)
        for fold,g in table.groupby("fold"):
            for score in ("p_high","p_logistic","plain","weighted","mixed","score_excess"):
                w = take_top(g[score].to_numpy(),fraction)
                if score=="p_high":
                    common.loc[g.index] = w
                positive = g.y>=80
                out.append(dict(protocol=protocol,fold=fold,budget=fraction,score=score,
                                n_selected=w.sum(),precision=w@positive/w.sum(),recall=w@positive/positive.sum(),
                                enrichment=(w@positive/w.sum())/positive.mean(),ap=average_precision_score(positive,g[score]),
                                precision_ge90=w@(g.y>=90)/w.sum(),
                                mean_y=w@g.y/w.sum(),mean_excess=w@np.maximum(g.y-80,0)/w.sum()))
        for k in (*conditional,*extra):
            e = table[k]-y
            detail.append(dict(protocol=protocol,subset=f"p_high_top_{fraction}",
                               model=k,n=common.sum(),mae=common@abs(e)/common.sum(),
                               rmse=np.sqrt(common@(e**2)/common.sum()),bias=common@e/common.sum()))
            if k!="plain":
                checks.append(dict(protocol=protocol,test=f"p_high_top_{fraction}",a=k,b="plain",
                                   **pair_ci(table,k,"plain",common)))
        if "candidate_shift" in table:
            for a in ("weighted","high_expert","mixed"):
                checks.append(dict(protocol=protocol,test=f"p_high_top_{fraction}",a=a,b="candidate_shift",
                                   **pair_ci(table,a,"candidate_shift",common)))
    for c in ("p_high","p_logistic"):
        overall.append(dict(protocol=protocol,subset="p80_calibration",model=c,n=len(y),
                            brier=brier_score_loss(yhigh,table[c]),bias=table[c].mean()-yhigh.mean()))
    return overall+detail,checks,out


def all_results():
    oof, overall, intervals, high = [],[],[],[]
    target_file = RESULTS/"target_role_oof.csv"
    target = pd.read_csv(target_file) if target_file.exists() else pd.DataFrame()
    for name in ("product_scaffold","boryl_unseen"):
        expert_file = RESULTS/f"experts_{name}.csv"
        enhanced = RESULTS/f"experts_calibrated_{name}.csv"
        if enhanced.exists():
            expert_file = enhanced
        desc_file = RESULTS/f"descriptors_{name}.csv"
        if expert_file.exists():
            table = pd.read_csv(expert_file)
            expert = table
            m,c,h = expert_evaluation(table,name)
            overall.extend(m)
            intervals.extend(c)
            high.extend(h)
            for method in ("plain","weighted","high_expert","low_expert","mixed","median","high_median",
                           "candidate_shift","candidate_median"):
                if method not in table:
                    continue
                short = table[[k for k in table if k in METADATA or k=="p_high"]].copy()
                oof.append(short.assign(model=method,y_pred=table[method],role_status="fixed_role_fallback_if_ambiguous",
                                        site_status="unused"))
            rf_file = RESULTS/f"rf_screen_oof_{name}.csv"
            if rf_file.exists():
                rf = pd.read_csv(rf_file)
                fixed = expert[[*KEYS,"group","scaffold","yield_band"]]
                rf = rf.drop(columns="group").merge(fixed,on=KEYS,validate="one_to_one")
                meta = rf[[k for k in rf if k in METADATA]]
                for method in ("rf_reg","rf_calibrated"):
                    oof.append(meta.assign(model=method,y_pred=rf[method],p_high=rf.rf_p80))
            if not target.empty:
                t = target[target.protocol==name].merge(expert[[*KEYS,"reaction_id","scaffold","yield_band","p_high"]],
                                                      on=["fold","reaction_id"],validate="one_to_one")
                meta = t[[k for k in t if k in METADATA or k=="p_high"]]
                for method in ("fixed","symmetric","learned","correct","wrong"):
                    oof.append(meta.assign(model="target_"+method,y_pred=t[method]))
        if desc_file.exists():
            table = pd.read_csv(desc_file)
            for method in sorted(set(table.columns)-METADATA):
                short = table[[k for k in table if k in METADATA]].copy()
                oof.append(short.assign(model=method,y_pred=table[method]))
                overall.append(dict(protocol=name,subset="all",model=method,**metrics(table.y,table[method])))
            for a,b in (("xgb_fixed_plus_site","xgb_ecfp_fixed"),("xgb_drfp","xgb_ecfp_fixed"),
                        ("ridge_physicochem","ridge_ecfp_learned"),("xgb_physicochem","xgb_ecfp_learned"),
                        ("ridge_gasteiger_site","ridge_gasteiger_wrong"),("xgb_gasteiger_site","xgb_gasteiger_wrong"),
                        ("ridge_gasteiger_site","ridge_physicochem"),("xgb_gasteiger_site","xgb_physicochem")):
                intervals.append(dict(protocol=name,test="all",a=a,b=b,**pair_ci(table,a,b)))
        graph_files = (list(RESULTS.glob(f"graph_{name}_*.csv")) +
                       list(RESULTS.glob(f"graph_long_{name}_*.csv")))
        if graph_files:
            graphs = pd.concat([pd.read_csv(f) for f in graph_files], ignore_index=True)
            graphs.loc[graphs.budget_epochs>18,"model"] += "_long"
            for method,g in graphs.groupby("model"):
                if g.fold.nunique()!=5:
                    continue
                overall.append(dict(protocol=name,subset="all",model="graph_"+method,**metrics(g.y,g.prediction)))
                oof.append(g.rename(columns={"prediction":"y_pred"}).assign(model="graph_"+method))
            wide = graphs.pivot(index=[*KEYS,"group","y"],columns="model",values="prediction").reset_index()
            if desc_file.exists():
                wide = wide.merge(table[[*KEYS,"xgb_ecfp_fixed","xgb_drfp","rf_ecfp_fixed"]],on=KEYS,validate="one_to_one")
            for a,b in (("original","xgb_ecfp_fixed"),("original","xgb_drfp"),("original","gnan"),
                        ("original_long","xgb_ecfp_fixed"),("original_long","xgb_drfp"),
                        ("original_long","rf_ecfp_fixed"),
                        ("original","fixed_role"),("original","symmetric"),("site","wrong_site"),
                        ("site","global_control"),("site","original"),("site","fixed_site")):
                if a in wide and b in wide and wide[a].notna().all() and wide[b].notna().all():
                    intervals.append(dict(protocol=name,test="all",a="graph_"+a,
                                          b=b if b.startswith(("xgb_","rf_")) else "graph_"+b,**pair_ci(wide,a,b)))
    if overall:
        pd.DataFrame(overall).to_csv(RESULTS/"overall_metrics.csv",index=False)
        pd.DataFrame(intervals).to_csv(RESULTS/"paired_bootstrap.csv",index=False)
        pd.DataFrame(high).to_csv(RESULTS/"high_yield_screening.csv",index=False)
        predictions = pd.concat(oof,ignore_index=True)
        assert not predictions.duplicated(["protocol","model","old_csv_row_index"]).any()
        assert predictions.y_pred.between(0,100).all()
        predictions.to_csv(RESULTS/"oof_predictions.csv",index=False)
        records = [dict(protocol=n, model=k, band=ba,**metrics(v.y,v.y_pred))
                   for (n,k,ba),v in predictions.groupby(["protocol","model","yield_band"])]
        pd.DataFrame(records).to_csv(RESULTS/"yield_bin_metrics.csv",index=False)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prior-only",action="store_true")
    args=ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    prior()
    if not args.prior_only:
        all_results()
