"""Summarize frozen fold outputs without placing individual outcomes in the repository."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core import CFG, NAMES, RF_VALIDATION, RULES, TARGETS, cfg_columns, sha, write_json

P_NAMES=dict(zip(CFG["outer"],("产物骨架","含硼底物未见","离去侧底物未见")))
MODELS={"ridge":"Ridge","xgb":"XGBoost","rf":"RF","mlp":"原角色 MLP"}


def csv(output, rows):
    pd.DataFrame(rows).to_csv(output,index=False,encoding="utf-8-sig",float_format="%.9g")


def collect(parent, name, partial):
    root=parent/name
    files=[root/f"{p}_{i}.json" for p in CFG["outer"] for i in range(1,CFG["outer_folds"]+1)]
    found=[json.loads(f.read_text()) for f in files if f.is_file()]
    if not partial and len(found)!=len(files):
        raise RuntimeError(f"{name} has {len(found)} of {len(files)} completed checkpoints")
    for r in found:
        assert r["protocol_sha256"]==sha(CFG)
        if name=="third":
            assert r["rf_validation_sha256"]==sha(RF_VALIDATION)
    return found


def oof(checkpoints):
    data=[]
    for r in checkpoints:
        data_values=r["results"]
        if r["kind"]=="third_chapter" and r["xgb_choice"]==[48,3]:
            data_values=[*data_values,*[{**a,"study":a["study"].replace("main/","fixed48/")}
                                       for a in data_values if a["study"].startswith("main/") and a["study"].endswith("/xgb")
                                       and a["arm"] in ("base","all","S_pred","S_site")]]
        for x in data_values:
            rec=pd.DataFrame({"row_id":x["ids"],"predicted":x["prediction"]})
            key=rec.row_id.astype(str)
            rec["actual"]=key.map(r["truth"])
            rec["group"]=key.map(r["row_groups"])
            rec["abs_error"]=(rec.predicted-rec.actual).abs()
            rec["study"]=x["study"];rec["arm"]=x["arm"]
            rec["protocol"]=r["protocol"];rec["fold"]=r["fold"]
            rec["seconds"]=x["metadata"]["prediction_seconds"];rec["width"]=x["metadata"]["columns"]
            data.append(rec)
    if not data:
        return pd.DataFrame()
    all_oof=pd.concat(data,ignore_index=True)
    assert all_oof.actual.notna().all() and all_oof.group.notna().all()
    assert not all_oof.duplicated(["protocol","study","arm","row_id"]).any()
    return all_oof


def ci(delta, design):
    data=pd.DataFrame({"v":delta,"g":design})
    g=data.groupby("g").v.agg(["sum","size"]).to_numpy()
    rng=np.random.default_rng(CFG["seed"])
    samples=[]
    for _ in range(CFG["bootstrap_repeats"]//100):
        drawn=g[rng.integers(len(g),size=(100,len(g)))].sum(axis=1)
        samples.extend(drawn[:,0]/drawn[:,1])
    a,b=np.quantile(samples,[.025,.975])
    return {"gain_pp":float(data.v.mean()),"ci_low":float(a),"ci_high":float(b),
            "record_n":len(delta),"groups":len(g),"verdict":"positive" if a>0 else "negative" if b<0 else "includes_zero"}


def comparison(pool, terms, name):
    selected={}
    for x,y in terms:
        item=pool[(pool.study==x)&(pool.arm==y)].set_index(["fold","row_id"])
        selected[(x,y)]=item
    if any(x.empty for x in selected.values()):
        return None
    a=next(iter(selected.values()))
    for x in selected.values():
        if not a.index.symmetric_difference(x.index).empty:
            return None
        assert (a.actual==x.loc[a.index,"actual"]).all() and (a.group==x.loc[a.index,"group"]).all()
    delta=sum(sign*selected[k].loc[a.index,"abs_error"] for k,sign in terms.items())
    by=delta.groupby(level="fold").mean()
    return {"contrast":name,"design":" + ".join(f"{sign:+g} {study}:{arm}"
                          for (study,arm),sign in terms.items()),"n_folds":len(by),
            "positive_folds":int((by>0).sum()),**ci(delta,a.group)}


def contrast_table(frame):
    rows=[]
    for protocol,pool in frame.groupby("protocol",sort=False):
        tested=[]
        def pair(study, left, right, label=None):
            tested.append(comparison(pool,{(study,left):1,(study,right):-1},
                                     label or f"{study}/{left}_minus_{right}"))
        for study in pool.study.unique():
            if study.startswith(("main/","transfer/")):
                for left,right in (("base","all"),("base","S_pred"),("base","S_site"),
                                   ("all","S_pred"),("S_pred","S_site"),("strict_1_0_frozen","S_pred"),
                                   ("top3","S_pred"),("top5","S_pred"),("top_matched","S_pred"),
                                   ("base","angle_only")):
                    pair(study,left,right)
            if study.startswith("structure/"):
                pair(study,"base","all")
                pair(study,"base","selected")
                pair(study,"all","selected")
            if study.startswith(("site/","structure_site/")):
                pair(study,"wrong","correct")
                pair(study,"base","correct")
                pair(study,"base","wrong")
        for rep in ("B0","B1"):
            new=f"main/{rep}/xgb";old=f"fixed48/{rep}/xgb"
            for arm in ("base","all","S_pred"):
                tested.append(comparison(pool,{(old,arm):1,(new,arm):-1},f"budget/{rep}/{arm}"))
            tested.append(comparison(pool,{(new,"base"):1,(new,"all"):-1,(old,"base"):-1,(old,"all"):1},
                                     f"budget/{rep}/interaction_all"))
        for model in ("ridge","xgb","rf"):
            b0,b1=(f"main/{rep}/{model}" for rep in ("B0","B1"))
            tested.append(comparison(pool,{(b0,"base"):1,(b1,"base"):-1},f"background/{model}/rooted_morgan"))
            tested.append(comparison(pool,{(b1,"base"):1,(b1,"angle_only"):-1,(b0,"base"):-1,(b0,"angle_only"):1},
                                     f"background/{model}/angle_synergy_B1"))
        for rep in ("A","B","C"):
            short=f"structure/{rep}/ridge";full="structure/D/ridge"
            for arm in ("all","selected"):
                tested.append(comparison(pool,{(short,"base"):1,(short,arm):-1,(full,"base"):-1,(full,arm):1},
                                         f"redundancy/{rep}_relative_to_D/{arm}_interaction"))
        for rep in ("B0","B1"):
            mlp=f"transfer/{rep}/mlp";rf=f"transfer/{rep}/rf"
            for arm in ("base","all","S_pred","S_site"):
                tested.append(comparison(pool,{(rf,arm):1,(mlp,arm):-1},f"architecture/{rep}/{arm}/RF_minus_MLP"))
            tested.append(comparison(pool,{(mlp,"base"):1,(mlp,"S_pred"):-1,(rf,"base"):-1,(rf,"S_pred"):1},
                                     f"architecture/{rep}/relative_feature_transfer"))
        rows.extend({"protocol":protocol,**x} for x in tested if x is not None)
    return rows


def fold_metrics(df):
    rows=[]
    for keys,x in df.groupby(["protocol","study","arm"],sort=False):
        for label, r in [("all",x),*list(x.groupby("fold",sort=True))]:
            residual=r.predicted-r.actual
            sigma=((r.actual-r.actual.mean())**2).sum()
            widths=r.drop_duplicates("fold").width
            time=r.drop_duplicates("fold").seconds
            rows.append(dict(zip(("protocol","study","arm"),keys),fold=label,n=len(r),fold_n=r.fold.nunique(),
                             mae=float(np.abs(residual).mean()),rmse=float(np.sqrt(np.mean(residual**2))),
                             bias=float(residual.mean()),r2=float(1-(residual**2).sum()/sigma) if sigma>0 else None,
                             width_min=int(widths.min()),width_max=int(widths.max()),
                             fold_fit_seconds_median=float(time.median())))
    return rows


def candidate_summaries(items):
    lines=[];check=[]
    groups={x:frozenset(TARGETS[x]) for x in TARGETS}
    for r in items:
        labels={}
        for d in r["diagnostics"]:
            k=(d["background"],d.get("predictor",d.get("selector")),d["feature"])
            labels[k]=d
            q={**d}
            if "site" in q:
                for rule in RULES:
                    gain,wins,n=q["site"][rule]["gain"]
                    status=("fewer_than_four_valid_inner_folds" if n<4 else
                            "below_minimum_site_gain" if gain<CFG["min_gain_pp"] else
                            "fewer_than_three_positive_inner_folds" if wins<CFG["min_wins"] else "passes")
                    q[f"site_{rule}_decision"]=status
            for key in ("increment","value_vs_masks"):
                summary=q.pop(key,None)
                if summary is not None:
                    q.update({key+"_mean_pp":summary[0],key+"_positive_folds":summary[1],key+"_measured_folds":summary[2]})
            for key in ("site","columns","base_fold_mae","plus_fold_mae","mask_fold_mae"):
                if key in q:
                    q[key]=json.dumps(q[key],ensure_ascii=False)
            lines.append({"stage":r["kind"],"protocol":r["protocol"],"fold":r["fold"],**q})
        for (bg,model,name),q in labels.items():
            if q.get("reason")!="pred_eligible":
                continue
            children=[labels.get((bg,model,NAMES[j]),{}) for j in groups[name]]
            if len(children)>1 and all(c.get("reason") not in (None,"pred_eligible") for c in children):
                check.append({"stage":r["kind"],"protocol":r["protocol"],"fold":r["fold"],"background":bg,
                              "predictor":model,"feature":name,"finding":"joint_only_predictive",
                              "gain":q["increment"][0]})
            if not q.get("in_pfi",False):
                check.append({"stage":r["kind"],"protocol":r["protocol"],"fold":r["fold"],"background":bg,
                              "predictor":model,"feature":name,"finding":"eligible_outside_PFI",
                              "gain":q["increment"][0]})
            if q.get("selection")=="retained_pred_only" and "site" in q and not q["site"]["passed_both"]:
                check.append({"stage":r["kind"],"protocol":r["protocol"],"fold":r["fold"],"background":bg,
                              "predictor":model,"feature":name,"finding":"predictive_but_excluded_by_site_gate",
                              "gain":q["increment"][0]})
    return lines,check


def fold_ref(row):
    return {"protocol":row["protocol"],"fold":row["fold"]}


def feature_order(selection):
    return {**selection, **{f"{arm}_scalar_order":[NAMES[i] for i in cfg_columns(selection[arm])]
                           for arm in ("S_pred","S_site")}}


def perform(parent,out,partial):
    third,transfer=(collect(parent,x,partial) for x in ("third","transfer"))
    if not third and not transfer:
        raise RuntimeError("No completed folds")
    c=third+transfer
    public=out.resolve()
    if parent.resolve().is_relative_to(public):
        raise ValueError("Public output must exclude private data")
    public.mkdir(parents=True,exist_ok=True)
    record_df=oof(c)
    record_df.to_csv(parent/"oof_private.csv.gz",index=False,compression={"method":"gzip","compresslevel":3})
    metrics=fold_metrics(record_df)
    contrasts=contrast_table(record_df)
    candidates,mechanisms=candidate_summaries(c)
    csv(public/"ablation_metrics.csv",metrics)
    csv(public/"paired_bootstrap.csv",contrasts)
    csv(public/"candidate_diagnostics.csv",candidates)
    csv(public/"mechanism_diagnostics.csv",mechanisms)
    csv(public/"xgb_budget_inner.csv",[{**fold_ref(r),**x,"frozen_trees":r["xgb_choice"][0],"frozen_depth":r["xgb_choice"][1]}
                                      for r in third for x in r["xgb_budget"]])
    csv(public/"role_site_perturbation.csv",[{**fold_ref(r),**x} for r in third for x in r["site_stats"]])
    csv(public/"subset_search.csv",[{**fold_ref(r),**x} for r in third for x in r["steps"]])
    csv(public/"inapplicable_tests.csv",[{**fold_ref(r),**x} for r in third for x in r["failures"]])
    csv(public/"fold_fit_cost.csv",[{**fold_ref(r),"stage":r["kind"],"seconds":r["seconds"],
                                   "shared_selected_trees":r.get("xgb_choice",[None,None])[0]}
                                  for r in c])
    write_json(public/"selected_features.json",[{**fold_ref(r),**feature_order(s)} for r in third for s in r["selection"]])
    write_json(public/"chapter4_feature_manifest.json",[{**fold_ref(r),
               **{k:r[k] for k in ("development_sha256","calibration_sha256","test_sha256","n_development",
                                   "n_calibration","n_test","inner","calibration_used_for_selection_or_fit")},
               "selections":[feature_order(s) for s in r["selection"]]} for r in transfer])
    audits={"data":json.loads((parent/("third" if third else "transfer")/"data_audit.json").read_text()),
            "third_rf_execution":RF_VALIDATION,
            "third_folds":[{**fold_ref(r),"split":r["split"],"rank_source":r["rank_source"]} for r in third],
            "transfer_folds":[{**fold_ref(r),"development_sha256":r["development_sha256"],
                               "calibration_sha256":r["calibration_sha256"],"test_sha256":r["test_sha256"],
                               "calibration_used":r["calibration_used_for_selection_or_fit"]} for r in transfer],
            "prediction_rows":len(record_df),"status":"partial" if partial else "complete"}
    write_json(public/"audit.json",audits)
    from write_report import render
    render(public,third,transfer,pd.DataFrame(metrics),pd.DataFrame(contrasts),pd.DataFrame(mechanisms),audits)
    print("Verified summary:",len(third),"Chapter 3 folds;",len(transfer),"Chapter 4 folds;",
          len(record_df),"protected predictions",flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--private",type=Path,required=True)
    parser.add_argument("--public",type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument("--partial",action="store_true")
    args=parser.parse_args()
    perform(args.private,args.public,args.partial)
