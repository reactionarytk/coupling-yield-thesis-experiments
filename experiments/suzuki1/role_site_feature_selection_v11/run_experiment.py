"""Run private fold checkpoints for the third-chapter RSIFS 1.1 experiments."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import pandas as pd

from core import (ALL, CFG, GEOM, NAMES, NAMES_Q, RF_VALIDATION, RULES, SITE, TARGETS, V10, Evaluator,
                  Inputs, candidate_stats, cfg_columns, covariate_audit, final_select, greedy,
                  grouped, increment, local_sides, matched_top_k, menu_for_validator, rank_rf,
                  reduce_rank, seed, sha, top_k, tune_xgb, write_json)
from chemistry import Chemistry

DATA = None
DESIGN = None
PATH = None
LEGACY = None
USE_ARCHIVE_RANK = False


def split_record(tr, te, g):
    return {"train_sha256":sha(DATA.ids[tr].tolist()),"test_sha256":sha(DATA.ids[te].tolist()),
            "split_sha256":sha([DATA.ids[tr].tolist(),DATA.ids[te].tolist(),g[tr].tolist(),g[te].tolist()]),
            "n_train":len(tr),"n_test":len(te),"group_overlap":len(set(g[tr]) & set(g[te]))}


def inner_role_pairs(fit, groups):
    return [DATA.pair(tr,te) for tr,te in grouped(fit,groups,CFG["inner_folds"])]


def original_data():
    checks=json.loads((V10/"leakage_checks.json").read_text())
    previous=checks["data"]
    matching=all(DATA.audit[key]==previous[key] for key in
                 ("input_sha256","cache_sha256","record_id_sha256","scaffold_split_sha256"))
    archive=pd.read_csv(V10/"feature_importance.csv")
    needed=["protocol","fold","feature","inner_fold","pfi_pp","mdi"]
    archive=archive.loc[(archive.method=="row") & (archive.feature!=SITE),needed]
    if archive.isna().any().any():
        raise ValueError("Archived ranking has missing values in a required column")
    json.dumps(archive.to_dict("records"),allow_nan=False)
    selections=json.loads((V10/"selected_features.json").read_text())
    return matching,archive,selections,checks["split_details"]


def advance(trial, output, truth, pred, mask, tag, index, meta=None):
    target = "outer" if index==0 else "development"
    result=np.asarray(pred)
    if len(result)!=int(mask.sum()) or not np.isfinite(result).all():
        raise ValueError("Prediction length or finite values mismatch")
    output.append({"study":trial,"arm":tag,"partition":target,"metadata":meta or {},
                   "ids":truth.ids[mask].tolist(),"prediction":result.tolist()})


def ordinary_predictions(ev, arms, rep, which, params, rng, output, name):
    ft,fv=ev.pairs[0]
    all_rows=np.ones(len(fv.y),bool)
    for arm,labels in arms.items():
        start=time.perf_counter()
        cols=cfg_columns(labels)
        p,_=ev.predict(0,rep,which,params,cols,False,rng,False)
        advance(name,output,fv,p,all_rows,arm,0,{"columns":ev.background(0,rep)[0].shape[1]+2*len(cols),
                                               "predictor":which,"rep":rep,"input_features":list(labels),
                                               "prediction_seconds":round(time.perf_counter()-start,4)})


def paired_predictions(ev, rep, which, params, cols, rule, mode, key, rng, output):
    _,fv=ev.pairs[0]
    start=time.perf_counter()
    a,b,keep=ev.matched_predict(0,rep,which,params,cols,RULES[rule],mode,rng,False,True)
    if a is None:
        return {"study":key,"rule":rule,"train_valid_counts":[int(x.sum()) for x in keep],
                "status":"insufficient_same_role_matched_rows"}
    _,base,_=ev.matched_predict(0,rep,which,params,cols,RULES[rule],mode,rng,False,False)
    timing=(time.perf_counter()-start)/3
    for tag,z,dimension in (("correct",a,2*len(cols)),("wrong",b,2*len(cols)),("base",base,0)):
        advance(key,output,fv,z,keep[1],tag,0,{"columns":ev.background(0,rep)[0].shape[1]+dimension,
                                             "prediction_seconds":round(timing,4),"rep":rep,"predictor":which,
                                             "rule":rule,"sample_count":int(keep[1].sum())})
    return None


def main_fold(task):
    p,fold,tr,te,g=task
    file=PATH/f"{p}_{fold}.json"
    if file.exists():
        check=json.loads(file.read_text())
        assert check["protocol_sha256"]==sha(CFG) and check["split"]["split_sha256"]==split_record(tr,te,g)["split_sha256"]
        assert check["rf_validation_sha256"]==sha(RF_VALIDATION)
        return str(file)
    start=time.perf_counter()
    outer=DATA.pair(tr,te)
    inner=Evaluator(DESIGN,inner_role_pairs(tr,g))
    heldout=Evaluator(DESIGN,[outer])
    _,fv=outer
    split=split_record(tr,te,g)
    assert split["group_overlap"]==0
    use, archive, old_lists, old_splits=LEGACY
    old=next(x for x in old_splits if x["protocol"]==p and x["fold"]==fold)
    if use and old["split_sha256"]==split["split_sha256"]:
        matching=archive[(archive.protocol==p)&(archive.fold==fold)].to_dict("records")
        from_archive=True
    else:
        matching=rank_rf(inner,("B1",))
        from_archive=False
    shortlist,mdi,pfi=reduce_rank(matching)
    json.dumps(matching,allow_nan=False)
    optimum,budget=tune_xgb(inner)
    print(p,fold,"XGB budget",optimum,"rank source", "verified_archive" if from_archive else "refit",
          "elapsed",round(time.perf_counter()-start),flush=True)
    outputs, accounting, geometry, compact, inapplicable = [],[],[],[],[]
    selected_info={}
    rng=seed(CFG["outer"].index(p),fold,822)
    for rep in ("B0","B1"):
        background_path=PATH/"partial_backgrounds"/f"{p}_{fold}_{rep}.json"
        signature=sha([sha(CFG),sha(RF_VALIDATION),split["split_sha256"],list(optimum),shortlist])
        if background_path.is_file():
            past=json.loads(background_path.read_text())
            assert past["signature"]==signature
            for values,key in ((outputs,"results"),(accounting,"diagnostics"),(compact,"search"),(inapplicable,"failures")):
                values.extend(past[key])
            selected_info.update({(rep,q["predictor"]):q for q in past["selection"]})
            continue
        offset={"results":len(outputs),"diagnostics":len(accounting),"search":len(compact),"failures":len(inapplicable)}
        primary=increment(inner,rep,"ridge",(),NAMES_Q)
        probed=menu_for_validator(shortlist,primary)
        print(p,fold,rep,"Ridge diagnostic finished",round(time.perf_counter()-start),flush=True)
        for model,params in (("ridge",()),("xgb",optimum),("rf",())):
            current=primary if model=="ridge" else increment(inner,rep,model,params,probed)
            selected,site,trace=final_select(inner,rep,model,params,shortlist,current)
            arms={"base":[],"all":list(NAMES),"top3":top_k(mdi,3),"top5":top_k(mdi,5),
                  "top_matched":matched_top_k(mdi,selected),"S_pred":selected,"S_site":site}
            previous=next((x for x in old_lists if x["protocol"]==p and x["fold"]==fold and
                           x["predictor"]==model),None)
            if previous is not None and from_archive:
                prev=previous["final"]
                old_rep="B1" if SITE in prev else rep
                ordinary_predictions(heldout,{"strict_1_0_frozen":[n for n in prev if n!=SITE]},old_rep,
                                     model,params,rng,outputs,f"main/{rep}/{model}")
            ordinary_predictions(heldout,arms,rep,model,params,rng,outputs,f"main/{rep}/{model}")
            geom_arms={"angle_only":[GEOM]}
            ordinary_predictions(heldout,geom_arms,rep,model,params,rng,outputs,f"main/{rep}/{model}")
            if model=="xgb" and tuple(params)!=(48,3):
                ordinary_predictions(heldout,{k:arms[k] for k in ("base","all","S_pred","S_site")},rep,model,(48,3),
                                     rng,outputs,f"fixed48/{rep}/{model}")
            for label,columns in (("angle_only",TARGETS[GEOM]),("S_site",cfg_columns(site))):
                if not local_sides(columns):
                    continue
                for rule in RULES:
                    miss=paired_predictions(heldout,rep,model,params,columns,rule,"property",
                                            f"site/{rep}/{model}/{label}/{rule}",rng,outputs)
                    if miss:
                        inapplicable.append(miss)
            record={**split,"predictor":model,"background":rep,"xgb_budget":list(params),"S_pred":selected,
                   "S_site":site,"preprocessing":covariate_audit(heldout,rep,selected),
                   "preprocessing_S_site":covariate_audit(heldout,rep,site),
                   "B0_B1_link":"Requires original background in all future uses",
                   "evidence":{feat:current[feat] for feat in selected}}
            selected_info[(rep,model)]=record
            for label in NAMES_Q:
                raw=current.get(label,{"selection":"outside_validator_diagnostic_budget","in_pfi":label in shortlist})
                values=TARGETS[label]
                quality={"columns":[NAMES[i] for i in values],
                         "pfi_pp":pfi.get(label),"outer_training_observed_fraction":float(np.isfinite(outer[0].qm[0][:,values]).all(axis=1).mean())}
                accounting.append({"background":rep,"predictor":model,"feature":label,**quality,**raw})
            compact.extend({"background":rep,"predictor":model,**x} for x in trace)
            print(p,fold,rep,model,"pred",selected,"site",site,"elapsed",round(time.perf_counter()-start),flush=True)
        background_path.parent.mkdir(exist_ok=True)
        blocks={"results":outputs,"diagnostics":accounting,"search":compact,"failures":inapplicable}
        write_json(background_path,{"signature":signature,**{k:v[offset[k]:] for k,v in blocks.items()},
                                    "selection":[v for (r,_),v in selected_info.items() if r==rep]})
    for rep in ("A","B","C","D"):
        if rep=="D":
            selected=selected_info[("B0","ridge")]["S_pred"]
        else:
            items=list(dict.fromkeys([GEOM,*shortlist]))[:CFG["feature_budget"]["compact_singleton_pool"]]
            diag=increment(inner,rep,"ridge",(),items)
            selected,_trace=greedy(inner,rep,"ridge",(),[n for n,q in diag.items() if q["reason"]=="pred_eligible"])
            compact.extend({"background":rep,"predictor":"ridge",**e} for e in _trace)
            for k,v in diag.items():
                accounting.append({"background":rep,"predictor":"ridge","feature":k,"in_pfi":k in shortlist,**v})
        ordinary_predictions(heldout,{"base":[],"all":list(NAMES),"selected":selected},rep,"ridge",(),rng,outputs,
                             f"structure/{rep}/ridge")
        for arm,cols in (("all",ALL),("selected",cfg_columns(selected))):
            if not local_sides(cols):
                inapplicable.append({"study":f"structure_site/{rep}/{arm}","status":"no_local_numeric_selected"})
                continue
            miss=paired_predictions(heldout,rep,"ridge",(),cols,"near","any_local",f"structure_site/{rep}/{arm}",
                                    rng,outputs)
            if miss:
                inapplicable.append(miss)
    for label in NAMES_Q:
        cols=TARGETS[label]
        if not local_sides(cols):
            continue
        for rule in RULES:
            geometry.append({"feature":label,"role": label.split(".")[0],"rule":rule,
                             "columns":[NAMES[i] for i in cols],**candidate_stats(fv,DATA,cols,rule)})
    groups={str(int(i)):str(k) for i,k in zip(fv.ids,g[te])}
    payload={"kind":"third_chapter","protocol":p,"fold":fold,"protocol_sha256":sha(CFG),
             "rf_validation_sha256":sha(RF_VALIDATION),
             "split":split,"rank_source":"verified_archive" if from_archive else "fresh",
             "xgb_budget":budget,"xgb_choice":optimum,"rank":matching,"pfi_shortlist":shortlist,
             "selection":list(selected_info.values()),"diagnostics":accounting,"steps":compact,"site_stats":geometry,
             "results":outputs,"failures":inapplicable,"row_groups":groups,
             "truth":{str(int(k)):float(v) for k,v in zip(fv.ids,fv.y)},"seconds":round(time.perf_counter()-start,2)}
    write_json(file,payload)
    return str(file)


def transfer_fold(task):
    from transfer import evaluate
    return evaluate(task,DATA,DESIGN,PATH)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--workspace",type=Path,required=True)
    parser.add_argument("--private",type=Path,required=True)
    parser.add_argument("--stage",choices=["third","transfer"],default="third")
    parser.add_argument("--workers",type=int,default=7)
    parser.add_argument("--limit",type=int)
    args=parser.parse_args()
    global DATA,DESIGN,PATH,LEGACY
    repo=Path(__file__).resolve().parents[3]
    PATH=args.private.resolve()/args.stage
    if PATH.is_relative_to(repo):
        parser.error("Private checkpoints must remain outside the repository")
    PATH.mkdir(parents=True,exist_ok=True)
    DATA=Chemistry(repo,args.workspace.resolve())
    DESIGN=Inputs(DATA)
    LEGACY=original_data()
    p=PATH/"data_audit.json"
    meta={**DATA.audit,"matches_rsifs_1_0":LEGACY[0],"frozen_protocol_sha256":sha(CFG)}
    if args.stage=="third":
        meta["rf_validation_sha256"]=sha(RF_VALIDATION)
    if p.exists() and json.loads(p.read_text())!=meta:
        parser.error("These fold checkpoints belong to another run")
    if not p.exists():
        write_json(p,meta)
    print("Validated cohort",len(DATA.y),"legacy archive exact match",LEGACY[0],flush=True)
    if args.stage=="third":
        from phase2_inputs import folds
        tasks=[(p,i,tr,te,g) for p in CFG["outer"] for i,tr,te,g in folds(DATA.rows,p)]
        target=main_fold
    else:
        from fusion_splits import fold_plan
        tasks=[(p,i,dev,cal,te,g,bank) for p in CFG["outer"] for i,dev,cal,te,g,bank in fold_plan(DATA.rows,p)]
        target=transfer_fold
    if args.limit is not None:
        tasks=tasks[:args.limit]
    if args.workers==1:
        for done in map(target,tasks):
            print("Saved",done,flush=True)
    else:
        with ProcessPoolExecutor(args.workers,mp_context=mp.get_context("fork")) as pool:
            pending={pool.submit(target,t):t[:2] for t in tasks}
            for future in as_completed(pending):
                try:
                    done=future.result()
                except Exception as exc:
                    print("Checkpoint error",pending[future],repr(exc),flush=True)
                    for f in pending:
                        f.cancel()
                    raise
                print("Saved",done,flush=True)


if __name__=="__main__":
    main()
