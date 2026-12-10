"""Minimum Chapter 4 transfer on the original group-disjoint development/cal/test plans."""
import json
import time

import numpy as np

from core import (ALL, BASE_WIDTH, CFG, FIELDS, NAMES, NAMES_Q, Evaluator, cfg_columns,
                  columns, covariate_audit, final_select, increment, prep, rank_rf, reduce_rank,
                  regret, seed, sha, stack, write_json)


def role_predict(data, pair, groups, rep, labels, rng):
    import torch
    from fusion_tabular import fit_role
    ft,fv = pair
    roles = list(range(2))
    raw = np.vstack([ft.qm[0],fv.qm[0]])
    take = cfg_columns(labels)
    fp = np.vstack([f.base[:,:2048].toarray() for f in pair])
    cond = np.vstack([f.base[:,BASE_WIDTH:].toarray() for f in pair])
    local = np.vstack([f.sites[0].toarray() if rep=="B1" else np.zeros((len(f.y),2048),np.float32)
                       for f in pair])
    if rep=="B1":
        cond=np.hstack([cond,np.vstack([f.site_masks for f in pair])])
    numeric=[]
    basis=prep(raw[:len(ft.y),take]) if take else None
    values, miss=columns(raw[:,take],basis) if take else (None,None)
    width=len(FIELDS)
    for side in roles:
        field=np.zeros((len(raw),2*width),dtype=np.float32)
        for j,col in enumerate(take):
            if col//width==side:
                field[:,col%width]=values[:,j]
                field[:,width+col%width]=miss[:,j]
        numeric.append(field)
    config={"fb":fp[:,:1024],"fl":fp[:,1024:],"fcb":local[:,:1024],"fcl":local[:,1024:],
            "qb":numeric[0],"ql":numeric[1],"n_q_features":2*width,"cond":cond}
    return fit_role(data.y,np.r_[ft.pos,fv.pos],len(ft.y),config,
                    [torch.as_tensor(g) for g in groups],65,rng)


def evaluate(task,data,design,out):
    import torch
    torch.set_num_threads(1)
    p,n,dev,cal,test,groups,bank=task
    file=out/f"{p}_{n}.json"
    development_hash=sha(data.ids[dev].tolist())
    if file.exists():
        cached=json.loads(file.read_text())
        assert cached["protocol_sha256"]==sha(CFG) and cached["development_sha256"]==development_hash
        return str(file)
    start=time.perf_counter()
    for a,b in ((dev,cal),(dev,test),(cal,test)):
        assert not np.intersect1d(a,b).size
        assert set(groups[a]).isdisjoint(groups[b])
    for _,a,b in bank:
        assert not np.intersect1d(np.r_[a,b],np.r_[cal,test]).size
        assert np.array_equal(np.sort(np.r_[a,b]),np.sort(dev))
    inner=Evaluator(design,[data.pair(a,b) for _,a,b in bank],transfer=True)
    outer=data.pair(dev,test)
    ft,fv=outer
    evaluate_ev=Evaluator(design,[outer],transfer=True)
    ranked=rank_rf(inner,("B1",))
    candidates,mdi,pfi=reduce_rank(ranked)
    results, selections, diagnostics = [], [], []
    group_ids = [np.unique([data.rows[i]["role_pair"][s] for i in dev],return_inverse=True)[1]
                 for s in (0,1)]
    rng=seed(CFG["outer"].index(p),n,1001)
    for rep in ("B0","B1"):
        diag=increment(inner,rep,"ridge",(),NAMES_Q)
        pred,site,trace=final_select(inner,rep,"ridge",(),candidates,diag)
        arms={"base":[],"all":list(NAMES),"S_pred":pred,"S_site":site}
        selections.append({"background":rep,"selector":"ridge","target_product":False,
                           "development_sha256":development_hash,
                           "S_pred":pred, "S_site":site, "pfi_shortlist":candidates,
                           "selected_evidence":{name:diag[name] for name in pred},
                           "preprocessing":covariate_audit(evaluate_ev,rep,pred),
                           "preprocessing_S_site":covariate_audit(evaluate_ev,rep,site),"search":trace})
        diagnostics.extend({"background":rep,"selector":"ridge","feature":label,"pfi_pp":pfi.get(label),**info}
                           for label,info in diag.items())
        memo = {}
        for arm,labels in arms.items():
            cols=cfg_columns(labels)
            for predictor in ("mlp","rf"):
                key=(predictor,cols)
                fit_started=time.perf_counter()
                if key not in memo:
                    if predictor=="mlp":
                        p_hat,parameters=role_predict(data,outer,group_ids,rep,labels,rng)
                    else:
                        p_hat,_=evaluate_ev.predict(0,rep,"rf_original",(),cols,False,rng,False)
                        parameters=None
                    seconds=time.perf_counter()-fit_started
                    memo[key]=(p_hat,parameters,seconds)
                p_hat,params,seconds=memo[key]
                if not np.isfinite(p_hat).all():
                    raise ValueError("Non-finite transfer predictions")
                results.append({"study":f"transfer/{rep}/{predictor}","arm":arm,"partition":"outer",
                                "ids":fv.ids.tolist(),"prediction":p_hat.tolist(),
                                "metadata":{"rep":rep,"predictor":predictor,"columns":evaluate_ev.background(0,rep)[0].shape[1]+2*len(cols),
                                            "prediction_seconds":seconds,"parameters":params,"features":labels}})
        print(p,n,"transfer",rep,"pred",pred,"site",site,"seconds",round(time.perf_counter()-start),flush=True)
    payload={"kind":"chapter4","protocol":p,"fold":n,"protocol_sha256":sha(CFG),
             "development_sha256":development_hash,"calibration_sha256":sha(data.ids[cal].tolist()),
             "test_sha256":sha(data.ids[test].tolist()),"n_development":len(dev),"n_calibration":len(cal),
             "n_test":len(test),"calibration_used_for_selection_or_fit":False,
             "inner": [{"name":tag,"fit_sha256":sha(data.ids[a].tolist()),"validate_sha256":sha(data.ids[b].tolist()),
                        "n_fit":len(a),"n_validate":len(b)} for tag,a,b in bank],
             "selection":selections,"diagnostics":diagnostics,"rank":ranked,"results":results,
             "row_groups":{str(int(i)):str(g) for i,g in zip(fv.ids,groups[test])},
             "truth":{str(int(k)):float(v) for k,v in zip(fv.ids,fv.y)},
             "seconds":round(time.perf_counter()-start,2)}
    write_json(file,payload)
    return str(file)
