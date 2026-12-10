"""Frozen models, backgrounds, matched controls and selection rules for RSIFS 1.1."""
from functools import lru_cache
from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.sparse import vstack
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor, XGBRFRegressor

HERE = Path(__file__).resolve().parent
V10 = HERE.with_name("role_site_feature_selection")
sys.path.insert(0, str(V10))
from chemistry import FIELDS, NAMES, TARGETS, SITE, grouped, sha, stack, type_of
from run import columns, prep, row_plan, perm_index, write_json

CFG = json.loads((HERE / "protocol.json").read_text())
RF_VALIDATION = json.loads((HERE / "rf_validation.json").read_text())
NAMES_Q = tuple(x for x in TARGETS if x != SITE)
ALL = tuple(range(len(NAMES)))
GEOM = "leaving.angle_distribution"
PRODUCT_WIDTH = 1024
BASE_WIDTH = 3072
RULES = {"near": 1, "far": 2}


def seed(*parts):
    return int(np.random.SeedSequence([CFG["seed"], *parts]).generate_state(1)[0])


def regret(y, pred):
    return float(np.mean(np.abs(y - pred)))


def cfg_columns(labels):
    return tuple(sorted({i for x in labels for i in TARGETS[x]}))


def mae_delta(base, ext):
    delta = np.asarray(base) - np.asarray(ext)
    relevant = np.isfinite(delta)
    return (float(delta[relevant].mean()) if relevant.any() else None, int(sum(delta > 0)), int(sum(relevant)))


def passed(summary):
    m, wins, n = summary
    return n == CFG["inner_folds"] and m >= CFG["min_gain_pp"] and wins >= CFG["min_wins"]


def xgb_parameters(trees, depth, rng):
    return {**{k:v for k,v in CFG["xgb"].items() if k not in ("trees","depths","tuning")},
            "n_estimators": trees, "max_depth": depth, "random_state": rng}


def estimator(which, params, rng, inner):
    if which == "ridge":
        return Ridge(**CFG["ridge"])
    if which == "xgb":
        return XGBRegressor(**xgb_parameters(*params, rng))
    kw = CFG["rf"]
    if which == "rf":
        return XGBRFRegressor(n_estimators=kw["trees_inner" if inner else "trees_outer"],
                              random_state=rng, **RF_VALIDATION["estimator"])
    return RandomForestRegressor(n_estimators=kw["trees_inner" if inner else "trees_outer"],
                                 min_samples_leaf=kw["min_samples_leaf"], max_features=kw["max_features"],
                                 n_jobs=1, random_state=rng)


class Inputs:
    def __init__(self, dataset):
        self.data = dataset
        from phase2_inputs import molecule_bits
        compact = np.stack([np.concatenate([molecule_bits(s,size=128) for s in row["role_pair"]])
                            for row in dataset.rows]).astype(np.float32)
        from scipy.sparse import csr_matrix
        self.compact = csr_matrix(compact)

    def background(self, frame, rep, transfer=False):
        raw = frame.base
        conf = raw[:, BASE_WIDTH:]
        product = raw[:, BASE_WIDTH-PRODUCT_WIDTH:BASE_WIDTH]
        full = raw[:, :BASE_WIDTH-PRODUCT_WIDTH] if transfer else raw[:, :BASE_WIDTH]
        blocks = {
            "B0": (full, conf),
            "B1": (full, conf, frame.sites[0], frame.site_masks),
            "A": (product, conf),
            "B": (product, conf, frame.sites[0], frame.site_masks),
            "C": (self.compact[frame.pos], product, conf),
            "D": (full, conf)
        }
        return stack(*blocks[rep])


def local_sides(cols):
    return sorted({i // len(FIELDS) for i in cols if type_of(i) != "global"})


def changed_sites(frame, side, variant):
    atoms = frame.raw_sites[:, side, :, 0]
    moved = (atoms[:, 0] >= 0) & (atoms[:, variant] >= 0) & (atoms[:, 0] != atoms[:, variant])
    if variant == 2:
        moved &= atoms[:, 1] != atoms[:, 2]
    return moved


def match(frame, cols, variant, mode):
    local = local_sides(cols)
    present = np.isfinite(frame.qm[0][:, cols]) & np.isfinite(frame.qm[variant][:, cols])
    if not local:
        return np.zeros(len(frame.y), bool), present
    changed = np.vstack([changed_sites(frame, s, variant) for s in local])
    if mode == "property":
        return changed.all(axis=0) & present.all(axis=1), present
    moved_chemistry = np.zeros(len(frame.y), bool)
    for j, side in enumerate(local):
        positions = [k for k,i in enumerate(cols) if i // len(FIELDS) == side and type_of(i) != "global"]
        present[:, positions] &= changed[j, :, None]
        moved_chemistry |= present[:, positions].any(axis=1)
    return moved_chemistry, present


def candidate_stats(frame, data, cols, rule):
    from rdkit import Chem
    from quantum_descriptors import molecule

    variant = RULES[rule]
    common, _ = match(frame, cols, variant, "property")
    side = cols[0] // len(FIELDS)
    atoms = frame.raw_sites[:, side]
    eligible = np.isfinite(frame.qm[0][:, cols]).all(axis=1)
    changed = changed_sites(frame, side, variant)
    a, b = (frame.qm[k][common][:, cols] for k in (0, variant))
    dif = np.abs(a-b)
    different = np.any(~np.isclose(a,b,atol=1e-7,rtol=1e-5),axis=1)
    env = []
    for j in np.flatnonzero(common):
        s = data.rows[frame.pos[j]]["role_pair"][side]
        c,h = atoms[j,0]
        w,q = atoms[j,variant]
        mol = molecule(s)
        u,v = mol.GetAtomWithIdx(int(c)), mol.GetAtomWithIdx(int(w))
        signature = lambda atom: sorted((n.GetAtomicNum(), str(mol.GetBondBetweenAtoms(atom.GetIdx(),n.GetIdx()).GetBondType()))
                                       for n in atom.GetNeighbors())
        env.append((u.GetAtomicNum()==v.GetAtomicNum(), u.GetIsAromatic()==v.GetIsAromatic(),
                    u.IsInRing()==v.IsInRing(), u.GetDegree()==v.GetDegree(),
                    signature(u)==signature(v), (h>=0)==(q>=0),
                    Chem.GetDistanceMatrix(mol)[int(c),int(w)]))
    values = np.mean(env,axis=0).tolist() if env else [None]*7
    return {"rows":len(frame.y), "correct_numeric_available":int(eligible.sum()),
            "canonical_role_site_changed":int(changed.sum()), "paired":int(common.sum()),
            "coverage":float(common.mean()), "value_changed":int(different.sum()),
            "effective_when_paired":float(different.mean()) if len(different) else None,
            "mean_abs_change_by_column":dif.mean(axis=0).tolist() if len(a) else [],
            "median_abs_change_by_column":np.median(dif,axis=0).tolist() if len(a) else [],
            **dict(zip(("same_element","same_aromaticity","same_ring","same_degree","same_neighbor_environment",
                        "same_handle_availability","mean_topological_distance"),values))}


class Evaluator:
    def __init__(self, inputs, pairs, transfer=False):
        self.pairs = pairs
        self.inputs = inputs
        self.transfer = transfer

    @lru_cache(None)
    def background(self, i, rep):
        return tuple(self.inputs.background(f,rep,self.transfer) for f in self.pairs[i])

    def matrix(self, i, rep, cols, mask_only=False, variant=0, mode=None):
        ft, fv = self.pairs[i]
        base = self.background(i,rep)
        slices = []
        values = []
        for f in (ft,fv):
            if mode:
                include, present = match(f,cols,variant,mode)
                raw = f.qm[variant][:,cols].copy()
                raw[~present] = np.nan
            else:
                include = np.ones(len(f.y),bool)
                raw = f.qm[0][:,cols]
            slices.append(include)
            values.append(raw[include])
        state = prep(values[0]) if cols and slices[0].any() else None
        X = [stack(x[m], *columns(raw,state,mask_only)) if state is not None else x[m]
             for x,m,raw in zip(base,slices,values)]
        return X, slices, state

    def matched_predict(self, i, rep, which, params, cols, variant, mode, rng, inner, extra):
        ft,fv = self.pairs[i]
        matrices = []
        masks = []
        for ver,use_cols in ((0,cols),(variant,cols if extra else ())):
            vals, keep = [], []
            for f in (ft,fv):
                included, present = match(f,cols,variant,mode)
                raw = f.qm[ver][:,cols].copy()
                raw[~present] = np.nan
                keep.append(included)
                vals.append(raw[included])
            if min(sum(m) for m in keep) < CFG["controls"]["min_matched_per_partition"]:
                return None,None,keep
            bs = self.background(i,rep)
            scale = prep(vals[0])
            xs = [stack(x[m],*columns(v,scale)) if use_cols else x[m]
                  for x,m,v in zip(bs,keep,vals)]
            reg = estimator(which,params,rng,inner).fit(xs[0],ft.y[keep[0]])
            matrices.append(reg.predict(xs[1]).clip(0,100))
            masks = keep
        return *matrices,masks

    @lru_cache(None)
    def predict(self, i, rep, which, params, cols, mask_only, rng, inner=True):
        X, slices, state = self.matrix(i,rep,cols,mask_only)
        f,_ = self.pairs[i]
        reg = estimator(which,params,rng,inner).fit(X[0],f.y)
        return reg.predict(X[1]).clip(0,100), state

    def losses(self, rep, which, params, cols, mask_only=False):
        return tuple(regret(fv.y,self.predict(i,rep,which,params,cols,mask_only,seed(i,874))[0])
                     for i,(_,fv) in enumerate(self.pairs))

    def site_losses(self, rep, which, params, cols, variant):
        out, n = [], []
        for i, (_,fv) in enumerate(self.pairs):
            a,b,keep = self.matched_predict(i,rep,which,params,cols,variant,"property",seed(i,874),True,True)
            per_fold = (regret(fv.y[keep[1]],b)-regret(fv.y[keep[1]],a)) if a is not None else np.nan
            out.append(per_fold)
            n.append(int(sum(keep[1])))
        return tuple(out),n


def tune_xgb(ev):
    losses = []
    for rep in ("B0","B1"):
        for i,(ft,fv) in enumerate(ev.pairs):
            for cols in ((),ALL):
                X,_,_ = ev.matrix(i,rep,cols)
                for depth in CFG["xgb"]["depths"]:
                    biggest=max(CFG["xgb"]["trees"])
                    reg=estimator("xgb",(biggest,depth),seed(i,874),True).fit(X[0],ft.y)
                    for trees in CFG["xgb"]["trees"]:
                        p=reg.predict(X[1],iteration_range=(0,trees)).clip(0,100)
                        losses.append({"rep":rep,"inner_fold":i+1,"input":"all" if cols else "base",
                                       "trees":trees,"depth":depth,"mae":regret(fv.y,p)})
    tab = pd.DataFrame(losses).groupby(["trees","depth"]).mae.mean().reset_index()
    v = tab.sort_values(["mae","trees","depth"]).iloc[0]
    return (int(v.trees),int(v.depth)),losses


def rank_rf(ev, reps=("B0",), repeats=5):
    """Rank within the exact fitting partition. Joint row permutation preserves missingness patterns."""
    results=[]
    for rep in reps:
        for i,(ft,fv) in enumerate(ev.pairs):
            X,_,scale = ev.matrix(i,rep,ALL)
            reg=estimator("rf_original",(),seed(i,961),True).fit(X[0],ft.y)
            original=regret(fv.y,reg.predict(X[1]).clip(0,100))
            base=ev.background(i,rep)[1]
            num,miss=columns(fv.qm[0],scale)
            nbase=base.shape[1]
            for j,label in enumerate(NAMES_Q):
                cols=TARGETS[label]
                mask=np.isfinite(fv.qm[0][:,cols])
                strata=row_plan(mask)
                rng=np.random.default_rng(seed(i,j,447))
                matrices=[]
                for _ in range(repeats):
                    order=perm_index(strata,len(fv.y),rng)
                    changed=num.copy();changed[:,cols]=num[np.ix_(order,cols)]
                    matrices.append(stack(base,changed,miss))
                p=reg.predict(vstack(matrices,format="csr")).reshape(repeats,-1).clip(0,100)
                pfi=np.abs(p-fv.y).mean(axis=1)-original
                results.append({"rep":rep,"inner_fold":i+1,"feature":label,"pfi_pp":float(pfi.mean()),
                                "mdi":float(reg.feature_importances_[nbase+np.array(cols)].sum())})
    return results


def reduce_rank(points, n=8):
    df=pd.DataFrame(points)
    by = df.groupby("feature").agg(pfi=("pfi_pp","mean"), mdi=("mdi","mean"),
                                    stable=("pfi_pp",lambda x:sum(x>0)))
    order=by.sort_values(["pfi","stable"],ascending=False,kind="stable")
    candidates=order[(order.pfi>0)&(order.stable>=CFG["min_wins"])].index.to_list()[:n]
    return candidates, order.mdi.to_dict(), order.pfi.to_dict()


def increment(ev, rep, which, params, menu):
    base=ev.losses(rep,which,params,())
    contribution={}
    for name in menu:
        cols=TARGETS[name]
        full=ev.losses(rep,which,params,cols)
        masks=ev.losses(rep,which,params,cols,True)
        gain=mae_delta(base,full)
        net=mae_delta(masks,full)
        reason="pred_eligible" if passed(gain) and passed(net) else (
            "insufficient_predictive_increment" if not passed(gain) else "increment_not_beyond_masks")
        contribution[name]={"reason":reason,"increment":gain,"value_vs_masks":net,"base_fold_mae":list(base),
                            "plus_fold_mae":list(full),"mask_fold_mae":list(masks)}
    return contribution


def menu_for_validator(pfi, ridge):
    ranked=sorted(ridge,key=lambda n:(ridge[n]["reason"]=="pred_eligible",ridge[n]["increment"][0],n),reverse=True)
    b=CFG["feature_budget"]
    top=[n for n in pfi if n!=GEOM][:b["pfi_seats"]]
    omit=[n for n in ranked if n not in top and n!=GEOM][:b["ridge_discovery_seats"]]
    return list(dict.fromkeys([GEOM,*top,*omit]))[:b["xgb_rf_per_background"]]


def greedy(ev,rep,which,params,eligible):
    start=ev.losses(rep,which,params,())
    selected=[]
    trace=[]
    b=CFG["feature_budget"]
    cap=b["forward_rounds"]
    for k in range(cap):
        trials=[]
        for name in eligible:
            inputs=cfg_columns(selected+[name])
            if name in selected or inputs==cfg_columns(selected):
                continue
            new=ev.losses(rep,which,params,inputs)
            s=mae_delta(start,new)
            trials.append((name,s,new))
        viable=[t for t in trials if passed(t[1])]
        step=max(viable,key=lambda z:(z[1][0],z[1][1],z[0]),default=None)
        trace.extend({"move":"add","round":k+1,"feature":n,"gain":g,"accepted":step is not None and n==step[0]}
                     for n,g,_ in trials)
        if step is None:
            break
        selected.append(step[0]); start=step[2]
    for k in range(b["backward_rounds"]):
        trials=[]
        for name in selected:
            new=ev.losses(rep,which,params,cfg_columns([x for x in selected if x!=name]))
            s=mae_delta(start,new)
            tol=CFG["min_gain_pp"]
            if s[0]>=-tol and sum(np.asarray(new)-start<=tol)>=CFG["min_wins"]:
                trials.append((name,s,new))
        step=max(trials,key=lambda z:(z[1][0],z[0]),default=None)
        trace.extend({"move":"remove","round":k+1,"feature":n,"gain":g,"accepted":step is not None and n==step[0]}
                     for n,g,_ in trials)
        if step is None:
            break
        selected.remove(step[0]);start=step[2]
    return selected,trace


def final_select(ev, rep, which, params, pfi, diagnostics):
    b=CFG["feature_budget"]
    viable=[n for n,x in diagnostics.items() if x["reason"]=="pred_eligible"]
    ordered=sorted(viable,key=lambda n:(diagnostics[n]["increment"][0],n),reverse=True)
    seen=ordered[:b["search_menu"]]
    selected,trace=greedy(ev,rep,which,params,seen)
    tested=[]
    for name in list(dict.fromkeys([GEOM,*viable])):
        cols=TARGETS[name]
        if not local_sides(cols):
            continue
        result={}
        for rule,version in RULES.items():
            per_fold,n=ev.site_losses(rep,which,params,cols,version)
            result[rule]={"gain":mae_delta(np.zeros(len(per_fold)),-np.asarray(per_fold)),
                          "matched_inner_records":n,
                          "per_fold_gain":[float(x) if np.isfinite(x) else None for x in per_fold]}
        result["passed_both"]=all(passed(result[r]["gain"]) for r in RULES)
        diagnostics[name]["site"] = result
        tested.append(name)
    selected_site=[n for n in selected if n in tested and diagnostics[n]["site"]["passed_both"]]
    for name, row in diagnostics.items():
        row.update(in_pfi=name in pfi, in_search=name in seen,
                   selection=("retained_pred_and_site" if name in selected_site else "retained_pred_only" if name in selected
                              else row["reason"] if row["reason"]!="pred_eligible" else
                              "search_budget" if name not in seen else "no_additional_gain_in_selected_subset"))
    return selected,selected_site,trace


def top_k(mdi,k):
    order=sorted(NAMES,key=lambda n:(-mdi.get(n,0.),n))
    return order[:k]


def matched_top_k(mdi,chosen):
    cols=cfg_columns(chosen)
    from collections import Counter
    counts=Counter((i//len(FIELDS),type_of(i)) for i in cols)
    order=top_k(mdi,len(NAMES))
    out=[]
    for (side,kind),n in counts.items():
        options=[x for x in order if NAMES.index(x)//len(FIELDS)==side and type_of(NAMES.index(x))==kind]
        out.extend(options[:n])
    return out


def covariate_audit(ev, rep, chosen, part=0):
    _,_,state=ev.matrix(part,rep,cfg_columns(chosen))
    if state is None:
        return {"numeric_median":[],"numeric_scale":[]}
    return {"numeric_median":state[0].tolist(),"numeric_scale":state[1].tolist()}
