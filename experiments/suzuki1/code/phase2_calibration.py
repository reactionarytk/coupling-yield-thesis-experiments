"""Cross-fitted calibration on a fixed candidate set, with an outer holdout."""

import argparse
import json
import time

import numpy as np
import pandas as pd
from rdkit import RDLogger
from scipy.sparse import hstack
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression, QuantileRegressor, Ridge
from sklearn.metrics import average_precision_score, r2_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

from phase2_inputs import (FIELDS, OUTPUT, PROTOCOLS, condition_audit, condition_matrices,
                           double_unseen_audit, folds, inputs, structure_matrix)

BUDGETS = (.05, .10, .20, .30, .50)
TARGET_YIELD = 80
SHRINK = 50


def predictor(name, seed):
    if name == "rf":
        return RandomForestRegressor(n_estimators=100, min_samples_leaf=2, max_features=.30,
                                     n_jobs=3, random_state=seed)
    if name in ("xgb", "xgb_mae"):
        return XGBRegressor(n_estimators=180, max_depth=4, learning_rate=.07, n_jobs=3,
                            random_state=seed,
                            objective="reg:absoluteerror" if name == "xgb_mae" else "reg:squarederror")
    if name == "ridge":
        return Ridge(alpha=20, solver="lsqr")
    raise ValueError(name)


def ranks(score, keys):
    # Fixed pseudo-random tie breaker using a multiplicative permutation of row keys.
    tid = np.asarray(keys, dtype=np.uint64) * np.uint64(11400714819323198485)
    order = np.lexsort((tid, np.asarray(score)))
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return rank, (rank + .5) / len(order)


def candidate_mask(rank, fraction):
    return rank >= len(rank) - max(1, round(len(rank)*fraction))


def join_matrices(rows, fp, train, test, mode):
    if mode == "structure":
        return fp[train], fp[test], None
    tc, vc, unknown = condition_matrices(rows, train, test, typed=mode == "typed")
    return hstack((fp[train], tc), format="csr"), hstack((fp[test], vc), format="csr"), unknown


def fit_predict(rows, fp, y, train, test, name, seed, mode="typed"):
    x, v, unknown = join_matrices(rows, fp, train, test, mode)
    model = predictor(name, seed).fit(x, y[train])
    return np.asarray(model.predict(v), dtype=float).clip(0,100), unknown


def bank_entry(keys, idx, pred, y, group, fold):
    rank, q = ranks(pred, keys[idx])
    return pd.DataFrame(dict(row_index=keys[idx], subfold=fold, observed=y[idx],
                             score=pred, residual=y[idx]-pred, group=group[idx], rank=rank, q=q))


def inner_bank(rows, fp, y, keys, train, group, name, seed, mode):
    parts = []
    first = None
    for fold, (a, b) in enumerate(GroupKFold(4).split(train, groups=group[train]), 1):
        tr, va = train[a], train[b]
        assert set(group[tr]).isdisjoint(group[va])
        pred, _ = fit_predict(rows, fp, y, tr, va, name, seed, mode)
        parts.append(bank_entry(keys, va, pred, y, group, fold))
        if first is None:
            first = tr, va
    out = pd.concat(parts, ignore_index=True)
    assert len(out) == len(train) and out.row_index.is_unique
    return out, first


def calibration(bank, raw, q, fraction):
    chosen = bank.groupby("subfold", sort=False)["rank"].transform(
        lambda x: candidate_mask(x.to_numpy(), fraction)).astype(bool)
    c = bank[chosen]
    u = c[["score"]].to_numpy()
    test_score = np.asarray(raw)[:,None]
    response = c.observed.to_numpy()
    cand_shift = float(c.residual.median())
    output = {
        "candidate_median_y": np.repeat(c.observed.median(), len(raw)),
        "original": raw,
        "global_shift": raw + bank.residual.median(),
        "candidate_shift": raw + cand_shift,
        "linear": LinearRegression().fit(u, response).predict(test_score),
        "quantile": QuantileRegressor(quantile=.5, alpha=0, solver="highs").fit(u, response).predict(test_score),
        "isotonic": IsotonicRegression(out_of_bounds="clip").fit(u.ravel(), response).predict(raw),
    }
    edges = np.linspace(1-fraction, 1, 4)[1:-1]
    bins = np.searchsorted(edges, c.q)
    test_bins = np.searchsorted(edges, q)
    local, contracted, support, offsets = [], [], [], []
    for b in range(3):
        subset = c[bins==b]
        n = int(subset.group.nunique())
        median = float(subset.residual.median()) if n else cand_shift
        weight = n / (n + SHRINK)
        local.append(median)
        contracted.append(weight*median + (1-weight)*cand_shift)
        support.append(n)
        offsets.append(median)
    output["score_bins"] = raw + np.asarray(local)[test_bins]
    output["shrinkage"] = raw + np.asarray(contracted)[test_bins]
    diagnostics = dict(candidate_shift=cand_shift, global_shift=float(bank.residual.median()),
                       calibration_n=len(c), supports=support, local_offsets=offsets)
    return {k: np.asarray(v).clip(0,100) for k,v in output.items()}, diagnostics


def point_metrics(y, prediction):
    error = prediction-y
    return dict(mae=float(abs(error).mean()), rmse=float(np.sqrt(np.square(error).mean())),
                bias=float(error.mean()), over10=float((error>10).mean()),
                spearman=float(spearmanr(y,prediction).statistic) if np.ptp(prediction)>0 else np.nan)


def compare_fold(bank, original, keys, y, group, protocol, fold, name, seed, scope,
                 regimes=None, expert=None):
    rank, q = ranks(original, keys)
    oof, records = [], []
    for fraction in BUDGETS:
        chosen = candidate_mask(rank, fraction)
        choices = (np.unique(regimes) if regimes is not None else [])
        prediction, info = calibration(bank, original[chosen], q[chosen], fraction)
        if expert is not None:
            prediction["high_expert"] = expert[chosen]
        hits = y[chosen]>=TARGET_YIELD
        prevalence = float((y>=TARGET_YIELD).mean())
        item = dict(protocol=protocol,fold=fold,model=name,seed=seed,scope=scope,budget=fraction,
                    n=int(chosen.sum()),pool=len(y),high_fraction=float(hits.mean()),
                    baseline_high_fraction=prevalence,recall=float(hits.sum()/max((y>=TARGET_YIELD).sum(),1)),
                    enrichment=float(hits.mean()/prevalence) if prevalence else np.nan,
                    pr_auc=float(average_precision_score(y>=TARGET_YIELD, original)),mean_y=float(y[chosen].mean()),
                    actual_ge90=float((y[chosen]>=90).mean()), **info)
        for method, pred in prediction.items():
            records.append({**item,"method":method,**point_metrics(y[chosen],pred)})
        oof.append(pd.DataFrame(dict(protocol=protocol, fold=fold, model=name,seed=seed,scope=scope,budget=fraction,
                                     row_index=keys[chosen], group=group[chosen],y=y[chosen],**prediction)))
        for regime in choices:
            masked = chosen & (regimes==regime)
            if masked.any():
                by_regime = regimes[chosen] == regime
                for method, pred in prediction.items():
                    records.append({**item, "scope":scope+"/"+regime,"n":int(masked.sum()),"pool":int((regimes==regime).sum()),
                                    "high_fraction":float((y[masked]>=TARGET_YIELD).mean()),"baseline_high_fraction":np.nan,
                                    "recall":np.nan,"enrichment":np.nan,"pr_auc":np.nan,
                                    "mean_y":float(y[masked].mean()),"actual_ge90":float((y[masked]>=90).mean()),
                                    "method":method,**point_metrics(y[masked],pred[by_regime])})
    return pd.concat(oof,ignore_index=True), records


def paired(table, comparisons):
    out = []
    rng = np.random.default_rng(524)
    fields = ["protocol","model","seed","scope","budget"]
    for keys, t in table.groupby(fields):
        for a,b in comparisons:
            if a not in t or b not in t or t[a].isna().any() or t[b].isna().any():
                continue
            delta = abs(t[a]-t.y)-abs(t[b]-t.y)
            blocks = pd.DataFrame({"g":t.group,"d":delta,"n":1}).groupby("g")[["d","n"]].sum().to_numpy()
            bootstrap = blocks[rng.integers(len(blocks),size=(3000,len(blocks)))].sum(1)
            limits = np.quantile(bootstrap[:,0]/bootstrap[:,1],[.025,.975])
            out.append(dict(zip(fields,keys),a=a,b=b,n=len(t),groups=len(blocks),
                            diff=delta.mean(),lower=limits[0],upper=limits[1]))
    return pd.DataFrame(out)


COMPARISONS = [("candidate_shift","original"),("global_shift","original"),
               ("candidate_shift","global_shift"),("shrinkage","candidate_shift"),
               ("score_bins","candidate_shift"),("linear","candidate_shift"),("quantile","candidate_shift"),
               ("isotonic","candidate_shift"),("high_expert","candidate_shift")]


def run(protocol, models, seed, controls, tag):
    RDLogger.DisableLog("rdApp.*")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = inputs()
    y = np.array([r["y"] for r in rows])
    keys = np.array([r["index"] for r in rows])
    fp = structure_matrix(rows)
    if controls:
        (OUTPUT/"condition_audit.json").write_text(json.dumps(condition_audit(rows),indent=2),encoding="utf-8")
        (OUTPUT/"double_unseen_audit.json").write_text(json.dumps(double_unseen_audit(rows),indent=2),encoding="utf-8")
    outputs, metrics, full = [], [], []
    for fold, train, test, group in folds(rows,protocol):
        start = time.perf_counter()
        for name in models:
            bank, (first_train, first_val) = inner_bank(rows,fp,y,keys,train,group,name,seed,"typed")
            pred,unknown = fit_predict(rows,fp,y,train,test,name,seed,"typed")
            expert, _ = fit_predict(rows,fp,y,train[y[train]>=TARGET_YIELD],test,name,seed,"typed") if name=="xgb" else (None,None)
            if expert is not None:
                expert = expert.clip(TARGET_YIELD,100)
            scopes = [(bank,pred,"crossfit",expert)]
            if controls and name == "rf":
                sensitivity_pred,_ = fit_predict(rows,fp,y,first_train,test,name,seed,"typed")
                base_bank = bank[bank.subfold==1]
                assert len(base_bank)==len(first_val)
                scopes.append((base_bank,sensitivity_pred,"no_refit",None))
            for residuals, score, scope, high_expert in scopes:
                oof,scores = compare_fold(residuals,score,keys[test],y[test],group[test],
                                          protocol,fold,name,seed,scope,expert=high_expert)
                outputs.append(oof)
                metrics.extend(scores)
            full.append(dict(protocol=protocol, fold=fold, model=name, seed=seed, encoding="typed",
                             n=len(test), r2=r2_score(y[test],pred),**point_metrics(y[test],pred),
                             **{f"unseen_{col}":float(t.mean()) for col,t in zip(FIELDS,unknown.T)}))
            if controls:
                original,_ = fit_predict(rows,fp,y,train,test,name,seed,"legacy")
                full.append(dict(protocol=protocol, fold=fold, model=name, seed=seed, encoding="legacy",
                                 n=len(test),r2=r2_score(y[test],original),**point_metrics(y[test],original)))
            print(protocol,fold,name,len(test),round(time.perf_counter()-start,1),"s",flush=True)
        if controls:
            for mode in ("legacy","typed"):
                pred,_ = fit_predict(rows,fp,y,train,test,"ridge",seed,mode)
                full.append(dict(protocol=protocol,fold=fold,model="ridge",seed=seed,encoding=mode,n=len(test),
                                 r2=r2_score(y[test],pred),**point_metrics(y[test],pred)))
    oof = pd.concat(outputs,ignore_index=True)
    stem = f"{protocol}_{seed}" + (f"_{tag}" if tag else "")
    oof.to_csv(OUTPUT/f"candidate_oof_{stem}.csv",index=False)
    pd.DataFrame(metrics).to_csv(OUTPUT/f"candidate_metrics_{stem}.csv",index=False)
    pd.DataFrame(full).to_csv(OUTPUT/f"encoding_metrics_{stem}.csv",index=False)
    paired(oof,COMPARISONS).to_csv(OUTPUT/f"candidate_paired_{stem}.csv",index=False)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("protocol", choices=PROTOCOLS)
    ap.add_argument("--models", nargs="+", choices=("rf","xgb","xgb_mae"), default=["rf","xgb"])
    ap.add_argument("--seed", type=int, default=524)
    ap.add_argument("--no-controls", action="store_true")
    ap.add_argument("--tag", choices=("absolute",))
    args=ap.parse_args()
    run(args.protocol,args.models,args.seed,not args.no_controls,args.tag)
