"""Run inexpensive literature baselines, descriptor controls and yield experts."""

import argparse
from functools import lru_cache
import json

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from cohort import RESULTS, splits, load_rows, yield_band
from test_role_site_yield import OPTIONS, GEN, fingerprint, take_top, vector

PIVOT = 80
ZERO = np.zeros(1024, dtype=np.float32)


@lru_cache(None)
def physicochem(s):
    m = Chem.MolFromSmiles(s)
    return np.array([Descriptors.MolWt(m), Descriptors.MolLogP(m), Descriptors.TPSA(m),
                     Descriptors.NumHDonors(m), Descriptors.NumHAcceptors(m), Descriptors.NumRotatableBonds(m),
                     Descriptors.FractionCSP3(m), rdMolDescriptors.CalcNumAromaticRings(m),
                     Chem.GetFormalCharge(m), m.GetNumHeavyAtoms()], dtype=np.float32)


@lru_cache(None)
def local(s, center):
    m = Chem.MolFromSmiles(s)
    fp = vector(GEN.GetFingerprint(m, fromAtoms=[center]))
    AllChem.ComputeGasteigerCharges(m)
    atoms = list(m.GetAtoms())
    charges = np.array([float(a.GetProp("_GasteigerCharge")) for a in atoms])
    dist = Chem.GetDistanceMatrix(m)[center]
    if not np.isfinite(charges).all():
        return fp, np.zeros(9, dtype=np.float32)
    props = [1, charges[center]]
    for shell in (1, 2):
        values = charges[dist == shell]
        props.extend((len(values), values.mean(), values.std()) if len(values) else (0,0,0))
    props.append(atoms[center].GetTotalValence())
    return fp, np.array(props, dtype=np.float32)


def blocks(rows, fold_roles=None):
    learned, fixed, sym, centers, fixed_centers, physics, charges, other_charges = ([] for _ in range(8))
    wrong_centers = []
    for i, row in enumerate(rows):
        f = row["role_pair"]
        r = fold_roles.get(str(i)) if fold_roles else None
        pair = tuple(r["pair"]) if r else f
        a, b = (vector(fingerprint(s)) for s in f)
        p = vector(fingerprint(row["product"]))
        fixed.append(np.r_[a, b, p])
        sym.append(np.r_[a+b, np.abs(a-b), p])
        learned.append(np.concatenate([*(vector(fingerprint(s)) for s in pair), p]))
        physics.append(np.concatenate([physicochem(s) for s in (*pair, row["product"])]))
        if r and r["site_status"] == "matched_control":
            measured = [local(sm, j) for sm, j in zip(pair, r["correct"])]
            wrong = [local(sm, j) for sm, j in zip(pair, r["wrong"])]
        else:
            measured = wrong = [(ZERO, np.zeros(9))] * 2
        centers.append(np.concatenate([z[0] for z in measured]))
        wrong_centers.append(np.concatenate([z[0] for z in wrong]))
        fixed_centers.append(np.concatenate([measured[pair.index(s)][0] for s in f]))
        charges.append(np.concatenate([z[1] for z in measured]))
        other_charges.append(np.concatenate([z[1] for z in wrong]))
    return [np.asarray(x, dtype=np.float32) for x in
            (fixed, sym, learned, centers, fixed_centers, physics, charges, other_charges, wrong_centers)]


def descriptors(rows, tr, te, block, drfp):
    rf, sym, learned, centers, fixed_centers, physics, charges, other, wrong_centers = block
    indices = np.r_[tr, te]
    encoder = DictVectorizer(dtype=np.float32).fit([rows[i]["cond"] for i in tr])
    c = encoder.transform([rows[i]["cond"] for i in indices])
    fixed = csr_matrix(rf[indices])
    learned = csr_matrix(learned[indices])
    rng = np.random.default_rng(524)
    proj = csr_matrix((rng.choice([-1.,1.], size=learned.shape[1]),
                       (np.arange(learned.shape[1]),rng.integers(2048,size=learned.shape[1]))),
                       shape=(learned.shape[1],2048))
    result = {"ecfp_fixed": (fixed,), "ecfp_symmetric": (csr_matrix(sym[indices]),),
              "ecfp_learned": (learned,), "drfp":(csr_matrix(drfp[indices]),),
              "random_projection":(learned, learned @ proj),
              "fixed_plus_site":(fixed,csr_matrix(fixed_centers[indices])),
              "learned_plus_site":(learned,csr_matrix(centers[indices])),
              "learned_wrong_site":(learned,csr_matrix(wrong_centers[indices]))}
    def scale(a):
        return csr_matrix(StandardScaler().fit(a[tr]).transform(a[indices]))
    result.update(physicochem=(learned,scale(physics)),
                  gasteiger_site=(learned,scale(physics),scale(charges)),
                  gasteiger_wrong=(learned,scale(physics),scale(other)))
    return {k:hstack((*v,c),format="csr",dtype=np.float32) for k,v in result.items()}


def xgb():
    return XGBRegressor(**OPTIONS)


def predict_fit(model, x, y, tr, te, weight=None):
    kwargs = {} if weight is None else {"sample_weight":weight}
    return model.fit(x[tr], y[tr], **kwargs).predict(x[te]).clip(0,100)


def fixed_features(rows, train, test, fixed):
    ids = np.r_[train,test]
    enc = DictVectorizer(dtype=np.float32).fit([rows[i]["cond"] for i in train])
    return hstack((csr_matrix(fixed[ids]), enc.transform([rows[i]["cond"] for i in ids])), format="csr")


def high_experts(rows, y, group, train, test, fixed):
    # Select a sample weight on an inner group holdout, with all candidates selected by the same classifier.
    a, b = next(GroupKFold(4).split(train, groups=group[train]))
    inner, validation = train[a], train[b]
    iv = fixed_features(rows,inner,validation,fixed)
    split = len(inner)
    iv_y = y[np.r_[inner,validation]]
    iv_ix, iv_vx = np.arange(split),np.arange(split,len(iv_y))
    classifier = XGBClassifier(**OPTIONS)
    pval = classifier.fit(iv[:split], y[inner]>=PIVOT).predict_proba(iv[split:])[:,1]
    weights = take_top(pval,.1)
    score = {}
    residual = None
    for up in (1,2,4,8):
        pred = predict_fit(xgb(),iv,iv_y,iv_ix,iv_vx,np.where(y[inner]>=PIVOT,up,1))
        score[up] = float(weights @ abs(pred-y[validation])/weights.sum())
        if up==1:
            residual = (y[validation]-pred)[weights>0]
    shift = float(np.median(residual))
    candidate_median = float(np.median(y[validation][weights>0]))
    choice = min(score,key=score.get)
    x = fixed_features(rows,train,test,fixed)
    n = len(train)
    z = y[np.r_[train,test]]
    tr, te = np.arange(n), np.arange(n,len(z))
    label = y[train]>=PIVOT
    p = XGBClassifier(**OPTIONS).fit(x[:n],label).predict_proba(x[n:])[:,1]
    log = LogisticRegression(C=.1,solver="liblinear",max_iter=500,random_state=524)
    p_log = log.fit(x[:n],label).predict_proba(x[n:])[:,1]
    # The low expert cannot predict observations in the high expert's interval.
    hi = predict_fit(xgb(),x,z,tr[label],te).clip(PIVOT,100)
    lo = predict_fit(xgb(),x,z,tr[~label],te).clip(0,np.nextafter(float(PIVOT),0))
    regular = predict_fit(xgb(),x,z,tr,te)
    weighted = predict_fit(xgb(),x,z,tr,te,np.where(label,choice,1))
    return dict(plain=regular, weighted=weighted, high_expert=hi, low_expert=lo, mixed=p*hi+(1-p)*lo,
                p_high=p, p_logistic=p_log, score_excess=p*(hi-PIVOT), high_weight=choice,
                candidate_shift=(regular+shift).clip(0,100),
                candidate_median=np.full(len(te),candidate_median),
                median=np.full(len(te),np.median(y[train])),
                high_median=np.full(len(te),np.median(y[train][label])))


def prep_drfp(rows):
    from hashlib import blake2b
    from drfp import DrfpEncoder
    # DRFP 0.3.6 intentionally folds 32-bit hashes. Explicitly preserve their bits
    # with NumPy 2, which rejects constructing signed arrays from unsigned Python ints.
    def compatible_hash(shingles):
        values = [int.from_bytes(blake2b(token,digest_size=4).digest(),"big") for token in shingles]
        return np.asarray(values,dtype=np.uint32).view(np.int32)
    DrfpEncoder.hash = staticmethod(compatible_hash)
    return np.asarray(DrfpEncoder.encode([".".join(r["pair"])+">>"+r["product"] for r in rows],
                                        n_folded_length=2048,radius=3,show_progress_bar=False))


def run(rows, mode):
    y = np.array([r["y"] for r in rows])
    fixed = np.stack([np.concatenate([vector(fingerprint(s)) for s in (*r["role_pair"],r["product"])]) for r in rows])
    if mode == "descriptors":
        drfp = prep_drfp(rows)
    for protocol in ("product_scaffold","boryl_unseen"):
        all_folds = []
        for fold, train,test,group in splits(rows,protocol):
            output = RESULTS / f"{mode}_{protocol}_{fold}.csv"
            if output.exists():
                all_folds.append(pd.read_csv(output))
                continue
            selection = {"protocol":protocol,"fold":fold,"reaction_id":[rows[i]["reaction_id"] for i in test],
                         "old_csv_row_index":[rows[i]["index"] for i in test],"scaffold":[rows[i]["scaffold"] for i in test],
                         "group":group[test],"y":y[test],"yield_band":yield_band(y[test])}
            if mode in ("experts","experts_calibrated"):
                estimates = high_experts(rows,y,group,train,test,fixed)
            else:
                location = RESULTS/f"roles_{protocol}_{fold}.json"
                if not location.exists():
                    raise FileNotFoundError(location)
                roles = json.loads(location.read_text(encoding="utf-8"))
                matrices = descriptors(rows,train,test,blocks(rows,roles),drfp)
                n = len(train)
                z = y[np.r_[train,test]]
                tr,te = np.arange(n),np.arange(n,len(z))
                estimates = {}
                for name,x in matrices.items():
                    estimates["xgb_"+name] = predict_fit(xgb(),x,z,tr,te)
                    estimates["ridge_"+name] = predict_fit(Ridge(alpha=20,solver="lsqr"),x,z,tr,te)
                rf = RandomForestRegressor(n_estimators=160,min_samples_leaf=2,max_features=.30,n_jobs=4,random_state=524)
                estimates["rf_ecfp_fixed"] = predict_fit(rf,matrices["ecfp_fixed"],z,tr,te)
                selection.update(role_status=[roles[str(i)]["role_status"] for i in test],
                                 site_status=[roles[str(i)]["site_status"] for i in test])
            result = pd.DataFrame({**selection,**estimates})
            result.to_csv(output,index=False)
            all_folds.append(result)
            print(mode,protocol,fold,len(test),flush=True)
        pd.concat(all_folds,ignore_index=True).to_csv(RESULTS/f"{mode}_{protocol}.csv",index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode",choices=("experts","experts_calibrated","descriptors"))
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    RDLogger.DisableLog("rdApp.*")
    run(load_rows(),args.mode)
