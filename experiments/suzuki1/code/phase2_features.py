"""Paired feature controls, swap robustness and local information comparisons."""

import argparse
from functools import lru_cache

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from scipy.sparse import csr_matrix, hstack, vstack
from sklearn.linear_model import Ridge

from phase2_inputs import (OUTPUT, PROTOCOLS, condition_matrices, folds, inputs, role_records,
                           structure_matrix)
from phase2_calibration import point_metrics
from test_role_site_yield import GEN, fingerprint, vector

MARGIN = .5
REPRESENTATIONS = ("input", "input_augmented", "canonical", "symmetric", "fixed", "learned_fallback", "pure_neutral")
VIEWS = ((1,1024,False),(2,1024,False),(3,1024,False),(2,2048,True))


def append(base, columns):
    return hstack((base,columns),format="csr")


def swapped(matrix):
    n = matrix.shape[1]//3
    return hstack([matrix[:,n:2*n],matrix[:,:n],matrix[:,2*n:]],format="csr")


def regress(train, test, y):
    fitted = Ridge(alpha=20,solver="lsqr").fit(train,y)
    return fitted, fitted.predict(test).clip(0,100)


@lru_cache(None)
def rooted(s, selected):
    return vector(GEN.GetFingerprint(Chem.MolFromSmiles(s),fromAtoms=[selected]))


@lru_cache(None)
def alternative(smiles, correct, first):
    m = Chem.MolFromSmiles(smiles)
    a = m.GetAtomWithIdx(correct)
    d = Chem.GetDistanceMatrix(m)[correct]
    ranks = list(Chem.CanonicalRankAtoms(m,breakTies=False))
    choices = [t.GetIdx() for t in m.GetAtoms() if t.GetAtomicNum()==a.GetAtomicNum()
               and t.GetIsAromatic()==a.GetIsAromatic() and t.IsInRing()==a.IsInRing()
               and d[t.GetIdx()] >= 2 and ranks[t.GetIdx()] not in (ranks[correct], ranks[first])]
    return min(choices,key=lambda i:(abs(a.GetDegree()-m.GetAtomWithIdx(i).GetDegree()),-d[i],i)) if choices else first


def site_blocks(rows, ids, roles):
    zero = np.zeros(2048,dtype=np.float32)
    by_type = [[],[],[]]
    matched, distinct = [],[]
    for i in ids:
        r = roles[i]
        ok = r["site_status"]=="matched_control"
        matched.append(ok)
        if ok:
            indices = [r["pair"].index(s) for s in rows[i]["role_pair"]]
            correct = [r["correct"][p] for p in indices]
            wrong = [r["wrong"][p] for p in indices]
            pair = rows[i]["role_pair"]
            other = [alternative(s,c,w) for s,c,w in zip(pair,correct,wrong)]
            distinct.append(other!=wrong)
            for out, centers in zip(by_type,(correct,wrong,other)):
                out.append(np.concatenate([rooted(s,c) for s,c in zip(pair,centers)]))
        else:
            distinct.append(False)
            for out in by_type:
                out.append(zero)
    return [csr_matrix(np.asarray(part)) for part in by_type],np.asarray(matched),np.asarray(distinct)


def distance_bands(rows, train, test, groups):
    # Estimate cutoffs from train-versus-train comparisons with the query's group removed.
    fp = [tuple(fingerprint(s) for s in r["role_pair"]) for r in rows]
    train_fp = [list(values) for values in zip(*(fp[i] for i in train))]
    g = groups[train]
    def unit(i, restrict):
        a,b = (np.asarray(DataStructs.BulkTanimotoSimilarity(q,t)) for q,t in zip(fp[i],train_fp))
        pair = (a+b)/2
        return float(pair[g!=groups[i]].max()) if restrict else float(pair.max())
    rng = np.random.default_rng(524)
    anchors = rng.choice(train, min(1200,len(train)), replace=False)
    observed = [unit(i,True) for i in anchors]
    cutoffs = np.quantile(observed,[.25,.50,.75])
    similarity = np.array([unit(i,False) for i in test])
    return np.searchsorted(cutoffs,similarity,side="right")+1, similarity, cutoffs


def stats_ci(g, delta):
    data = pd.DataFrame({"group":g,"delta":delta,"n":1})
    sums = data.groupby("group")[["delta","n"]].sum().to_numpy()
    rng = np.random.default_rng(524)
    sample = sums[rng.integers(len(sums),size=(3000,len(sums)))].sum(1)
    low,high = np.quantile(sample[:,0]/sample[:,1],[.025,.975])
    return dict(diff=float(np.mean(delta)),lower=float(low),upper=float(high),groups=len(sums))


def phase(protocol):
    RDLogger.DisableLog("rdApp.*")
    OUTPUT.mkdir(parents=True,exist_ok=True)
    rows = inputs()
    target = np.array([r["y"] for r in rows])
    checks, traces, radii, agreements = [],[],[],[]
    stable = {k:structure_matrix(rows,kind=k) for k in ("input","canonical","symmetric","fixed")}
    fixed_views = {key:structure_matrix(rows,*key) for key in VIEWS}
    for fold,tr,te,groups in folds(rows,protocol):
        tc,vc,_ = condition_matrices(rows,tr,te,typed=True)
        ids = np.r_[tr,te]
        roles = role_records(rows,protocol,fold,tr,te)
        status = np.array([roles[i]["role_status"]=="learned" for i in te])
        disagreements = np.asarray([tuple(roles[i]["pair"])!=rows[i]["role_pair"] for i in te])
        assert not (disagreements & ~status).any()
        agreements.append(dict(protocol=protocol,fold=fold,total=len(te),learned=int(status.sum()),
                               fallback=int((~status).sum()),agreed=int((status & ~disagreements).sum()),
                               disagreed=int(disagreements.sum())))
        preds = {}
        for name in REPRESENTATIONS:
            if name in ("learned_fallback","pure_neutral"):
                m = structure_matrix(rows,kind=name,roles=roles,subset=ids)
                ta, tb = m[:len(tr)],m[len(tr):]
            else:
                m = stable["input" if name=="input_augmented" else name]
                ta,tb = m[tr],m[te]
            x,v = append(ta,tc),append(tb,vc)
            y = target[tr]
            if name=="input_augmented":
                x = vstack([x,append(swapped(ta),tc)],format="csr")
                y = np.tile(y,2)
            fitted,pred = regress(x,v,y)
            preds[name] = pred
            if name in ("input","input_augmented"):
                transformed = fitted.predict(append(swapped(tb),vc)).clip(0,100)
            else:
                # Rebuild rows with reversed input and role inference for the learned representations.
                if name in ("learned_fallback","pure_neutral"):
                    from role_alignment import prepare
                    from cohort import fit, role_output
                    if name=="learned_fallback":
                        model = fit([rows[i]["prepared"] for i in tr],family="Suzuki")
                        reversed_roles = {}
                        for i in te:
                            r = rows[i]
                            if r["prepared"]["status"]=="prepared":
                                lhs,rhs = r["prepared"]["mapped_reaction"].split(">>")
                                prepared = prepare(".".join(lhs.split(".")[::-1])+">>"+rhs)
                                reversed_roles[i] = role_output({**r,"prepared":prepared},model)
                            else:
                                reversed_roles[i] = roles[i]
                    inp = structure_matrix(rows,kind=name,roles=reversed_roles,subset=te)
                    transformed = fitted.predict(append(inp,vc)).clip(0,100)
                else:
                    # These three representations use an unordered canonical pair by construction.
                    transformed = pred
            delta = abs(transformed-pred)
            checks.append(dict(protocol=protocol,fold=fold,representation=name, n=len(te),
                               **point_metrics(target[te],pred),swap_mean=delta.mean(),swap_p95=np.quantile(delta,.95),
                               swap_max=delta.max(),gt_1=(delta>1).mean(),gt_5=(delta>5).mean(),gt_10=(delta>10).mean()))
        traces.append(pd.DataFrame(dict(fold=fold,group=groups[te],y=target[te],accepted=status,
                                        disagreed=disagreements,**preds)))
        site,matched,distinct = site_blocks(rows,ids,roles)
        bands,similarity,cutoffs = distance_bands(rows,tr,te,groups)
        bound = len(tr)
        def store(blocks):
            fit = hstack((tc,*(p for p in blocks[0])),format="csr")
            test = hstack((vc,*(p for p in blocks[1])),format="csr")
            return regress(fit,test,target[tr])[1]
        for radius,size,counts in VIEWS:
            glob = fixed_views[(radius,size,counts)]
            vals = {"global":store(([glob[tr]],[glob[te]])),
                    "site":store(([site[0][:bound]],[site[0][bound:]]))}
            for feat, local in zip(("correct","wrong1","wrong2"),site):
                vals[feat] = store(([glob[tr],local[:bound]],[glob[te],local[bound:]]))
            if (radius,size,counts)==(2,1024,False):
                rng = np.random.default_rng(524)
                mat=csr_matrix((rng.choice([-1.,1.],size=glob.shape[1]),
                                (np.arange(glob.shape[1]),rng.integers(2048,size=glob.shape[1]))),
                               shape=(glob.shape[1],2048))
                vals["random_projection"] = store(([glob[tr],glob[tr]@mat],[glob[te],glob[te]@mat]))
            radii.append(pd.DataFrame(dict(fold=fold, group=groups[te], y=target[te],radius=radius,
                                           size=size,count_fp=counts,band=bands,matching=matched[bound:],
                                           second_distinct=distinct[bound:],**vals)))
        print(protocol,fold,"feature controls",len(te),flush=True)
    reps = pd.concat(traces,ignore_index=True)
    pairs = []
    for name in ("learned_fallback","pure_neutral","symmetric"):
        for cohort, tab in (("all",reps),("common_acceptance",reps[reps.accepted])):
            delta = abs(tab[name]-tab.y)-abs(tab.fixed-tab.y)
            stats=stats_ci(tab.group,delta)
            pairs.append(dict(protocol=protocol,representation=name,cohort=cohort,n=len(tab),
                              margin=MARGIN,exploratory_noninferiority=stats["upper"]<MARGIN,**stats))
    rad = pd.concat(radii,ignore_index=True)
    local = []
    for key, part in rad.groupby(["radius","size","count_fp"]):
        filters = [("all",part),("matched",part[part.matching]),("second_distinct",part[part.second_distinct])]
        filters.extend((f"similarity_q{b}",part[part.band==b]) for b in (1,2,3,4))
        for desc, t in filters:
            for a,b in (("site","global"),("correct","global"),("correct","wrong1"),("correct","wrong2"),
                        ("correct","random_projection")):
                if a not in t or b not in t or t[[a,b]].isna().any().any() or not len(t):
                    continue
                ma,mb = abs(t[a]-t.y),abs(t[b]-t.y)
                local.append(dict(protocol=protocol,radius=key[0],size=key[1],count_fp=key[2],
                                  cohort=desc,n=len(t),a=a,b=b,mae_a=ma.mean(),mae_b=mb.mean(),**stats_ci(t.group,ma-mb)))
    pd.DataFrame(checks).to_csv(OUTPUT/f"representations_{protocol}.csv",index=False)
    pd.DataFrame(agreements).to_csv(OUTPUT/f"role_agreement_{protocol}.csv",index=False)
    pd.DataFrame(pairs).to_csv(OUTPUT/f"role_noninferiority_{protocol}.csv",index=False)
    pd.DataFrame(local).to_csv(OUTPUT/f"feature_redundancy_{protocol}.csv",index=False)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("protocol",choices=PROTOCOLS)
    phase(ap.parse_args().protocol)
