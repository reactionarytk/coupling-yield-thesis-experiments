"""Group-held-out tests of role, site, prediction risk and high-yield screening."""

import csv
import hashlib
import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, mean_absolute_error
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier, XGBRegressor

from config import INPUT, PILOT_OUTPUT, ROLE_CODE

OUT = PILOT_OUTPUT
sys.path.insert(0, str(ROLE_CODE))
from role_alignment import apply, fit, prepare

RAW = INPUT / "suzuki1.csv"
CACHE = INPUT / "source_cache.jsonl"
Y = "Yield (numerical)"
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=True)
THRESHOLD = 80
COVERAGES = (0.50, 0.60, 0.70, 0.80, 0.90, 1.0)
ZERO = np.zeros(1024, dtype=np.float32)
OPTIONS = dict(n_estimators=180, max_depth=4, learning_rate=.07, n_jobs=4, random_state=524)


@lru_cache(None)
def canonical(text):
    mol = Chem.MolFromSmiles(text)
    if mol is None or mol.GetNumAtoms() == 0:
        return ""
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol)


@lru_cache(None)
def fingerprint(text):
    return GEN.GetFingerprint(Chem.MolFromSmiles(text))


def vector(bits):
    array = np.empty(1024, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(bits, array)
    return array.astype(np.float32)


def condition(row):
    result = {}
    for field in ("Reagent", "CatalystSMILES", "SolventSMILES", "Temperature"):
        value = row[field].lower().strip()
        tokens = [item.strip() for item in value.split(";") if item.strip()]
        for token in tokens or ["<missing>"]:
            result[f"{field}={token}"] = 1
    return result


def load_cohort():
    with RAW.open(encoding="utf-8-sig", newline="") as handle:
        raw = list(csv.DictReader(handle))
    with CACHE.open(encoding="utf-8") as handle:
        archive = {row["index"]: row for row in map(json.loads, handle)}
    records, seen = [], set()
    for index, row in enumerate(raw, start=1):
        pair = tuple(canonical(row[key]) for key in ("Reactant1", "Reactant2"))
        product = canonical(row["Product1"])
        if not all(pair) or not product:
            continue
        y, cond = float(row[Y]), condition(row)
        pair_key = tuple(sorted(pair))
        key = (pair_key, product, tuple(sorted(cond)), y)
        if key in seen:
            continue
        seen.add(key)
        cached = archive.get(index)
        if cached:
            assert cached["reaction"] == row["Reaction"]
            assert float(cached["source_row"][Y]) == y
        mapped = cached["mapped_reaction"] if cached else None
        prep = prepare(mapped) if mapped else {"status": "review", "reason": "no_archived_mapping"}
        boron = [any(atom.GetAtomicNum() == 5 for atom in Chem.MolFromSmiles(s).GetAtoms()) for s in pair]
        role_pair = (pair[1], pair[0]) if boron == [False, True] else pair
        if boron[0] == boron[1]:
            role_pair = pair_key
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(smiles=product) or "__acyclic__"
        records.append(dict(index=index, pair=pair_key, input_pair=pair, role_pair=role_pair,
                            product=product, scaffold=scaffold, y=y, cond=cond, prepared=prep))
    return records, [float(row[Y]) for row in raw]


@lru_cache(None)
def site_vectors(smiles, center):
    mol = Chem.MolFromSmiles(smiles)
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    focus = mol.GetAtomWithIdx(center)
    ranks = Chem.CanonicalRankAtoms(mol, breakTies=False)
    unique_ranks = Chem.CanonicalRankAtoms(mol)
    dist = Chem.GetDistanceMatrix(mol)[center]
    candidates = [
        atom.GetIdx() for atom in mol.GetAtoms()
        if atom.GetAtomicNum() == focus.GetAtomicNum() and atom.GetIsAromatic() == focus.GetIsAromatic()
        and atom.IsInRing() == focus.IsInRing() and dist[atom.GetIdx()] >= 2
        and ranks[atom.GetIdx()] != ranks[center] and atom.GetIdx() != center
    ]
    def root(index):
        return GEN.GetFingerprint(mol, fromAtoms=[index])
    if not candidates:
        return root(center), None
    wrong = min(candidates, key=lambda i: (abs(mol.GetAtomWithIdx(i).GetDegree() - focus.GetDegree()),
                                            dist[i], unique_ranks[i]))
    return root(center), root(wrong)


def represent(row, package, sample=None):
    assignment = apply(row["prepared"] if sample is None else sample, package)
    pair = row["role_pair"]
    exact, shifted = None, None
    if assignment["status"] == "aligned":
        sides = [assignment[name] for name in ("A", "B")]
        fitted_pair = tuple(side["canonical_smiles"] for side in sides)
        if tuple(sorted(fitted_pair)) == row["pair"]:
            pair = fitted_pair
            if assignment["feature_ready"]:
                vectors = [site_vectors(side["source_smiles"], side["source_center_index_0b"]) for side in sides]
                exact = tuple(item[0] for item in vectors)
                if all(item[1] is not None for item in vectors):
                    shifted = tuple(item[1] for item in vectors)
    return pair, exact, shifted, assignment.get("role_margin", 0.0)


def make_features(records, train, evaluate_indices, package):
    indices = np.r_[train, evaluate_indices]
    reprs = [represent(records[i], package) for i in indices]
    cond = [records[i]["cond"] for i in indices]
    vect = DictVectorizer(dtype=np.float32)
    vect.fit(cond[:len(train)])
    c = vect.transform(cond)
    common, role, raw_order, centered, shifted = [], [], [], [], []
    for i, (pair, exact, wrong, _) in zip(indices, reprs):
        a, b = [vector(fingerprint(s)) for s in pair]
        p = vector(fingerprint(records[i]["product"]))
        common.append(np.concatenate([a + b, np.abs(a - b), p]))
        role.append(np.concatenate([a, b, p]))
        inp_a, inp_b = [vector(fingerprint(s)) for s in records[i]["input_pair"]]
        raw_order.append(np.concatenate([inp_a, inp_b, p]))
        centered.append(np.concatenate([vector(v) for v in exact]) if wrong else np.tile(ZERO, 2))
        shifted.append(np.concatenate([vector(v) for v in wrong]) if wrong else np.tile(ZERO, 2))
    r = hstack((csr_matrix(role), c), format="csr")
    matrix = {"conditions": c, "symmetric": hstack((csr_matrix(common), c), format="csr"),
              "role": r, "correct_center": hstack((r, csr_matrix(centered)), format="csr"),
              "wrong_center": hstack((r, csr_matrix(shifted)), format="csr"),
              "input_order": hstack((csr_matrix(raw_order), c), format="csr")}
    return matrix, reprs, vect


def top_mean(values, k=5):
    k = min(k, len(values))
    return float(np.partition(values, len(values) - k)[-k:].mean()) if k else 0.0


def support(train, test):
    whole_train = [list(sides) for sides in zip(*(tuple(fingerprint(s) for s in row[0]) for row in train))]
    sites = [row[1] for row in train if row[1] is not None]
    site_train = [list(sides) for sides in zip(*sites)]
    whole, local = [], []
    for pair, exact, _, margin in test:
        a, b = [fingerprint(s) for s in pair]
        aa, bb = (np.asarray(DataStructs.BulkTanimotoSimilarity(x, ys))
                  for x, ys in zip((a, b), whole_train))
        ab, ba = (np.asarray(DataStructs.BulkTanimotoSimilarity(x, ys))
                  for x, ys in zip((a, b), whole_train[::-1]))
        sym = np.maximum(aa + bb, ab + ba) / 2
        whole.append([top_mean(sym), float(sym.max()), top_mean((aa + bb) / 2)])
        if exact and site_train:
            ss = [np.asarray(DataStructs.BulkTanimotoSimilarity(a, ys)) for a, ys in zip(exact, site_train)]
            position = (ss[0] + ss[1]) / 2
            local.append([1, margin, top_mean(position), float(position.max())])
        else:
            local.append([0, margin, 0, 0])
    return np.asarray(whole), np.asarray(local)


def stage(records, y, train, test, full):
    package = fit([records[i]["prepared"] for i in train], family="Suzuki")
    matrices, reps, condition_encoder = make_features(records, train, test, package)
    boundary = len(train)
    pred, models = {}, {}
    cols = ("conditions", "symmetric", "role", "correct_center", "wrong_center", "input_order") if full else ("role",)
    for col in cols:
        x = matrices[col]
        for name, model in (("ridge", Ridge(alpha=20, solver="lsqr")), ("xgb", XGBRegressor(**OPTIONS))):
            fitted = model.fit(x[:boundary], y[train])
            key = f"{name}_{col}"
            pred[key] = fitted.predict(x[boundary:]).clip(0, 100)
            models[key] = fitted
    whole, local = support(reps[:boundary], reps[boundary:])
    ridge, tree = pred["ridge_role"], pred["xgb_role"]
    misc = np.asarray([[sum(key.endswith("=<missing>") for key in records[i]["cond"]),
                        sum(key not in condition_encoder.vocabulary_ for key in records[i]["cond"])]
                       for i in test])
    generic = np.c_[whole, ridge, tree, np.abs(ridge-tree), misc]
    if not full:
        return generic, local, ridge
    r = matrices["role"]
    label = y[train] >= THRESHOLD
    pred["logistic_high"] = LogisticRegression(C=.1, solver="liblinear", max_iter=500,
                                                random_state=524).fit(r[:boundary], label).predict_proba(r[boundary:])[:, 1]
    pred["xgb_high"] = XGBClassifier(**OPTIONS).fit(r[:boundary], label).predict_proba(r[boundary:])[:, 1]
    nearest = np.array([item[0] for item in whole])
    pred["median"] = np.full(len(test), np.median(y[train]))
    pred["risk_nearest"] = 1 - nearest
    pred["risk_disagreement"] = np.abs(ridge - tree)
    pred["site_verified"] = local[:, 0]
    pred["site_support"] = local[:, 2]
    pred["matched_wrong"] = [row[2] is not None for row in reps[boundary:]]
    pred.update(swap_predictions(records, test, package, reps[boundary:], models, condition_encoder))
    return generic, local, pred


def swap_predictions(records, test, package, reps, models, encoder):
    original, swapped, deltas = [], [], []
    for i, rep in zip(test, reps):
        row = records[i]
        prep = row["prepared"]
        if prep["status"] == "prepared" and rep[1] is not None:
            lhs, rhs = prep["mapped_reaction"].split(">>")
            altered = prepare(".".join(lhs.split(".")[::-1]) + ">>" + rhs)
            swap = represent(row, package, altered)
            deltas.append(int(swap[0] != rep[0] or swap[1] is None or
                              (swap[1] is not None and any(a.ToBitString() != b.ToBitString()
                                                         for a, b in zip(rep[1], swap[1])))))
        else:
            deltas.append(-1)
        a, b = [vector(fingerprint(s)) for s in row["input_pair"]]
        p = vector(fingerprint(row["product"]))
        original.append(np.concatenate([a, b, p]))
        swapped.append(np.concatenate([b, a, p]))
    c = encoder.transform([records[i]["cond"] for i in test])
    model = models["ridge_input_order"]
    pre, post = [model.predict(hstack((csr_matrix(x), c), format="csr")).clip(0, 100)
                 for x in (original, swapped)]
    return {"chapter2_swap_changed": deltas, "raw_order_swap_delta": abs(pre-post)}


def take_top(values, fraction, largest=True):
    # At a tied cutoff, average over tied candidates.
    rank = values if largest else -values
    k = max(1, round(len(rank) * fraction))
    boundary = np.partition(rank, len(rank)-k)[-k]
    winners, tied = rank > boundary, rank == boundary
    return winners.astype(float) + tied * ((k - winners.sum()) / tied.sum())


def summarize(predictions):
    target = predictions.y.to_numpy()
    high = target >= THRESHOLD
    error = abs(target - predictions.ridge_role)
    pred_names = ["median"] + [n for n in predictions if n.startswith(("ridge_", "xgb_")) and n != "xgb_high"]
    numeric = {k: float(mean_absolute_error(target, predictions[k])) for k in pred_names}
    disagreements = predictions[predictions.chapter2_swap_changed >= 0].chapter2_swap_changed
    risks = ["risk_nearest", "risk_disagreement", "risk_generic", "risk_site"]
    rc = []
    screen = []
    for fold, group in predictions.groupby("fold"):
        yy, ee = group.y.to_numpy(), error[group.index].to_numpy()
        positive = yy >= THRESHOLD
        for m in risks:
            for c in COVERAGES:
                weight = take_top(group[m].to_numpy(), c, False)
                rc.append(dict(fold=fold, score=m, coverage=c, mae=float(weight @ ee / weight.sum())))
        rc.extend(dict(fold=fold, score="random", coverage=c, mae=float(ee.mean())) for c in COVERAGES)
        for name in ["random", "ridge_role", "xgb_role", "logistic_high", "xgb_high", "score_generic", "score_site"]:
            v = np.zeros(len(yy)) if name == "random" else group[name].to_numpy()
            for budget in (.10, .20):
                w = take_top(v, budget)
                screen.append(dict(fold=fold, score=name, fraction=budget,
                                   ap=average_precision_score(positive, v), precision=w @ positive / w.sum(),
                                   mean_y=w @ yy / w.sum(), recalls=w @ positive / positive.sum()))
    rc = pd.DataFrame(rc)
    screen = pd.DataFrame(screen)
    rc.to_csv(OUT / "suzuki_role_risk_coverage.csv", index=False)
    screen.to_csv(OUT / "suzuki_role_high_screen.csv", index=False)
    pp = predictions
    grouped_diff = []
    for a, b in [("ridge_role", "ridge_symmetric"), ("xgb_role", "xgb_symmetric"),
                 ("ridge_correct_center", "ridge_role"), ("xgb_correct_center", "xgb_role"),
                 ("ridge_correct_center", "ridge_wrong_center"), ("xgb_correct_center", "xgb_wrong_center")]:
        delta = abs(pp[a] - pp.y) - abs(pp[b] - pp.y)
        grouped_diff.append((a, b, delta, None))
    for a, b, budget, size in [("risk_site", "risk_generic", .8, False),
                                ("score_site", "score_generic", .1, True),
                                ("logistic_high", "ridge_role", .1, True)]:
        wt = pd.Series(0.0, index=pp.index)
        for _, g in pp.groupby("fold"):
            wt.loc[g.index] = take_top(g[a].to_numpy(), budget, size) - take_top(g[b].to_numpy(), budget, size)
        grouped_diff.append((a, b, wt * (high if size else error), budget))
    rng = np.random.default_rng(524)
    intervals = []
    for a, b, delta, budget in grouped_diff:
        count = np.ones(len(pp)) if budget is None else np.full(len(pp), budget)
        ds = pd.DataFrame({"delta": delta, "denom": count, "scaffold": pp.scaffold})
        blocks = ds.groupby("scaffold")[["delta", "denom"]].sum().to_numpy()
        samples = blocks[rng.integers(len(blocks), size=(3000, len(blocks)))].sum(axis=1)
        intervals.append(dict(a=a, b=b, difference=ds.delta.sum()/ds.denom.sum(),
                              ci95=np.quantile(samples[:, 0]/samples[:, 1], [.025, .975]).tolist()))
    subset = pp[pp.matched_wrong.astype(bool)]
    return dict(n=len(pp), high=int(high.sum()), low=int((target <= 30).sum()), high90=int((target >= 90).sum()),
                site_verified=int(pp.site_verified.sum()), matched_wrong=len(subset),
                n_swaps_checked=len(disagreements), n_verified_site_swaps_changed=int(disagreements.sum()),
                raw_swap_mean_abs_delta=float(pp.raw_order_swap_delta.mean()), mae=numeric,
                mae_matched_wrong_rows={k: mean_absolute_error(subset.y, subset[k]) for k in numeric},
                paired_scaffold_bootstrap_conditional_on_fitted_models=intervals,
                coverage80=rc[rc.coverage == .8].groupby("score").mae.mean().to_dict(),
                high_budget10=screen[screen.fraction == .1].groupby("score")[["ap", "precision", "mean_y"]].mean().to_dict("index"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    RDLogger.DisableLog("rdApp.*")
    records, raw_y = load_cohort()
    y = np.array([r["y"] for r in records])
    group = np.array([r["scaffold"] for r in records])
    print(f"raw={len(raw_y)} cohort={len(records)} prepared={Counter(r['prepared']['status'] for r in records)}", flush=True)
    predictions = []
    for fold, (train, test) in enumerate(GroupKFold(5).split(records, groups=group), 1):
        assert {records[i]["pair"] for i in train}.isdisjoint(records[i]["pair"] for i in test)
        assert set(group[train]).isdisjoint(group[test])
        print(f"fold {fold} train={len(train)} test={len(test)}", flush=True)
        training_features = []
        for a, b in GroupKFold(3).split(train, groups=group[train]):
            inner_train, inner_val = train[a], train[b]
            g, s, prediction = stage(records, y, inner_train, inner_val, False)
            training_features.append((g, s, abs(y[inner_val] - prediction)))
        generic, sites, error = [np.concatenate(items) for items in zip(*training_features)]
        test_generic, test_sites, estimates = stage(records, y, train, test, True)
        for name, aug, test_aug in (("generic", generic, test_generic),
                                    ("site", np.c_[generic, sites], np.c_[test_generic, test_sites])):
            reg = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=10, min_samples_leaf=40,
                                                l2_regularization=5, early_stopping=False, random_state=524)
            risk = reg.fit(aug, error).predict(test_aug).clip(0)
            estimates["risk_" + name] = risk
            estimates["score_" + name] = estimates["ridge_role"] - risk
        predictions.append(pd.DataFrame(dict(fold=fold, old_csv_row_index=[records[i]["index"] for i in test],
                                             scaffold=group[test], y=y[test], **estimates)))
        print(f"fold {fold} complete", flush=True)
    scores = pd.concat(predictions, ignore_index=True)
    scores[["fold", "old_csv_row_index", "scaffold"]].to_csv(OUT / "suzuki_role_split_manifest.csv", index=False)
    scores.drop(columns="scaffold").to_csv(OUT / "suzuki_role_oof_predictions.csv", index=False)
    result = summarize(scores)
    result.update(raw_rows=len(raw_y), raw_high80=sum(y >= 80 for y in raw_y), raw_high90=sum(y >= 90 for y in raw_y),
                  raw_low30=sum(y <= 30 for y in raw_y), raw_zero=sum(y == 0 for y in raw_y),
                  source_sha256=hashlib.sha256(RAW.read_bytes()).hexdigest())
    output = json.dumps(result, indent=2, ensure_ascii=False)
    (OUT / "suzuki_role_site_summary.json").write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
