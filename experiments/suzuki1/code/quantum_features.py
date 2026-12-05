"""Link Chapter 2 indices to Chapter 3 descriptors and compare matched features."""

import argparse
from functools import lru_cache
import json

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.sparse import csr_matrix, hstack
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from cohort import fit, role_output
from phase2_calibration import point_metrics, predictor
from phase2_features import rooted, stats_ci
from phase2_inputs import PROTOCOLS, condition_matrices, folds, inputs, role_records, structure_matrix
from quantum_descriptors import ELECTRONIC, GEOMETRY, GLOBAL, OUTPUT, local, molecule, read_cache, write_json


@lru_cache(None)
def handle_index(source_smiles, target_smiles, source_center, changed_neighbors, target_center):
    source = Chem.MolFromSmiles(source_smiles)
    original_heavy = [a.GetIdx() for a in source.GetAtoms() if a.GetAtomicNum() > 1]
    source = Chem.RemoveHs(source)
    for atom in source.GetAtoms():
        atom.SetAtomMapNum(0)
    if source_center not in original_heavy or len(original_heavy) != source.GetNumAtoms():
        return None
    target = molecule(target_smiles)
    neighbors = [original_heavy.index(i) for i in changed_neighbors if i in original_heavy]
    origin = original_heavy.index(source_center)
    candidates = {match[j] for match in target.GetSubstructMatches(source, useChirality=True, uniquify=False)
                  if len(match) == target.GetNumAtoms() and match[origin] == target_center for j in neighbors
                  if target.GetBondBetweenAtoms(target_center, match[j]) is not None}
    return next(iter(candidates)) if len(candidates) == 1 else None


def sites(row, assignment, smiles):
    slot = assignment["pair"].index(smiles)
    correct = assignment["correct"][slot]
    wrong = assignment["wrong"][slot]
    if correct is None:
        return None, None, None, None
    ep = next((e for e in row["prepared"].get("endpoints", ()) if e["canonical_smiles"] == smiles), None)
    handle = handle_index(ep["source_smiles"], smiles, ep["source_center_index_0b"],
                          tuple(ep["changed_neighbor_indices_0b"]), correct) if ep else None
    wrong_handle = None
    if wrong is not None and handle is not None:
        mol = molecule(smiles)
        target = mol.GetAtomWithIdx(handle).GetAtomicNum()
        eligible = [a.GetIdx() for a in mol.GetAtomWithIdx(wrong).GetNeighbors()
                    if a.GetAtomicNum() == target]
        wrong_handle = min(eligible) if eligible else None
    return correct, wrong, handle, wrong_handle


def cache_records(rows):
    return {s: read_cache(s) for s in {s for r in rows for s in r["pair"]}}


def blocks(rows, ids, roles, cache):
    by_feature = {k: [] for k in ("site", "wrong_site", "electronic", "wrong_electronic",
                                  "geometry", "wrong_geometry", "global")}
    statuses = []
    for i in ids:
        row = rows[i]
        by_role = {k: [] for k in by_feature}
        all_correct, all_wrong, all_handles, all_xtb, all_geom = [], [], [], [], []
        for s in row["role_pair"]:
            correct, wrong, handle, wrong_handle = sites(row, roles[i], s)
            rec = cache[s]
            elec, geom = local(rec, s, correct, handle)
            welec, wgeom = local(rec, s, wrong, wrong_handle)
            by_role["site"].append(rooted(s, correct) if correct is not None else np.zeros(1024))
            by_role["wrong_site"].append(rooted(s, wrong) if wrong is not None else np.zeros(1024))
            by_role["electronic"].append(elec)
            by_role["wrong_electronic"].append(welec)
            by_role["geometry"].append(geom)
            by_role["wrong_geometry"].append(wgeom)
            by_role["global"].append(rec.get("global_values", np.full(len(GLOBAL), np.nan)))
            all_correct.append(correct is not None)
            all_wrong.append(wrong is not None)
            all_handles.append(handle is not None)
            all_xtb.append(rec["status"] == "ok")
            all_geom.append("xyz" in rec)
        for name, values in by_role.items():
            by_feature[name].append(np.concatenate(values))
        statuses.append([all(seq) for seq in (all_correct, all_wrong, all_handles, all_xtb, all_geom)])
    return {k: np.asarray(v, dtype=np.float32) for k, v in by_feature.items()}, np.asarray(statuses, dtype=bool)


def scaled(train_values, test_values):
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    train = imputer.fit_transform(train_values)
    test = imputer.transform(test_values)
    scaler = StandardScaler().fit(train)
    return (np.column_stack((scaler.transform(train), np.isnan(train_values))).astype(np.float32),
            np.column_stack((scaler.transform(test), np.isnan(test_values))).astype(np.float32))


def get_roles(rows, protocol, outer, fit_ids, eval_ids, tag):
    output = OUTPUT / "roles"
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{protocol}_{outer}_{tag}.json"
    ids = set(map(int, np.r_[fit_ids, eval_ids]))
    if path.exists():
        roles = {int(i): r for i, r in json.loads(path.read_text(encoding="utf-8")).items()}
        assert set(roles) == ids
        return roles
    if tag == "outer":
        roles = role_records(rows, protocol, outer, fit_ids, eval_ids)
    else:
        package = fit([rows[i]["prepared"] for i in fit_ids], family="Suzuki")
        roles = {i: role_output(rows[i], package) for i in sorted(ids)}
    assert set(roles) == ids
    write_json(path, roles)
    return roles


FEATURES = {
    "F1": (),
    "F2": ("site",),
    "F3": ("electronic",),
    "F4": ("geometry",),
    "F5": ("global",),
    "F6": ("electronic", "geometry"),
    "F7": ("site", "electronic", "geometry", "global"),
    "F8_wrong": ("wrong_site", "wrong_electronic", "wrong_geometry", "global"),
    "F8_permuted": ("site", "permuted_electronic", "permuted_geometry", "global"),
    "correct_local": ("site", "electronic", "geometry"),
    "wrong_local": ("wrong_site", "wrong_electronic", "wrong_geometry"),
    "permuted_local": ("site", "permuted_electronic", "permuted_geometry"),
}


def matrices(values, train, test, rng, matched):
    parts = dict(values)
    if matched:
        # Use the same available coordinates for correct/wrong controls, including optional handle terms.
        for field in ("electronic", "geometry"):
            wrong = "wrong_" + field
            ready = np.isfinite(parts[field]) & np.isfinite(parts[wrong])
            parts[field] = np.where(ready, parts[field], np.nan)
            parts[wrong] = np.where(ready, parts[wrong], np.nan)
        # Permute joint descriptors inside each split and matching missingness patterns.
        joint = np.column_stack((parts["electronic"], parts["geometry"]))
        permuted = joint.copy()
        for idx in (train, test):
            available = np.isfinite(joint[idx])
            for pattern in np.unique(available, axis=0):
                members = idx[np.all(available == pattern, axis=1)]
                permuted[members] = joint[rng.permutation(members)]
        parts["permuted_electronic"] = permuted[:, :2 * len(ELECTRONIC)]
        parts["permuted_geometry"] = permuted[:, 2 * len(ELECTRONIC):]
    return {key: tuple(csr_matrix(x) for x in
                       ((value[train], value[test]) if key.endswith("site")
                        else scaled(value[train], value[test]))) for key, value in parts.items()}


def summarize(table, protocol):
    result, paired = [], []
    contrasts = [(f"F{i}", "F1") for i in range(2, 8)]
    contrasts += [("F7", "F8_wrong"), ("F7", "F8_permuted"), ("correct_local", "wrong_local"),
                  ("correct_local", "permuted_local"), ("F7", "F4")]
    for scope, part in table.groupby("scope"):
        for name in FEATURES:
            if part[name].notna().all():
                result.append(dict(protocol=protocol, cohort=scope, feature=name, n=len(part),
                                   **point_metrics(part.y.to_numpy(), part[name].to_numpy())))
        for a, b in contrasts:
            if part[[a, b]].notna().all().all():
                loss = abs(part[a] - part.y) - abs(part[b] - part.y)
                paired.append(dict(protocol=protocol, cohort=scope, a=a, b=b, n=len(part),
                                   **stats_ci(part.group, loss)))
    pd.DataFrame(result).to_csv(OUTPUT / f"features_{protocol}.csv", index=False)
    pd.DataFrame(paired).to_csv(OUTPUT / f"features_paired_{protocol}.csv", index=False)


def experiment(protocol):
    RDLogger.DisableLog("rdApp.*")
    rows = inputs()
    cache = cache_records(rows)
    assert all(rec["status"] != "not_computed" for rec in cache.values())
    fp = structure_matrix(rows)
    target = np.array([r["y"] for r in rows])
    trace, coverage = [], []
    for fold, train, test, groups in folds(rows, protocol):
        ids = np.r_[train, test]
        roles = get_roles(rows, protocol, fold, train, test, "outer")
        values, status = blocks(rows, ids, roles, cache)
        proper, wrong, handles, xtb_ok, geometry_ok = status.T
        common = proper & wrong & xtb_ok
        for scope, mark in [("train", np.arange(len(ids)) < len(train)),
                            ("test", np.arange(len(ids)) >= len(train))]:
            coverage.append(dict(protocol=protocol, fold=fold, split=scope, n=int(mark.sum()),
                                 verified=int((proper & mark).sum()), both_handles=int((handles & mark).sum()),
                                 both_xtb=int((xtb_ok & mark).sum()), both_geometry=int((geometry_ok & mark).sum()),
                                 matched=int((common & mark).sum())))
        for scope, mask in [("all", np.ones(len(ids), dtype=bool)), ("matched", common)]:
            a = np.flatnonzero(mask[:len(train)])
            b = len(train) + np.flatnonzero(mask[len(train):])
            tr, te = ids[a], ids[b]
            tc, vc, _ = condition_matrices(rows, tr, te, typed=True)
            available = matrices(values, a, b, np.random.default_rng(524 + fold), scope == "matched")
            base_train, base_test = [fp[tr], tc], [fp[te], vc]
            item = dict(scope=scope, fold=fold, group=groups[te], y=target[te],
                        row_index=[rows[i]["index"] for i in te])
            for name, lists in FEATURES.items():
                if scope == "all" and name not in ("F1", "F2", "F3", "F4", "F5", "F6", "F7"):
                    item[name] = np.full(len(te), np.nan, dtype=np.float64)
                    continue
                x = hstack(base_train + [available[key][0] for key in lists], format="csr")
                z = hstack(base_test + [available[key][1] for key in lists], format="csr")
                item[name] = predictor("ridge", 524).fit(x, target[tr]).predict(z).astype(float).clip(0, 100)
            trace.append(pd.DataFrame(item))
        print(protocol, fold, "feature rows", len(test), int(common[len(train):].sum()), flush=True)
    output = pd.concat(trace, ignore_index=True)
    output.to_csv(OUTPUT / f"feature_oof_{protocol}.csv", index=False)
    pd.DataFrame(coverage).to_csv(OUTPUT / f"feature_coverage_{protocol}.csv", index=False)
    summarize(output, protocol)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", choices=PROTOCOLS)
    experiment(parser.parse_args().protocol)
