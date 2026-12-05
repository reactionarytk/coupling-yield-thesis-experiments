"""Freeze common rows, fold-specific Chapter 2 outputs, and traceable provenance."""

import argparse
from collections import defaultdict, deque
import csv
from functools import lru_cache
import json

import numpy as np
import openpyxl
import pandas as pd
from rdkit import Chem, RDLogger
from sklearn.model_selection import GroupKFold

from config import FOLLOWUP_OUTPUT, INPUT, PILOT_OUTPUT
from test_role_site_yield import RAW, Y, fit, apply, load_cohort

RESULTS = FOLLOWUP_OUTPUT
WORKBOOK = INPUT / "Suzuki_after 2020_4K.xlsx"
COLS = ("Reaction", "Reactant1", "Reactant2", "Product1", Y, "Reagent", "Temperature")
BANDS = ("<=30", "30-60", "60-<80", "80-<90", ">=90")


def yield_band(y):
    return np.select([y <= 30, y <= 60, y < 80, y < 90], BANDS[:-1], default=BANDS[-1])


def source_key(row):
    return tuple(float(row[k]) if k == Y else str(row[k] or "").strip() for k in COLS)


@lru_cache(None)
def boron(smiles):
    return any(atom.GetAtomicNum() == 5 for atom in Chem.MolFromSmiles(smiles).GetAtoms())


def load_rows():
    records, _ = load_cohort()
    with RAW.open(encoding="utf-8-sig", newline="") as handle:
        raw = list(csv.DictReader(handle))
    wb = openpyxl.load_workbook(WORKBOOK, read_only=True, data_only=True)
    rows = iter(wb["Sheet1"].values)
    headers = next(rows)
    ids = defaultdict(deque)
    for values in rows:
        row = dict(zip(headers, values))
        ids[source_key(row)].append(int(row["Reaction ID"]))
    wb.close()
    raw_ids = [ids[source_key(row)].popleft() for row in raw]
    for row in records:
        row["reaction_id"] = raw_ids[row["index"] - 1]
        row["unambiguous_boron"] = sum(boron(s) for s in row["pair"]) == 1
    return records


def splits(rows, protocol):
    if protocol == "product_scaffold":
        manifest = pd.read_csv(PILOT_OUTPUT / "suzuki_role_split_manifest.csv").set_index("old_csv_row_index")
        assert manifest.index.is_unique and len(manifest) == len(rows)
        for fold in range(1, 6):
            test = np.array([i for i, r in enumerate(rows) if manifest.loc[r["index"], "fold"] == fold])
            train = np.setdiff1d(np.arange(len(rows)), test)
            assert {rows[i]["scaffold"] for i in train}.isdisjoint(rows[i]["scaffold"] for i in test)
            assert {rows[i]["pair"] for i in train}.isdisjoint(rows[i]["pair"] for i in test)
            yield fold, train, test, np.array([r["scaffold"] for r in rows])
    elif protocol == "boryl_unseen":
        eligible = np.array([i for i, row in enumerate(rows) if row["unambiguous_boron"]])
        group = np.array([r["role_pair"][0] if r["unambiguous_boron"] else "__ambiguous__" for r in rows])
        for fold, (tr, te) in enumerate(GroupKFold(5).split(eligible, groups=group[eligible]), 1):
            train, test = eligible[tr], eligible[te]
            assert set(group[train]).isdisjoint(group[test])
            yield fold, train, test, group
    else:
        raise ValueError(protocol)


@lru_cache(None)
def canonical_centers(source_smiles, target_smiles, source_center):
    source, target = map(Chem.MolFromSmiles, (source_smiles, target_smiles))
    for atom in source.GetAtoms():
        atom.SetAtomMapNum(0)
    origins = [a.GetIdx() for a in source.GetAtoms() if a.GetAtomicNum() > 1]
    source = Chem.RemoveHs(source)
    if source_center not in origins or len(origins) != source.GetNumAtoms():
        return None, None
    matches = target.GetSubstructMatches(source, useChirality=True, uniquify=False)
    if not matches or target.GetNumAtoms() != source.GetNumAtoms():
        return None, None
    centers = {m[origins.index(source_center)] for m in matches}
    ranks = list(Chem.CanonicalRankAtoms(target, breakTies=False))
    if len({ranks[i] for i in centers}) != 1:
        return None, None
    center = min(centers)
    atom = target.GetAtomWithIdx(center)
    dist = Chem.GetDistanceMatrix(target)[center]
    wrong = [a.GetIdx() for a in target.GetAtoms() if a.GetAtomicNum() == atom.GetAtomicNum()
             and a.GetIsAromatic() == atom.GetIsAromatic() and a.IsInRing() == atom.IsInRing()
             and ranks[a.GetIdx()] != ranks[center] and dist[a.GetIdx()] >= 2]
    wrong.sort(key=lambda i: (abs(target.GetAtomWithIdx(i).GetDegree()-atom.GetDegree()), dist[i], i))
    return center, wrong[0] if wrong else None


def role_output(row, package):
    value = apply(row["prepared"], package)
    pair = row["role_pair"]
    correct = wrong = (None, None)
    status = "fallback"
    if value["status"] == "aligned":
        sides = [value[key] for key in ("A", "B")]
        proposed = tuple(s["canonical_smiles"] for s in sides)
        if tuple(sorted(proposed)) == row["pair"]:
            status, pair = "learned", proposed
            if value["feature_ready"]:
                correct, wrong = zip(*(canonical_centers(s["source_smiles"], s["canonical_smiles"],
                                                          s["source_center_index_0b"]) for s in sides))
    return {"pair": pair, "correct": correct, "wrong": wrong, "role_status": status,
            "site_status": "matched_control" if None not in correct + wrong else
                           "verified" if None not in correct else "unavailable"}


def audit(rows):
    source = INPUT / "source_extraction_evidence.json"
    archive = json.loads(source.read_text(encoding="utf-8"))
    original = {r["index"] for r in archive["records"] if r["status"] == "succeeded"}
    assert len(original) == archive["analyzed_count"]
    observed = {r["index"] for r in rows}
    old_predictions = pd.read_csv(PILOT_OUTPUT / "suzuki_role_oof_predictions.csv").set_index("old_csv_row_index")
    table = pd.DataFrame({"idx":[r["index"] for r in rows], "y":[r["y"] for r in rows],
                          "scaffold":[r["scaffold"] for r in rows]})
    table["band"] = yield_band(table.y)
    table["verified"] = table.idx.map(old_predictions.site_verified)
    per_band = table.groupby("band").agg(rows=("idx", "size"), scaffolds=("scaffold", "nunique"),
                                         site_verified=("verified", "sum")).reindex(BANDS)
    per_band.to_csv(RESULTS / "cohort_by_yield.csv")
    data = dict(chapter2_technical_success=len(original), parsed_cohort=len(observed),
                row_index_intersection=len(observed & original), old_only=len(original-observed),
                current_only=len(observed-original), unique_roles=[len({r["role_pair"][j] for r in rows}) for j in (0,1)],
                unique_all_substrates=len({s for r in rows for s in r["pair"]}),
                unambiguous_boron=sum(r["unambiguous_boron"] for r in rows),
                missing_conditions={key:sum(key+"=<missing>" in r["cond"] for r in rows)
                                    for key in ("Reagent","CatalystSMILES","SolventSMILES","Temperature")},
                workbook_source_fields="Reaction ID and link only. Yield assay, DOI and patent family not exported.")
    (RESULTS / "cohort_audit.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def export(rows, protocols):
    files = []
    for protocol in protocols:
        for fold, train, test, group in splits(rows, protocol):
            output = RESULTS / f"roles_{protocol}_{fold}.json"
            if not output.exists():
                package = fit([rows[i]["prepared"] for i in train], family="Suzuki")
                obj = {str(i):role_output(rows[i], package) for i in np.r_[train, test]}
                temp = output.with_suffix(".json.tmp")
                temp.write_text(json.dumps(obj, separators=(",",":")), encoding="utf-8")
                temp.replace(output)
            files.extend(dict(protocol=protocol, fold=fold, split=split, reaction_id=rows[i]["reaction_id"],
                              old_csv_row_index=rows[i]["index"], group=group[i], scaffold=rows[i]["scaffold"])
                         for split, indices in (("train",train),("test",test)) for i in indices)
            print(protocol, fold, len(train), len(test), "roles available", flush=True)
    pd.DataFrame(files).to_csv(RESULTS / "split_manifest.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    RDLogger.DisableLog("rdApp.*")
    rows = load_rows()
    print(audit(rows), flush=True)
    if not args.audit_only:
        export(rows, ("product_scaffold", "boryl_unseen"))
