from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
RUN = Path(__file__).resolve().parent
PLATFORM = ROOT / "reaction-center-platform"
CH2 = PLATFORM / "experiments" / "suzuki_parent_validation"
BACKEND = PLATFORM / "backend"
sys.path.insert(0, str(CH2))
sys.path.insert(0, str(BACKEND))

from common import induce_parent, evaluation_template  # noqa: E402
from prepare_source_evidence import (  # noqa: E402
    canonical_reaction,
    load_rdchiral_extractor,
    map_batch_resilient,
    response_record,
)
from app.matchers.common import new_bond_maps, parse_mapped_reaction  # noqa: E402
from app.matchers.generic_smarts import match_generic_smarts_template  # noqa: E402
import localmapper  # noqa: E402

RUN_DIR = RUN / "results" / "angello_external"
ZIP_PATH = RUN / "input" / "angello_hangman2_v0.1.2.zip"
DATASET_MEMBER = "open_reaction_database_files/dataset_withtestset.csv"


def canonical_smiles(value: str) -> str:
    mol = Chem.MolFromSmiles(str(value))
    if mol is None:
        raise ValueError(f"RDKit cannot parse substrate SMILES: {value}")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


RUN_DIR.mkdir(parents=True, exist_ok=True)
with ZipFile(ZIP_PATH) as archive:
    member = next(
        name for name in archive.namelist()
        if name.endswith(DATASET_MEMBER)
    )
    raw = pd.read_csv(archive.open(member))

required = [
    "boronate/boronic ester smiles", "bromide smiles", "product_smiles",
    "yield", "solvent", "base", "ligand", "palladium source",
    "temperature", "round_id",
]
missing = sorted(set(required) - set(raw.columns))
if missing:
    raise RuntimeError(f"Angello dataset is missing columns: {missing}")

raw = raw.dropna(subset=required).copy()
raw["yield"] = pd.to_numeric(raw["yield"], errors="raise")
if not raw["yield"].between(0, 100).all():
    raise RuntimeError("Yield values outside 0-100 found")

raw["boryl_smiles_canonical"] = raw["boronate/boronic ester smiles"].map(canonical_smiles)
raw["leaving_smiles_canonical"] = raw["bromide smiles"].map(canonical_smiles)
raw["product_smiles_canonical"] = raw["product_smiles"].map(canonical_smiles)
raw["pair_key"] = raw["boryl_smiles_canonical"] + "||" + raw["leaving_smiles_canonical"]
raw["reaction"] = (
    raw["boronate/boronic ester smiles"].astype(str) + "."
    + raw["bromide smiles"].astype(str) + ">>"
    + raw["product_smiles"].astype(str)
)

# One structural equation per substrate pair; labels/conditions never affect template induction.
unique = raw.drop_duplicates("pair_key").copy().reset_index(drop=True)
unique["pair_id"] = [f"pair_{i:02d}" for i in range(len(unique))]
unique["canonical_reaction"] = unique["reaction"].map(canonical_reaction)
unique.to_csv(RUN_DIR / "unique_pair_reactions.csv", index=False, encoding="utf-8-sig")
raw = raw.merge(unique[["pair_key", "pair_id"]], on="pair_key", how="left", validate="many_to_one")
raw.to_csv(RUN_DIR / "dataset_with_pair_ids.csv", index=False, encoding="utf-8-sig")

# Map and extract RDChiral evidence once per unique substrate equation.
items = []
for row in unique.itertuples(index=False):
    items.append({
        "index": int(row.Index) + 1 if hasattr(row, "Index") else len(items) + 1,
        "reaction": str(row.reaction),
        "canonical_reaction": str(row.canonical_reaction),
        "source_row": {
            "pair_key": str(row.pair_key),
            "pair_id": str(row.pair_id),
            "boryl_smiles": str(getattr(row, "boryl_smiles_canonical")),
            "leaving_smiles": str(getattr(row, "leaving_smiles_canonical")),
            "product_smiles": str(getattr(row, "product_smiles_canonical")),
        },
    })
evidence_path = RUN_DIR / "source_extraction_evidence.json"
if evidence_path.exists():
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    if int(evidence.get("unique_pair_equations", -1)) != len(unique):
        raise RuntimeError("Cached mapping evidence has a different unique-pair count")
    records = evidence["records"]
else:
    extractor, load_error = load_rdchiral_extractor()
    if extractor is None:
        raise RuntimeError(load_error or "RDChiral extractor unavailable")
    mapper = localmapper.localmapper()
    payloads = map_batch_resilient(mapper, items)
    records = [response_record(item, payload, extractor) for item, payload in zip(items, payloads)]
    evidence = {
        "dataset": "Angello et al. heteroaryl Suzuki dataset from hangman2 v0.1.2",
        "raw_rows": int(len(raw)),
        "unique_pair_equations": int(len(unique)),
        "mapper": "LocalMapper-202403",
        "extractor": "RDChiral via Chapter 2 source-evidence pipeline",
        "records": records,
        "failed_count": sum(r.get("status") != "succeeded" for r in records),
    }
    evidence_path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")

successful = [row for row in records if row.get("status") == "succeeded"]
record_by_pair = {str(row["source_row"]["pair_key"]): row for row in successful}
if len(successful) != len(unique):
    raise RuntimeError(f"Only {len(successful)}/{len(unique)} unique equations mapped/extracted")

# The source dataset has a separately labelled held-out test set. Freeze the
# Chapter-2 parent using rounds 1-5 only, then replay it over those test pairs.
official_train_pair_ids = set(raw.loc[raw["round_id"].astype(str) != "Test set", "pair_id"].astype(str))
official_test_pair_ids = set(raw.loc[raw["round_id"].astype(str) == "Test set", "pair_id"].astype(str))
official_train_records = [
    row for row in successful
    if str(row["source_row"]["pair_id"]) in official_train_pair_ids
]
official_parent = induce_parent(official_train_records, alignment="semantic")
official_parent_path = RUN_DIR / "official_train_parent.json"
official_parent_path.write_text(json.dumps(official_parent, ensure_ascii=False, indent=2), encoding="utf-8")
official_template = evaluation_template("Angello_official_train_parent", [official_parent["candidate"]["smarts"]])
official_test_matches = []
for rec in successful:
    pair_id = str(rec["source_row"]["pair_id"])
    if pair_id not in official_test_pair_ids:
        continue
    instance = match_generic_smarts_template(str(rec["mapped_reaction"]), official_template)
    official_test_matches.append({
        "pair_id": pair_id,
        "template_match": bool(instance.matched),
        "matched_roles": json.dumps(instance.roles if instance.matched else {}, ensure_ascii=False),
        "parent_smarts": official_parent["candidate"]["smarts"],
    })
if len(official_test_matches) != len(official_test_pair_ids) or not all(r["template_match"] for r in official_test_matches):
    raise RuntimeError("Official Angello test set has missing or unmatchable parent-template roles")
pd.DataFrame(official_test_matches).to_csv(
    RUN_DIR / "official_test_template_match.csv", index=False, encoding="utf-8-sig"
)

# Grouped five-fold outer validation. Template induction uses training substrate pairs only.
from sklearn.model_selection import GroupKFold  # noqa: E402

gkf = GroupKFold(n_splits=5)
folds = list(gkf.split(raw, raw["yield"], groups=raw["pair_id"]))
fold_template_rows = []
fold_match_rows = []
auto_component_indices: dict[str, set[tuple[int, int, str]]] = defaultdict(set)
manual_rows = []
pair_role_rows = []
for fold_id, (train_idx, test_idx) in enumerate(folds):
    train_pair_ids = set(raw.iloc[train_idx]["pair_id"].astype(str))
    test_pair_ids = set(raw.iloc[test_idx]["pair_id"].astype(str))
    train_records = [
        row for row in successful
        if str(row["source_row"]["pair_id"]) in train_pair_ids
    ]
    parent = induce_parent(train_records, alignment="semantic")
    template_smarts = str(parent["candidate"]["smarts"])
    parent_path = RUN_DIR / f"parent_fold_{fold_id}.json"
    parent_path.write_text(json.dumps(parent, ensure_ascii=False, indent=2), encoding="utf-8")
    fold_template_rows.append({
        "fold_id": fold_id,
        "n_train_rows": len(train_idx),
        "n_test_rows": len(test_idx),
        "n_train_pairs": len(train_pair_ids),
        "n_test_pairs": len(test_pair_ids),
        "n_train_unique_equations": len(train_records),
        "template_smarts": template_smarts,
        "usable_groups": parent.get("usable_group_count"),
        "rejected_groups": parent.get("rejected_group_count"),
        "parent_sha256": sha256(parent_path),
    })
    template = evaluation_template(f"Angello_train_parent_fold_{fold_id}", [template_smarts])
    matched_test = 0
    for rec in successful:
        pair_id = str(rec["source_row"]["pair_id"])
        is_test = pair_id in test_pair_ids
        if not is_test:
            continue
        mapped = str(rec["mapped_reaction"])
        instance = match_generic_smarts_template(mapped, template)
        automatic = bool(instance.matched)
        role_maps = {}
        if automatic:
            role_maps = {
                "Electrophile_C": int(instance.roles.get("Electrophile_C") or 0),
                "Organoboron_C": int(instance.roles.get("Organoboron_C") or 0),
            }
            matched_test += 1
        else:
            reactant_mols, product_mol, _ = parse_mapped_reaction(mapped)
            formed = new_bond_maps(reactant_mols, product_mol)
            if len(formed) != 1:
                fold_match_rows.append({"fold_id": fold_id, "pair_id": pair_id,
                    "template_match": False, "manual_draft_available": False,
                    "reason": f"expected one newly formed bond; got {formed}"})
                continue
            endpoints = [int(x) for x in next(iter(formed))]
            endpoint_atoms = {}
            reactant_parts = mapped.split(">>", 1)[0].split(".")
            for mapnum in endpoints:
                found = None
                for part in reactant_parts:
                    mol = Chem.MolFromSmiles(part)
                    if mol is None:
                        continue
                    for atom in mol.GetAtoms():
                        if int(atom.GetAtomMapNum() or 0) == mapnum:
                            clean = Chem.Mol(mol)
                            for a in clean.GetAtoms():
                                a.SetAtomMapNum(0)
                            smi = Chem.MolToSmiles(clean, canonical=True, isomericSmiles=True)
                            role = "Organoboron_C" if smi == rec["source_row"]["boryl_smiles"] else (
                                "Electrophile_C" if smi == rec["source_row"]["leaving_smiles"] else None
                            )
                            if role:
                                found = (role, atom, smi)
                            break
                    if found:
                        break
                if found:
                    endpoint_atoms[found[0]] = (mapnum, found[1], found[2])
            if set(endpoint_atoms) == {"Electrophile_C", "Organoboron_C"}:
                role_maps = {role: values[0] for role, values in endpoint_atoms.items()}
                for role, (mapnum, atom, substrate) in endpoint_atoms.items():
                    handle_symbol = "B" if role == "Organoboron_C" else "Br"
                    handle_hits = [n for n in atom.GetNeighbors() if n.GetSymbol() == handle_symbol]
                    if len(handle_hits) != 1:
                        continue
                    manual_rows.append({
                        "fold_id": fold_id, "pair_id": pair_id, "role": role,
                        "substrate_smiles": substrate, "center_index_0b_in_mapped_component": atom.GetIdx(),
                        "center_mapnum": mapnum, "handle_symbol": handle_symbol,
                        "handle_index_0b_in_mapped_component": handle_hits[0].GetIdx(),
                        "handle_mapnum": int(handle_hits[0].GetAtomMapNum() or 0),
                        "evidence": "mapped product confirms new C-C bond; role assigned by reaction-recorded boronate/bromide component",
                        "review_status": "assistant_draft_pending_user_review",
                    })
        if role_maps:
            pair_role_rows.append({
                "fold_id": fold_id, "pair_id": pair_id,
                "template_match": automatic,
                "extraction_source": "second_chapter_template" if automatic else "manual_exception_draft",
                "template_smarts": template_smarts,
                "electrophile_center_map": role_maps.get("Electrophile_C"),
                "organoboron_center_map": role_maps.get("Organoboron_C"),
            })
        fold_match_rows.append({"fold_id": fold_id, "pair_id": pair_id,
            "template_match": automatic, "manual_draft_available": bool(role_maps),
            "train_derived_template": template_smarts})
    fold_template_rows[-1]["auto_matched_test_pairs"] = matched_test

if official_parent["candidate"]["smarts"] not in {row["template_smarts"] for row in fold_template_rows}:
    raise RuntimeError("Official training split did not reproduce the grouped-fold parent template")

pd.DataFrame(fold_template_rows).to_csv(RUN_DIR / "fold_template_manifest.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(fold_match_rows).to_csv(RUN_DIR / "fold_test_template_match.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(pair_role_rows).to_csv(RUN_DIR / "fold_pair_role_map.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(manual_rows).to_csv(RUN_DIR / "manual_exception_annotation_draft.csv", index=False, encoding="utf-8-sig")

# Transfer the Chapter-2 template's mapped role atoms to atom indices in the
# canonical substrate SMILES that will be used for quantum calculations.
pair_map_rows = []
component_evidence: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
role_rows_by_pair = {str(row["pair_id"]): row for row in pair_role_rows}
record_by_id = {str(row["source_row"]["pair_id"]): row for row in successful}
for pair_id, role_row in role_rows_by_pair.items():
    rec = record_by_id[pair_id]
    mapped = str(rec["mapped_reaction"])
    reactant_parts = mapped.split(">>", 1)[0].split(".")
    for role, map_field, expected_substrate_field, handle_element in [
        ("boryl", "organoboron_center_map", "boryl_smiles", "B"),
        ("leaving", "electrophile_center_map", "leaving_smiles", "Br"),
    ]:
        mapnum = int(role_row[map_field])
        expected_smiles = str(rec["source_row"][expected_substrate_field])
        located = None
        for part in reactant_parts:
            mapped_mol = Chem.MolFromSmiles(part)
            if mapped_mol is None:
                continue
            atom = next((a for a in mapped_mol.GetAtoms()
                         if int(a.GetAtomMapNum() or 0) == mapnum), None)
            if atom is None:
                continue
            unmap = Chem.Mol(mapped_mol)
            for a in unmap.GetAtoms():
                a.SetAtomMapNum(0)
            observed_smiles = Chem.MolToSmiles(unmap, canonical=True, isomericSmiles=True)
            if observed_smiles == expected_smiles:
                center_atom = atom
                neighbors = [a for a in center_atom.GetNeighbors() if a.GetSymbol() == handle_element]
                if len(neighbors) != 1:
                    raise RuntimeError(f"{pair_id}/{role}: expected one {handle_element} neighbor, found {len(neighbors)}")
                located = (mapped_mol, center_atom, neighbors[0])
                break
        if located is None:
            raise RuntimeError(f"Could not place {role} center map {mapnum} for {pair_id}")
        mapped_mol, center_atom, handle_atom = located
        canonical_mol = Chem.MolFromSmiles(expected_smiles)
        query = Chem.Mol(mapped_mol)
        for atom in query.GetAtoms():
            atom.SetAtomMapNum(0)
        matches = canonical_mol.GetSubstructMatches(query, uniquify=False, useChirality=True)
        candidates = sorted({(int(match[center_atom.GetIdx()]), int(match[handle_atom.GetIdx()]))
                             for match in matches})
        if not candidates:
            raise RuntimeError(f"No graph correspondence to canonical structure for {pair_id}/{role}")
        center_idx, handle_idx = candidates[0]
        record = {
            "pair_id": pair_id,
            "fold_id": int(role_row["fold_id"]),
            "role": role,
            "canonical_smiles": expected_smiles,
            "center_index_0b": center_idx,
            "handle_index_0b": handle_idx,
            "center_mapnum": mapnum,
            "handle_element": handle_element,
            "n_equivalent_index_candidates": len(candidates),
            "candidate_atom_index_pairs": json.dumps(candidates),
            "index_source": "second_chapter_template",
        }
        pair_map_rows.append(record)
        component_evidence[(role, expected_smiles)].append(record)

component_rows = []
for (role, smiles), rows in sorted(component_evidence.items()):
    index_pairs = {(int(row["center_index_0b"]), int(row["handle_index_0b"])) for row in rows}
    if len(index_pairs) != 1:
        raise RuntimeError(f"Template atom indices disagree for repeated {role} substrate {smiles}: {index_pairs}")
    center_idx, handle_idx = next(iter(index_pairs))
    component_rows.append({
        "component_id": f"angello_{role}_{len([r for r in component_rows if r['source_role'] == role]):02d}",
        "source_role": role,
        "category": "Angello_external",
        "molecule_smiles": smiles,
        "handle_type": "boryl" if role == "boryl" else "leaving_group",
        "handle_element": "B" if role == "boryl" else "Br",
        "center_carbon_index_0b": center_idx,
        "handle_atom_index_0b": handle_idx,
        "index_source": "second_chapter_template",
        "n_reaction_pair_occurrences": len(rows),
    })
pd.DataFrame(pair_map_rows).to_csv(RUN_DIR / "pair_role_atom_indices.csv", index=False, encoding="utf-8-sig")
component_mapping = pd.DataFrame(component_rows).sort_values(["source_role", "component_id"])
component_mapping.to_csv(RUN_DIR / "substrate_component_mapping.csv", index=False, encoding="utf-8-sig")

summary = {
    "dataset_rows": int(len(raw)),
    "unique_pairs": int(unique["pair_id"].nunique()),
    "unique_boronates": int(unique["boryl_smiles_canonical"].nunique()),
    "unique_electrophiles": int(unique["leaving_smiles_canonical"].nunique()),
    "unique_equations_mapped_and_extracted": int(len(successful)),
    "template_derived_components_with_quantum_indices": int(len(component_rows)),
    "boryl_components": int((component_mapping["source_role"] == "boryl").sum()),
    "leaving_components": int((component_mapping["source_role"] == "leaving").sum()),
    "group_split": "5-fold GroupKFold by substrate-pair ID; no pair crosses train/test",
    "official_holdout": {
        "train_rows": int((raw["round_id"].astype(str) != "Test set").sum()),
        "train_pairs": len(official_train_pair_ids),
        "test_rows": int((raw["round_id"].astype(str) == "Test set").sum()),
        "test_pairs": len(official_test_pair_ids),
        "train_derived_parent": official_parent["candidate"]["smarts"],
        "test_pair_template_match": f"{sum(bool(r['template_match']) for r in official_test_matches)}/{len(official_test_matches)}",
        "parent_sha256": sha256(official_parent_path),
    },
    "n_folds": len(folds),
    "fold_templates": fold_template_rows,
    "test_pair_auto_match_count": int(sum(bool(r["template_match"]) for r in fold_match_rows)),
    "test_pair_match_evaluations": len(fold_match_rows),
    "manual_annotation_draft_rows": len(manual_rows),
    "manual_review_status": "assistant_draft_pending_user_review",
    "source_zip_sha256": sha256(ZIP_PATH),
}
(RUN_DIR / "template_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in summary.items() if k != "fold_templates"}, ensure_ascii=False, indent=2))
print("fold_templates", json.dumps(fold_template_rows, ensure_ascii=False))
