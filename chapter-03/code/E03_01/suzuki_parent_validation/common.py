# -*- coding: utf-8 -*-
from __future__ import annotations

import csv
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


HERE = Path(__file__).resolve().parent
PLATFORM_ROOT = HERE.parents[1]
BACKEND_ROOT = PLATFORM_ROOT / "backend"
ADDON_ROOT = PLATFORM_ROOT / "parent-template-distillation-addon"
for import_root in (BACKEND_ROOT, ADDON_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from app.domain.template_models import ReactionTemplate, unmatched_instance  # noqa: E402
from app.matchers.common import (  # noqa: E402
    new_bond_maps,
    parse_mapped_reaction,
)
from app.matchers.generic_smarts import (  # noqa: E402
    find_reaction_smarts_candidate,
    instantiate_generic_roles,
    match_generic_smarts_template,
)
from app.services.auto_center_extractor import (  # noqa: E402
    analyze_mapped_reaction,
    split_reaction,
)
from parent_distiller.distiller import compile_and_check  # noqa: E402
from parent_distiller.graph_lattice import _build_smarts, _observed_risk  # noqa: E402
from parent_distiller.rdchiral_group_distiller import (  # noqa: E402
    analyze_rdchiral_smarts_group,
    build_weighted_rdchiral_groups,
)


DEFAULT_SOURCE = HERE / "results" / "source_extraction_evidence.json"
DEFAULT_HECK_NEGATIVE_SOURCE = (
    ADDON_ROOT
    / "workspace"
    / "distillations"
    / "rdchiral__RDChiral_Group_Weighted_20260803_094048_b2085e"
    / "source_extraction_evidence.json"
)
HALOGENS = {"Cl", "Br", "I"}
CARBON_TOKENS = {"C", "c"}
ROLE_NAMES = ["Electrophile_C", "Organoboron_C", "P_Electrophile_C", "P_Organoboron_C"]


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items() if not str(key).startswith("_")}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, set):
        return sorted(json_safe(item) for item in value)
    if isinstance(value, Path):
        return str(value)
    return value


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        seen: set[str] = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    fieldnames.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: serialize_cell(row.get(key)) for key in fieldnames})


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def serialize_cell(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple, set)):
        return json.dumps(json_safe(value), ensure_ascii=False, separators=(",", ":"))
    return "" if value is None else value


def load_records(path: Path = DEFAULT_SOURCE) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    report = load_json(path)
    records = [
        row
        for row in report.get("records", [])
        if row.get("status") == "succeeded" and row.get("mapped_reaction")
    ]
    return report, records


def canonical_rdchiral_smarts(record: dict[str, Any]) -> str:
    rdchiral = (record.get("diagnostics") or {}).get("rdchiral") or {}
    return str(rdchiral.get("canonical_forward_smarts") or rdchiral.get("forward_smarts") or "").strip()


def _element_from_signature(signature: str) -> str:
    token = str(signature or "").split(":", 1)[0]
    token = re.sub(r"[^A-Za-z]", "", token)
    return token


def clear_atom_maps(mol: Chem.Mol) -> Chem.Mol:
    clean = Chem.Mol(mol)
    for atom in clean.GetAtoms():
        atom.SetAtomMapNum(0)
    return clean


def scaffold_key_from_component(component: str) -> tuple[str, str, bool]:
    mol = Chem.MolFromSmiles(component)
    if mol is None:
        raise ValueError("reactant component could not be parsed")
    clean = clear_atom_maps(mol)
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=clean, includeChirality=False)
    canonical = Chem.MolToSmiles(clean, canonical=True, isomericSmiles=False)
    return (
        (f"scaffold:{scaffold}", scaffold, False)
        if scaffold
        else (f"acyclic:{canonical}", canonical, True)
    )


def component_for_map(mapped_reaction: str, atom_map: int) -> tuple[str | None, int | None, int | None]:
    reactants, _products = split_reaction(mapped_reaction)
    for mol_index, component in enumerate(reactants):
        mol = Chem.MolFromSmiles(component)
        if mol is None:
            continue
        for atom in mol.GetAtoms():
            if int(atom.GetAtomMapNum() or 0) == int(atom_map):
                return component, mol_index, int(atom.GetIdx())
    return None, None, None


def reaction_role_profile(record: dict[str, Any]) -> dict[str, Any]:
    mapped = str(record.get("mapped_reaction") or "")
    base: dict[str, Any] = {
        "index": int(record.get("index", 0)),
        "eligible": False,
        "reason": "",
        "formed_pair": [],
        "formed_bond": "",
        "electrophile_map": None,
        "organoboron_map": None,
        "electrophile_component": None,
        "organoboron_component": None,
        "electrophile_mol_index": None,
        "organoboron_mol_index": None,
        "electrophile_local_index": None,
        "organoboron_local_index": None,
        "electrophile_scaffold_key": None,
        "organoboron_scaffold_key": None,
        "electrophile_scaffold": None,
        "organoboron_scaffold": None,
        "electrophile_acyclic_fallback": False,
        "organoboron_acyclic_fallback": False,
        "electrophile_lost": [],
        "organoboron_lost": [],
    }
    try:
        analysis = analyze_mapped_reaction(mapped, radius=1)
        formed = [row for row in analysis.get("events", []) if row.get("event") == "formed_bond"]
        if len(formed) != 1:
            base["reason"] = f"requires_exactly_one_new_mapped_bond_found_{len(formed)}"
            return base
        event = formed[0]
        pair = [int(value) for value in event.get("mapnums") or []]
        if len(pair) != 2:
            base["reason"] = "formed_bond_does_not_have_two_mapped_endpoints"
            return base
        base["formed_pair"] = pair
        base["formed_bond"] = str(event.get("bond") or "")

        reactant_mols, _product_mol, _ = parse_mapped_reaction(mapped)
        endpoint_symbols: dict[int, str] = {}
        for atom_map in pair:
            for mol, _map_to_idx in reactant_mols:
                atom = next(
                    (item for item in mol.GetAtoms() if int(item.GetAtomMapNum() or 0) == atom_map),
                    None,
                )
                if atom is not None:
                    endpoint_symbols[atom_map] = atom.GetSymbol()
                    break
        if any(endpoint_symbols.get(value) != "C" for value in pair):
            base["reason"] = f"requires_C_C_new_bond_found_{[endpoint_symbols.get(value) for value in pair]}"
            return base

        lost_by_center: dict[int, list[str]] = defaultdict(list)
        for row in analysis.get("events", []):
            if row.get("event") == "lost_unmapped_neighbor":
                center = int(row.get("center_mapnum") or 0)
                lost_by_center[center].append(_element_from_signature(str(row.get("neighbor_signature") or "")))
            elif row.get("event") == "broken_bond":
                maps = [int(value) for value in row.get("mapnums") or []]
                for center in pair:
                    if center not in maps:
                        continue
                    other = next((value for value in maps if value != center), None)
                    if other is None:
                        continue
                    for mol, _map_to_idx in reactant_mols:
                        atom = next(
                            (item for item in mol.GetAtoms() if int(item.GetAtomMapNum() or 0) == other),
                            None,
                        )
                        if atom is not None:
                            lost_by_center[center].append(atom.GetSymbol())
                            break

        electrophile_hits = [value for value in pair if set(lost_by_center[value]) & HALOGENS]
        organoboron_hits = [value for value in pair if "B" in set(lost_by_center[value])]
        if len(electrophile_hits) != 1:
            base["reason"] = f"requires_one_halide_losing_endpoint_found_{len(electrophile_hits)}"
            return base
        if len(organoboron_hits) != 1:
            base["reason"] = f"requires_one_boron_losing_endpoint_found_{len(organoboron_hits)}"
            return base
        electrophile = electrophile_hits[0]
        organoboron = organoboron_hits[0]
        if electrophile == organoboron:
            base["reason"] = "electrophile_and_organoboron_roles_collapsed"
            return base

        e_component, e_mol, e_local = component_for_map(mapped, electrophile)
        b_component, b_mol, b_local = component_for_map(mapped, organoboron)
        if not e_component or not b_component:
            base["reason"] = "role_component_lookup_failed"
            return base
        e_key, e_scaffold, e_acyclic = scaffold_key_from_component(e_component)
        b_key, b_scaffold, b_acyclic = scaffold_key_from_component(b_component)
        base.update(
            {
                "eligible": True,
                "reason": "eligible_single_C_C_halide_electrophile_and_organoboron",
                "electrophile_map": electrophile,
                "organoboron_map": organoboron,
                "electrophile_component": e_component,
                "organoboron_component": b_component,
                "electrophile_mol_index": e_mol,
                "organoboron_mol_index": b_mol,
                "electrophile_local_index": e_local,
                "organoboron_local_index": b_local,
                "electrophile_scaffold_key": e_key,
                "organoboron_scaffold_key": b_key,
                "electrophile_scaffold": e_scaffold,
                "organoboron_scaffold": b_scaffold,
                "electrophile_acyclic_fallback": e_acyclic,
                "organoboron_acyclic_fallback": b_acyclic,
                "electrophile_lost": sorted(set(lost_by_center[electrophile]) & HALOGENS),
                "organoboron_lost": ["B"],
            }
        )
        return base
    except Exception as exc:
        base["reason"] = f"analysis_error:{exc}"
        return base


def build_role_profiles(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [reaction_role_profile(record) for record in records]


def grouped_split(
    profiles: list[dict[str, Any]], test_fraction: float, seed: int
) -> tuple[set[int], set[int], set[str], set[str]]:
    eligible = [row for row in profiles if row["eligible"]]
    groups: dict[str, list[int]] = defaultdict(list)
    for row in eligible:
        groups[str(row["electrophile_scaffold_key"])].append(int(row["index"]))
    keys = list(groups)
    target = int(round(len(eligible) * test_fraction))
    best_keys: set[str] | None = None
    best_distance: int | None = None
    for attempt in range(2048):
        ordered = list(keys)
        random.Random(seed + attempt).shuffle(ordered)
        selected: set[str] = set()
        count = 0
        for key in ordered:
            size = len(groups[key])
            if count < target or abs(count + size - target) < abs(count - target):
                selected.add(key)
                count += size
            if count >= target:
                break
        distance = abs(count - target)
        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_keys = selected
        if distance == 0:
            break
    if best_keys is None:
        raise RuntimeError("grouped split failed")
    test_indices = {index for key in best_keys for index in groups[key]}
    all_indices = {int(row["index"]) for row in eligible}
    return all_indices - test_indices, test_indices, set(groups) - best_keys, best_keys


def subset_records(records: list[dict[str, Any]], indices: set[int]) -> list[dict[str, Any]]:
    return [row for row in records if int(row["index"]) in indices]


def _semantic_endpoint_order(row: dict[str, Any]) -> tuple[list[dict[str, Any]] | None, str]:
    endpoints = deepcopy(list(row.get("endpoints") or []))
    if len(endpoints) != 2:
        return None, "requires_two_rdchiral_endpoints"
    e_hits = []
    b_hits = []
    for position, endpoint in enumerate(endpoints):
        lost = {str(item.get("element") or "") for item in endpoint.get("lost_neighbors") or []}
        if lost & HALOGENS:
            e_hits.append(position)
        if "B" in lost:
            b_hits.append(position)
    if len(e_hits) != 1 or len(b_hits) != 1 or e_hits[0] == b_hits[0]:
        return None, f"semantic_role_alignment_failed_e{len(e_hits)}_b{len(b_hits)}"
    return [endpoints[e_hits[0]], endpoints[b_hits[0]]], "aligned_by_lost_halogen_and_boron"


def _significant(counter: Counter[str], total: int, minimum_fraction: float) -> list[str]:
    threshold = max(1, int(math.ceil(max(1, total) * minimum_fraction)))
    values = [key for key, count in counter.items() if count >= threshold]
    if not values and counter:
        values = [counter.most_common(1)[0][0]]
    order = {"C": 0, "c": 1, "Cl": 2, "Br": 3, "I": 4, "B": 5}
    return sorted(values, key=lambda value: (order.get(value, 99), value))


def _profile(rows: list[dict[str, Any]], position: int, alignment: str) -> dict[str, Any]:
    tokens: Counter[str] = Counter()
    lost_elements: Counter[str] = Counter()
    total = sum(int(row["support_count"]) for row in rows)
    for row in rows:
        weight = int(row["support_count"])
        endpoint = row["aligned_endpoints"][position] if alignment == "semantic" else row["endpoints"][position]
        tokens[str(endpoint.get("token") or "*")] += weight
        for item in endpoint.get("lost_neighbors") or []:
            lost_elements[str(item.get("element") or "")] += weight
    observed_tokens = _significant(tokens, total, 0.01)
    if alignment == "semantic" and position == 0:
        filtered_lost = Counter({key: value for key, value in lost_elements.items() if key in HALOGENS})
        observed_lost = _significant(filtered_lost, total, 0.005)
    elif alignment == "semantic" and position == 1:
        filtered_lost = Counter({"B": lost_elements.get("B", 0)})
        observed_lost = ["B"] if filtered_lost["B"] else []
    else:
        observed_lost = _significant(lost_elements, total, 0.005)
    return {
        "exact_tokens": [tokens.most_common(1)[0][0]],
        "observed_tokens": observed_tokens,
        "class_tokens": observed_tokens,
        "exact_lost": [lost_elements.most_common(1)[0][0]] if lost_elements else [],
        "observed_lost": observed_lost,
        "class_lost": observed_lost,
        "lost_bond": "SINGLE",
        "lost_support": round(sum(lost_elements.values()) / max(1, total), 6),
        "exact_context": [],
        "observed_context": [],
        "class_context": [],
        "context_bond": "SINGLE",
        "context_support": 0.0,
        "weighted_counts": {
            "center_tokens": dict(tokens),
            "lost_elements": dict(lost_elements),
        },
    }


def induce_parent(records: list[dict[str, Any]], *, alignment: str = "semantic") -> dict[str, Any]:
    if alignment not in {"semantic", "map_sort"}:
        raise ValueError(f"Unknown alignment: {alignment}")
    groups = build_weighted_rdchiral_groups(records)
    analyzed: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for group in groups:
        try:
            row = analyze_rdchiral_smarts_group(group)
            if str(row.get("formed_bond")) != "SINGLE":
                raise ValueError("requires_single_formed_bond")
            aligned, reason = _semantic_endpoint_order(row)
            if alignment == "semantic":
                if aligned is None:
                    raise ValueError(reason)
                row["aligned_endpoints"] = aligned
                row["alignment_reason"] = reason
            else:
                row["aligned_endpoints"] = deepcopy(row["endpoints"])
                row["alignment_reason"] = "existing_atom_map_dependent_sort"
            analyzed.append(row)
        except Exception as exc:
            rejected.append({**group, "reason": str(exc)})
    if not analyzed:
        raise RuntimeError("No RDChiral group satisfied the Suzuki analyzer")

    if alignment == "semantic":
        usable = analyzed
    else:
        semantic_usable = []
        for row in analyzed:
            aligned, _reason = _semantic_endpoint_order(row)
            if aligned is not None:
                semantic_usable.append(row)
        usable = semantic_usable
    endpoint_profiles = [_profile(usable, 0, alignment), _profile(usable, 1, alignment)]
    smarts, role_spec = _build_smarts(
        endpoint_profiles,
        "SINGLE",
        "observed",
        "observed",
        "observed",
        False,
    )
    total_weight = sum(int(group["support_count"]) for group in groups)
    usable_weight = sum(int(row["support_count"]) for row in usable)
    return {
        "candidate": {
            "id": f"Suzuki_RDChiral_parent_{alignment}",
            "smarts": smarts,
            "role_spec": role_spec,
            "evidence_support": round(usable_weight / max(1, total_weight), 6),
            "broadness_risk": _observed_risk(endpoint_profiles),
            "chemical_checks": compile_and_check(smarts),
            "role_alignment": alignment,
            "feature_roles": ROLE_NAMES,
        },
        "exact_group_count": len(groups),
        "analyzed_group_count": len(analyzed),
        "usable_group_count": len(usable),
        "rejected_group_count": len(rejected),
        "rejected_reaction_weight": sum(int(row.get("support_count", 0)) for row in rejected),
        "analysis_total_weight": total_weight,
        "usable_weight": usable_weight,
        "endpoint_profiles": endpoint_profiles,
        "rejected_groups": rejected,
    }


def evaluation_template(name: str, reaction_smarts: list[str]) -> ReactionTemplate:
    return ReactionTemplate(
        name=name,
        family="Suzuki",
        superfamily="derived_bond_formation",
        description="Evaluation-only Suzuki template with semantic two-carbon roles.",
        role_groups={
            "Electrophile_C": "FragmentA_ReactionCenter",
            "Organoboron_C": "FragmentB_ReactionCenter",
            "P_Electrophile_C": "P",
            "P_Organoboron_C": "P",
        },
        feature_roles=ROLE_NAMES,
        role_smarts={},
        reaction_smarts=reaction_smarts,
        required_new_bonds=1,
        tags=["experiment-only", "suzuki-semantic-role-contract"],
        bond_features={},
        angle_features={},
        matcher_status="implemented",
    )


def match_without_explicit_hydrogens(mapped_reaction: str, template: ReactionTemplate):
    try:
        reactants, product, _ = parse_mapped_reaction(mapped_reaction)
        clean_reactants = []
        for mol, _map_to_index in reactants:
            clean = Chem.RemoveHs(mol)
            clean_reactants.append(
                (
                    clean,
                    {
                        int(atom.GetAtomMapNum()): int(atom.GetIdx())
                        for atom in clean.GetAtoms()
                        if atom.GetAtomMapNum()
                    },
                )
            )
        clean_product = Chem.RemoveHs(product)
    except Exception as exc:
        return unmatched_instance(template, str(exc))
    formed = new_bond_maps(clean_reactants, clean_product)
    candidate = find_reaction_smarts_candidate(
        template.reaction_smarts,
        clean_reactants,
        clean_product,
        formed,
        max(1, int(template.required_new_bonds or 1)),
    )
    if candidate is None:
        return unmatched_instance(template, "No SMARTS candidate matched after explicit-H normalization.")
    return instantiate_generic_roles(template, clean_reactants, clean_product, formed, candidate)


def evaluate_smarts(
    records: list[dict[str, Any]],
    smarts_list: list[str],
    profiles_by_index: dict[int, dict[str, Any]],
    *,
    gate: bool,
    name: str,
    normalize_semantic_roles: bool = False,
    remove_explicit_hydrogens: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    template = evaluation_template(name, smarts_list)
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for record in records:
        index = int(record["index"])
        profile = profiles_by_index.get(index) or reaction_role_profile(record)
        instance = (
            match_without_explicit_hydrogens(str(record["mapped_reaction"]), template)
            if remove_explicit_hydrogens
            else match_generic_smarts_template(str(record["mapped_reaction"]), template)
        )
        matched = bool(instance.matched)
        domain_ok = bool(profile.get("eligible"))
        accepted = matched and (domain_ok if gate else True)
        predicted_e = instance.roles.get("Electrophile_C") if matched else None
        predicted_b = instance.roles.get("Organoboron_C") if matched else None
        center_complete = predicted_e is not None and predicted_b is not None
        formed_pair = {int(value) for value in profile.get("formed_pair") or []}
        center_correct = bool(
            center_complete
            and formed_pair
            and {int(predicted_e), int(predicted_b)} == formed_pair
        )
        raw_role_correct = bool(
            center_correct
            and domain_ok
            and int(predicted_e) == int(profile["electrophile_map"])
            and int(predicted_b) == int(profile["organoboron_map"])
        )
        normalized_role_correct = bool(accepted and center_correct and domain_ok)
        strict_success = raw_role_correct if not normalize_semantic_roles else normalized_role_correct
        source = record.get("source_row") or {}
        rows.append(
            {
                "index": index,
                "domain_ok": domain_ok,
                "domain_reason": profile.get("reason"),
                "matched": matched,
                "accepted": accepted,
                "center_correct": center_correct,
                "raw_role_order_correct": raw_role_correct,
                "normalized_role_complete": normalized_role_correct,
                "strict_success": bool(accepted and strict_success),
                "predicted_electrophile_map": predicted_e,
                "predicted_organoboron_map": predicted_b,
                "actual_electrophile_map": profile.get("electrophile_map"),
                "actual_organoboron_map": profile.get("organoboron_map"),
                "electrophile_scaffold_key": profile.get("electrophile_scaffold_key"),
                "organoboron_scaffold_key": profile.get("organoboron_scaffold_key"),
                "electrophile_lost": profile.get("electrophile_lost"),
                "yield": source.get("Yield (numerical)"),
                "temperature": source.get("Temperature"),
                "matched_smarts": instance.smarts_matches.get("generic_reaction_smarts") if matched else "",
                "failure_reason": "" if matched else instance.diagnostics.get("error", "unmatched"),
            }
        )
    elapsed = time.perf_counter() - started
    domain_rows = [row for row in rows if row["domain_ok"]]
    return {
        "name": name,
        "template_count": len(smarts_list),
        "total": len(rows),
        "domain_count": len(domain_rows),
        "matched": sum(bool(row["matched"]) for row in rows),
        "accepted": sum(bool(row["accepted"]) for row in rows),
        "center_correct": sum(bool(row["center_correct"]) for row in rows),
        "raw_role_order_correct": sum(bool(row["raw_role_order_correct"]) for row in rows),
        "normalized_role_complete": sum(bool(row["normalized_role_complete"]) for row in rows),
        "strict_success": sum(bool(row["strict_success"]) for row in rows),
        "raw_match_rate": ratio(sum(bool(row["matched"]) for row in rows), len(rows)),
        "accepted_rate": ratio(sum(bool(row["accepted"]) for row in rows), len(rows)),
        "domain_coverage": ratio(sum(bool(row["accepted"]) for row in domain_rows), len(domain_rows)),
        "center_success_rate": ratio(sum(bool(row["center_correct"] and row["accepted"]) for row in domain_rows), len(domain_rows)),
        "raw_role_success_rate": ratio(sum(bool(row["raw_role_order_correct"] and row["accepted"]) for row in domain_rows), len(domain_rows)),
        "normalized_role_rate": ratio(sum(bool(row["normalized_role_complete"]) for row in domain_rows), len(domain_rows)),
        "strict_success_rate": ratio(sum(bool(row["strict_success"]) for row in domain_rows), len(domain_rows)),
        "elapsed_seconds": round(elapsed, 6),
        "milliseconds_per_record": round(1000.0 * elapsed / max(1, len(rows)), 4),
        "accepted_indices": sorted(int(row["index"]) for row in rows if row["accepted"]),
        "strict_success_indices": sorted(int(row["index"]) for row in rows if row["strict_success"]),
    }, rows


def ratio(numerator: int | float, denominator: int | float) -> float:
    return round(float(numerator) / max(1.0, float(denominator)), 6)


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denominator
    return round(max(0.0, center - margin), 6), round(min(1.0, center + margin), 6)


def jaccard(left: Iterable[int], right: Iterable[int]) -> float:
    left_set, right_set = set(left), set(right)
    union = left_set | right_set
    return round(len(left_set & right_set) / len(union), 6) if union else 1.0


def sample_grouped_fraction(
    train_profiles: list[dict[str, Any]], fraction: float, seed: int
) -> set[int]:
    groups: dict[str, list[int]] = defaultdict(list)
    for row in train_profiles:
        groups[str(row["electrophile_scaffold_key"])].append(int(row["index"]))
    if fraction >= 1.0:
        return {index for values in groups.values() for index in values}
    target = int(round(sum(len(values) for values in groups.values()) * fraction))
    keys = list(groups)
    best: set[str] | None = None
    best_distance: int | None = None
    for attempt in range(512):
        ordered = list(keys)
        random.Random(seed + attempt).shuffle(ordered)
        chosen: set[str] = set()
        count = 0
        for key in ordered:
            size = len(groups[key])
            if count < target or abs(count + size - target) < abs(count - target):
                chosen.add(key)
                count += size
            if count >= target:
                break
        distance = abs(count - target)
        if best_distance is None or distance < best_distance:
            best_distance = distance
            best = chosen
        if distance == 0:
            break
    if best is None:
        raise RuntimeError("grouped subsampling failed")
    return {index for key in best for index in groups[key]}


def setup_matplotlib() -> Any:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    return plt


def add_bar_labels(ax: Any, fmt: str = "{:.1f}") -> None:
    for container in ax.containers:
        try:
            labels = [fmt.format(float(bar.get_height())) for bar in container]
            ax.bar_label(container, labels=labels, padding=3, fontsize=8)
        except Exception:
            continue
