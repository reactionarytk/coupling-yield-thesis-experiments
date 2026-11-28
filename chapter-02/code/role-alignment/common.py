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
if not (PLATFORM_ROOT / "backend").is_dir() and (HERE / "runtime" / "backend").is_dir():
    PLATFORM_ROOT = HERE / "runtime"
BACKEND_ROOT = PLATFORM_ROOT / "backend"
ADDON_ROOT = PLATFORM_ROOT / "parent-template-distillation-addon"
for import_root in (BACKEND_ROOT, ADDON_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from app.domain.template_models import ReactionTemplate, unmatched_instance  # noqa: E402
from app.matchers.common import new_bond_maps, parse_mapped_reaction  # noqa: E402
from app.matchers.generic_smarts import (  # noqa: E402
    find_reaction_smarts_candidate,
    instantiate_generic_roles,
    match_generic_smarts_template,
)
from parent_distiller.graph_lattice import _build_smarts, _observed_risk  # noqa: E402
from parent_distiller.rdchiral_group_distiller import (  # noqa: E402
    analyze_rdchiral_smarts_group,
    build_weighted_rdchiral_groups,
)


SOURCE_PATHS = {
    "Heck": ADDON_ROOT
    / "workspace/distillations/rdchiral__RDChiral_Group_Weighted_20260803_094048_b2085e/source_extraction_evidence.json",
    "Suzuki": PLATFORM_ROOT
    / "experiments/suzuki_parent_validation/results/source_extraction_evidence.json",
}
RESULTS = HERE / "results"
TOKEN_ORDER = {
    symbol: index
    for index, symbol in enumerate(
        ["B", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I", "c", "n", "o", "p", "s", "*"]
    )
}
BOND_ORDER = {"DOUBLE": 0, "TRIPLE": 1, "AROMATIC": 2, "SINGLE": 3}
CANDIDATE_CONFIGS = {
    "strict": {"mode": "exact", "include_context": True, "remove_lost": False},
    "balanced": {"mode": "observed", "include_context": True, "remove_lost": False},
    "no_context": {"mode": "observed", "include_context": False, "remove_lost": False},
    "no_lost": {"mode": "observed", "include_context": True, "remove_lost": True},
    "center_only": {"mode": "observed", "include_context": False, "remove_lost": True},
}


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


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


def dump_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def serialize_cell(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple, set)):
        return json.dumps(json_safe(value), ensure_ascii=False, separators=(",", ":"))
    return "" if value is None else value


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: serialize_cell(row.get(key)) for key in fields})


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
    return 1.0 if not union else round(len(left_set & right_set) / len(union), 6)


def load_records(family: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    report = load_json(SOURCE_PATHS[family])
    records = [
        row
        for row in report.get("records", [])
        if row.get("status") == "succeeded"
        and row.get("mapped_reaction")
        and row.get("diagnostics", {}).get("rdchiral", {}).get("forward_smarts")
    ]
    return report, records


def canonical_rdchiral_smarts(record: dict[str, Any]) -> str:
    payload = record.get("diagnostics", {}).get("rdchiral", {})
    return str(payload.get("canonical_forward_smarts") or payload.get("forward_smarts") or "").strip()


def atom_token(atom: Chem.Atom) -> str:
    symbol = atom.GetSymbol()
    return symbol.lower() if atom.GetIsAromatic() else symbol


def bond_token(bond: Chem.Bond) -> str:
    return str(bond.GetBondType()).upper()


def clear_atom_maps(mol: Chem.Mol) -> Chem.Mol:
    clean = Chem.Mol(mol)
    for atom in clean.GetAtoms():
        atom.SetAtomMapNum(0)
    return clean


def split_reaction(reaction: str) -> tuple[str, str, str]:
    # Dative bonds use "->" inside a SMILES and are not reaction separators.
    fields = re.split(r"(?<!-)>", reaction.strip())
    if len(fields) != 3:
        raise ValueError("reaction_format_expected")
    return fields[0], fields[1], fields[2]


def scaffold_key(component_smiles: str) -> tuple[str, str, bool]:
    mol = Chem.MolFromSmiles(component_smiles)
    if mol is None:
        raise ValueError("component could not be parsed for scaffold grouping")
    clean = clear_atom_maps(mol)
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=clean, includeChirality=False)
    canonical = Chem.MolToSmiles(clean, canonical=True, isomericSmiles=False)
    if scaffold:
        return f"scaffold:{scaffold}", scaffold, False
    return f"acyclic:{canonical}", canonical, True


def endpoint_feature_tokens(endpoint: dict[str, Any]) -> set[str]:
    features = {f"CENTER={endpoint.get('token') or '*'}"}
    lost = list(endpoint.get("lost_neighbors") or [])
    if lost:
        features.add("LOST_PRESENT")
        for item in lost:
            features.add(f"LOST={item.get('element')}:{item.get('bond')}")
    else:
        features.add("LOST_NONE")
    context = endpoint.get("context")
    if context:
        features.add("CONTEXT_PRESENT")
        features.add(f"CONTEXT={context.get('token')}:{context.get('bond')}")
    else:
        features.add("CONTEXT_NONE")
    return features


def endpoint_canonical_key(endpoint: dict[str, Any]) -> tuple[Any, ...]:
    lost = tuple(
        sorted(
            (
                TOKEN_ORDER.get(str(item.get("element")), 999),
                str(item.get("element")),
                str(item.get("bond")),
            )
            for item in endpoint.get("lost_neighbors") or []
        )
    )
    context = endpoint.get("context") or {}
    return (
        0 if not lost else 1,
        lost,
        TOKEN_ORDER.get(str(endpoint.get("token")), 999),
        str(endpoint.get("token")),
        BOND_ORDER.get(str(context.get("bond")), 9),
        TOKEN_ORDER.get(str(context.get("token")), 999),
        str(context.get("token") or ""),
    )


def technical_profile(record: dict[str, Any]) -> dict[str, Any]:
    base: dict[str, Any] = {
        "index": int(record["index"]),
        "reaction": record.get("reaction"),
        "mapped_reaction": record.get("mapped_reaction"),
        "parse_ok": False,
        "reason": "",
        "new_bond_count": 0,
        "formed_pairs": [],
        "formed_bond": None,
        "single_form": False,
        "canonical_endpoints": [],
        "canonical_role0_scaffold_key": None,
        "canonical_role1_scaffold_key": None,
    }
    try:
        mapped = str(record.get("mapped_reaction") or "")
        reactants, product, product_map = parse_mapped_reaction(mapped)
        formed = sorted(sorted(int(value) for value in pair) for pair in new_bond_maps(reactants, product))
        base["parse_ok"] = True
        base["new_bond_count"] = len(formed)
        base["formed_pairs"] = formed
        if len(formed) != 1:
            base["reason"] = f"technical_event_count_{len(formed)}"
            return base
        product_bonds: dict[tuple[int, int], str] = {}
        for bond in product.GetBonds():
            left = int(bond.GetBeginAtom().GetAtomMapNum() or 0)
            right = int(bond.GetEndAtom().GetAtomMapNum() or 0)
            if left > 0 and right > 0:
                product_bonds[tuple(sorted((left, right)))] = bond_token(bond)
        components = mapped.split(">>", 1)[0].split(".")
        endpoints: list[dict[str, Any]] = []
        for atom_map in formed[0]:
            located: tuple[int, Chem.Mol, Chem.Atom] | None = None
            for mol_index, (mol, map_to_index) in enumerate(reactants):
                if atom_map in map_to_index:
                    located = (mol_index, mol, mol.GetAtomWithIdx(map_to_index[atom_map]))
                    break
            if located is None:
                raise ValueError(f"formed endpoint map {atom_map} missing from reactants")
            mol_index, _mol, atom = located
            lost: list[dict[str, str]] = []
            removed: list[dict[str, str]] = []
            changed: list[dict[str, str]] = []
            contexts: list[dict[str, Any]] = []
            for bond in atom.GetBonds():
                neighbor = bond.GetOtherAtom(atom)
                if int(neighbor.GetAtomicNum()) == 1:
                    continue
                neighbor_map = int(neighbor.GetAtomMapNum() or 0)
                key = tuple(sorted((atom_map, neighbor_map))) if neighbor_map > 0 else None
                before_bond = bond_token(bond)
                after_bond = product_bonds.get(key) if neighbor_map in product_map else None
                if after_bond != before_bond:
                    edit = {"element": atom_token(neighbor), "bond": before_bond}
                    lost.append(edit)
                    if after_bond is None:
                        removed.append(edit)
                    else:
                        changed.append({**edit, "after": after_bond})
                elif neighbor_map not in formed[0]:
                    contexts.append(
                        {
                            "map": neighbor_map,
                            "token": atom_token(neighbor),
                            "bond": before_bond,
                        }
                    )
            contexts.sort(
                key=lambda item: (
                    BOND_ORDER.get(str(item["bond"]), 9),
                    TOKEN_ORDER.get(str(item["token"]), 999),
                    str(item["token"]),
                    int(item["map"]),
                )
            )
            component = components[mol_index]
            scaf_key, scaf, acyclic = scaffold_key(component)
            endpoints.append(
                {
                    "map": atom_map,
                    "token": atom_token(atom),
                    "lost_neighbors": sorted(lost, key=lambda item: (item["element"], item["bond"])),
                    "removed_neighbors": removed,
                    "changed_neighbors": changed,
                    "retained_neighbors": contexts,
                    "atom_properties": {
                        "aromatic": atom.GetIsAromatic(),
                        "hybridization": str(atom.GetHybridization()),
                        "charge": atom.GetFormalCharge(),
                    },
                    "context": contexts[0] if contexts else None,
                    "component_index": mol_index,
                    "component": component,
                    "scaffold_key": scaf_key,
                    "scaffold": scaf,
                    "acyclic_fallback": acyclic,
                }
            )
        endpoints.sort(key=endpoint_canonical_key)
        base.update(
            {
                "single_form": True,
                "reason": "technical_single_formed_bond",
                "canonical_endpoints": endpoints,
                "formed_bond": product_bonds[tuple(formed[0])],
                "canonical_role0_scaffold_key": endpoints[0]["scaffold_key"],
                "canonical_role1_scaffold_key": endpoints[1]["scaffold_key"],
            }
        )
        return base
    except Exception as exc:
        base["reason"] = f"technical_parse_error:{exc}"
        return base


def build_technical_profiles(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [technical_profile(record) for record in records]


def grouped_split(
    records: list[dict[str, Any]],
    profiles_by_index: dict[int, dict[str, Any]],
    test_fraction: float,
    seed: int,
    *,
    scaffold_field: str = "canonical_role0_scaffold_key",
) -> tuple[set[int], set[int], set[str], set[str]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for record in records:
        index = int(record["index"])
        profile = profiles_by_index[index]
        key = profile.get(scaffold_field)
        if not key:
            key = f"technical-residual:{index}"
        groups[str(key)].append(index)
    target = int(round(len(records) * test_fraction))
    keys = list(groups)
    best: tuple[int, set[str]] | None = None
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
        if best is None or distance < best[0]:
            best = (distance, selected)
        if distance == 0:
            break
    if best is None:
        raise RuntimeError("grouped split failed")
    test_groups = best[1]
    test_indices = {idx for key in test_groups for idx in groups[key]}
    all_indices = {int(record["index"]) for record in records}
    return all_indices - test_indices, test_indices, set(groups) - test_groups, test_groups


def subset_records(records: list[dict[str, Any]], indices: set[int]) -> list[dict[str, Any]]:
    return [record for record in records if int(record["index"]) in indices]


def _prototype(rows: list[dict[str, Any]], assignments: list[int], role: int) -> dict[str, float]:
    counts: Counter[str] = Counter()
    total = 0
    for row, swap in zip(rows, assignments):
        position = role ^ int(swap)
        weight = int(row["support_count"])
        total += weight
        for token in endpoint_feature_tokens(row["endpoints"][position]):
            counts[token] += weight
    return {token: round(count / max(1, total), 8) for token, count in counts.items()}


def _weighted_jaccard(features: set[str], prototype: dict[str, float]) -> float:
    keys = set(features) | {token for token, probability in prototype.items() if probability >= 0.01}
    numerator = 0.0
    denominator = 0.0
    for token in keys:
        left = 1.0 if token in features else 0.0
        right = float(prototype.get(token, 0.0))
        numerator += min(left, right)
        denominator += max(left, right)
    return numerator / max(1e-12, denominator)


def fit_role_model(rows: list[dict[str, Any]], max_iterations: int = 50) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not rows:
        raise ValueError("role alignment requires at least one analyzed exact-template group")
    assignments = [0 if endpoint_canonical_key(row["endpoints"][0]) <= endpoint_canonical_key(row["endpoints"][1]) else 1 for row in rows]
    iterations = 0
    for iterations in range(1, max_iterations + 1):
        prototypes = [_prototype(rows, assignments, 0), _prototype(rows, assignments, 1)]
        updated: list[int] = []
        for row in rows:
            feature0 = endpoint_feature_tokens(row["endpoints"][0])
            feature1 = endpoint_feature_tokens(row["endpoints"][1])
            direct = _weighted_jaccard(feature0, prototypes[0]) + _weighted_jaccard(feature1, prototypes[1])
            swapped = _weighted_jaccard(feature1, prototypes[0]) + _weighted_jaccard(feature0, prototypes[1])
            if math.isclose(direct, swapped, abs_tol=1e-12):
                updated.append(0 if endpoint_canonical_key(row["endpoints"][0]) <= endpoint_canonical_key(row["endpoints"][1]) else 1)
            else:
                updated.append(0 if direct > swapped else 1)
        if updated == assignments:
            break
        assignments = updated
    prototypes = [_prototype(rows, assignments, 0), _prototype(rows, assignments, 1)]

    def prototype_key(prototype: dict[str, float]) -> tuple[tuple[str, float], ...]:
        return tuple(sorted((token, round(probability, 4)) for token, probability in prototype.items() if probability >= 0.05))

    def prototype_order_key(prototype: dict[str, float]) -> tuple[Any, ...]:
        lost_present = float(prototype.get("LOST_PRESENT", 0.0)) >= 0.50
        lost_elements = []
        center_elements = []
        context_tokens = []
        for token, probability in prototype.items():
            if float(probability) < 0.01:
                continue
            if token.startswith("LOST="):
                element = token.split("=", 1)[1].split(":", 1)[0]
                lost_elements.append((TOKEN_ORDER.get(element, 999), element))
            elif token.startswith("CENTER="):
                element = token.split("=", 1)[1]
                center_elements.append((TOKEN_ORDER.get(element, 999), element))
            elif token.startswith("CONTEXT="):
                value = token.split("=", 1)[1]
                element, _, bond = value.partition(":")
                context_tokens.append(
                    (BOND_ORDER.get(bond, 9), TOKEN_ORDER.get(element, 999), element, bond)
                )
        return (
            1 if lost_present else 0,
            tuple(sorted(lost_elements)),
            tuple(sorted(center_elements)),
            tuple(sorted(context_tokens)),
        )

    if prototype_order_key(prototypes[1]) < prototype_order_key(prototypes[0]):
        assignments = [1 - value for value in assignments]
        prototypes = [prototypes[1], prototypes[0]]

    aligned: list[dict[str, Any]] = []
    margins: list[float] = []
    ambiguous_weight = 0
    total_weight = 0
    for row, swap in zip(rows, assignments):
        copy = deepcopy(row)
        if swap:
            copy["endpoints"] = [copy["endpoints"][1], copy["endpoints"][0]]
        feature0 = endpoint_feature_tokens(copy["endpoints"][0])
        feature1 = endpoint_feature_tokens(copy["endpoints"][1])
        direct = _weighted_jaccard(feature0, prototypes[0]) + _weighted_jaccard(feature1, prototypes[1])
        swapped_score = _weighted_jaccard(feature1, prototypes[0]) + _weighted_jaccard(feature0, prototypes[1])
        margin = abs(direct - swapped_score)
        copy["role_alignment_swap"] = bool(swap)
        copy["role_alignment_margin"] = round(margin, 8)
        aligned.append(copy)
        weight = int(copy["support_count"])
        total_weight += weight
        margins.extend([margin] * weight)
        if margin < 0.05:
            ambiguous_weight += weight
    model = {
        "algorithm": "unordered_endpoint_weighted_alternating_alignment_v1",
        "iterations": iterations,
        "prototype_probabilities": prototypes,
        "prototype_signatures": [prototype_key(item) for item in prototypes],
        "prototype_order_keys": [prototype_order_key(item) for item in prototypes],
        "ambiguity_margin_threshold": 0.05,
        "ambiguous_training_weight": ambiguous_weight,
        "training_weight": total_weight,
        "ambiguous_training_rate": ratio(ambiguous_weight, total_weight),
        "margin_mean": round(sum(margins) / max(1, len(margins)), 8),
        "family_chemistry_rules_used": False,
    }
    return model, aligned


def align_endpoint_pair(endpoints: list[dict[str, Any]], model: dict[str, Any]) -> tuple[list[dict[str, Any]], float, bool]:
    if len(endpoints) != 2:
        return endpoints, 0.0, True
    prototypes = list(model["prototype_probabilities"])
    feature0 = endpoint_feature_tokens(endpoints[0])
    feature1 = endpoint_feature_tokens(endpoints[1])
    direct = _weighted_jaccard(feature0, prototypes[0]) + _weighted_jaccard(feature1, prototypes[1])
    swapped = _weighted_jaccard(feature1, prototypes[0]) + _weighted_jaccard(feature0, prototypes[1])
    margin = abs(direct - swapped)
    if math.isclose(direct, swapped, abs_tol=1e-12):
        swap = endpoint_canonical_key(endpoints[1]) < endpoint_canonical_key(endpoints[0])
    else:
        swap = swapped > direct
    ordered = [endpoints[1], endpoints[0]] if swap else list(endpoints)
    return ordered, round(margin, 8), margin < float(model.get("ambiguity_margin_threshold", 0.05))


def significant(counter: Counter[str], total_weight: int, minimum_fraction: float) -> list[str]:
    threshold = max(1, int(math.ceil(max(1, total_weight) * minimum_fraction)))
    selected = [value for value, count in counter.items() if count >= threshold]
    if not selected and counter:
        selected = [counter.most_common(1)[0][0]]
    return sorted(selected, key=lambda value: (TOKEN_ORDER.get(value, 999), value))


def aggregate_endpoint(rows: list[dict[str, Any]], position: int) -> dict[str, Any]:
    centers: Counter[str] = Counter()
    lost_elements: Counter[str] = Counter()
    lost_bonds: Counter[str] = Counter()
    contexts: Counter[str] = Counter()
    context_bonds: Counter[str] = Counter()
    lost_weight = 0
    context_weight = 0
    total_weight = sum(int(row["support_count"]) for row in rows)
    for row in rows:
        weight = int(row["support_count"])
        endpoint = row["endpoints"][position]
        centers[str(endpoint["token"])] += weight
        lost = list(endpoint.get("lost_neighbors") or [])
        if lost:
            lost_weight += weight
            for item in lost:
                lost_elements[str(item["element"])] += weight
                lost_bonds[str(item["bond"])] += weight
        context = endpoint.get("context")
        if context:
            context_weight += weight
            contexts[str(context["token"])] += weight
            context_bonds[str(context["bond"])] += weight
    observed_tokens = significant(centers, total_weight, 0.01)
    lost_presence_rate = lost_weight / max(1, total_weight)
    observed_lost = (
        significant(lost_elements, total_weight, 0.01) if lost_presence_rate >= 0.50 else []
    )
    observed_context = significant(contexts, total_weight, 0.01)
    return {
        "exact_tokens": [centers.most_common(1)[0][0]],
        "observed_tokens": observed_tokens,
        "class_tokens": observed_tokens,
        "exact_lost": (
            [lost_elements.most_common(1)[0][0]]
            if lost_elements and lost_presence_rate >= 0.50
            else []
        ),
        "observed_lost": observed_lost,
        "class_lost": observed_lost,
        "lost_bond": lost_bonds.most_common(1)[0][0] if lost_bonds else "SINGLE",
        "lost_support": round(lost_weight / max(1, total_weight), 6),
        "exact_context": [contexts.most_common(1)[0][0]] if contexts else [],
        "observed_context": observed_context,
        "class_context": observed_context,
        "context_bond": context_bonds.most_common(1)[0][0] if context_bonds else "SINGLE",
        "context_support": round(context_weight / max(1, total_weight), 6),
        "weighted_counts": {
            "center_tokens": dict(centers),
            "lost_elements": dict(lost_elements),
            "context_tokens": dict(contexts),
        },
    }


def build_candidates(endpoint_profiles: list[dict[str, Any]], formed_bond: str) -> dict[str, dict[str, Any]]:
    candidates: dict[str, dict[str, Any]] = {}
    for name, config in CANDIDATE_CONFIGS.items():
        profiles = deepcopy(endpoint_profiles)
        if config["remove_lost"]:
            for profile in profiles:
                for field in ("exact_lost", "observed_lost", "class_lost"):
                    profile[field] = []
                profile["lost_support"] = 0.0
        smarts, role_spec = _build_smarts(
            profiles,
            formed_bond,
            str(config["mode"]),
            str(config["mode"]),
            str(config["mode"]),
            bool(config["include_context"]),
        )
        candidates[name] = {
            "id": f"family_conditioned_{name}",
            "smarts": smarts,
            "role_spec": role_spec,
            "broadness_risk": _observed_risk(profiles),
            "evidence_retention": int(not config["remove_lost"]) + int(bool(config["include_context"])),
            "config": config,
        }
    return candidates


def induce(records: list[dict[str, Any]]) -> dict[str, Any]:
    groups = build_weighted_rdchiral_groups(records)
    analyzed: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for group in groups:
        try:
            analyzed.append(analyze_rdchiral_smarts_group(group))
        except Exception as exc:
            rejected.append({**group, "reason": str(exc)})
    if not analyzed:
        raise RuntimeError("no training RDChiral group could be analyzed")
    signature_counts: Counter[str] = Counter()
    for row in analyzed:
        signature_counts[str(row["generic_edit_signature"])] += int(row["support_count"])
    main_signature, main_weight = signature_counts.most_common(1)[0]
    main_rows = [row for row in analyzed if str(row["generic_edit_signature"]) == main_signature]
    role_model, aligned_rows = fit_role_model(main_rows)
    endpoint_profiles = [aggregate_endpoint(aligned_rows, 0), aggregate_endpoint(aligned_rows, 1)]
    atom_map_rows = deepcopy(main_rows)
    for row in atom_map_rows:
        row["endpoints"] = sorted(row["endpoints"], key=lambda endpoint: int(endpoint.get("map") or 0))
    atom_map_profiles = [aggregate_endpoint(atom_map_rows, 0), aggregate_endpoint(atom_map_rows, 1)]
    formed_counts: Counter[str] = Counter()
    for row in aligned_rows:
        formed_counts[str(row["formed_bond"])] += int(row["support_count"])
    formed_bond = formed_counts.most_common(1)[0][0]
    candidates = build_candidates(endpoint_profiles, formed_bond)
    atom_map_parent = build_candidates(atom_map_profiles, formed_bond)["balanced"]
    total_weight = sum(int(group["support_count"]) for group in groups)
    return {
        "method": "family_conditioned_rdchiral_parent_v2",
        "family_chemistry_rules_used": False,
        "exact_group_count": len(groups),
        "analyzed_group_count": len(analyzed),
        "rejected_group_count": len(rejected),
        "rejected_weight": sum(int(row["support_count"]) for row in rejected),
        "main_signature": main_signature,
        "main_weight": main_weight,
        "total_weight": total_weight,
        "main_support_rate": ratio(main_weight, total_weight),
        "signature_counts": dict(signature_counts),
        "formed_bond": formed_bond,
        "role_model": role_model,
        "endpoint_profiles": endpoint_profiles,
        "candidates": candidates,
        "atom_map_parent": atom_map_parent,
        "rejected_groups": rejected,
    }


def core_template(name: str, family_metadata: str, reaction_smarts: list[str]) -> ReactionTemplate:
    return ReactionTemplate(
        name=name,
        family=family_metadata,
        superfamily="derived_bond_formation",
        description="Family-conditioned parent learned without family-specific chemistry gates.",
        role_groups={
            "Core_A_1": "FragmentA_ReactionCenter",
            "Core_B_1": "FragmentB_ReactionCenter",
            "P_Core_A_1": "P",
            "P_Core_B_1": "P",
        },
        feature_roles=["Core_A_1", "Core_B_1", "P_Core_A_1", "P_Core_B_1"],
        role_smarts={},
        reaction_smarts=reaction_smarts,
        required_new_bonds=1,
        tags=["family-conditioned", "no-family-chemistry-gate", "generic-core-roles"],
        bond_features={},
        angle_features={},
        matcher_status="implemented",
    )


def match_without_explicit_hydrogens(mapped_reaction: str, template: ReactionTemplate):
    try:
        reactants, product, _product_map = parse_mapped_reaction(mapped_reaction)
        clean_reactants = []
        for mol, _map_to_idx in reactants:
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
    required = max(1, int(template.required_new_bonds or 1))
    if len(formed) < required:
        return unmatched_instance(template, "Not enough newly formed mapped bonds were detected.")
    candidate = find_reaction_smarts_candidate(
        template.reaction_smarts, clean_reactants, clean_product, formed, required
    )
    if candidate is None:
        return unmatched_instance(template, "No reaction SMARTS candidate matched after explicit-H normalization.")
    return instantiate_generic_roles(template, clean_reactants, clean_product, formed, candidate)


def analyze_record_signature(record: dict[str, Any], cache: dict[str, str]) -> str:
    key = canonical_rdchiral_smarts(record)
    if key in cache:
        return cache[key]
    payload = record.get("diagnostics", {}).get("rdchiral", {})
    group = {
        "group_id": "evaluation_group",
        "canonical_forward_smarts": key,
        "forward_smarts": str(payload.get("forward_smarts") or key),
        "platform_forward_smarts": str(payload.get("platform_forward_smarts") or ""),
        "support_count": 1,
        "reaction_indices": [int(record["index"])],
        "representative_index": int(record["index"]),
        "quality": payload.get("quality") or {},
    }
    try:
        signature = str(analyze_rdchiral_smarts_group(group)["generic_edit_signature"])
    except Exception:
        signature = "UNANALYZABLE_RDCHIRAL_GROUP"
    cache[key] = signature
    return signature


def evaluate_templates(
    records: list[dict[str, Any]],
    smarts_list: list[str],
    family_metadata: str,
    role_model: dict[str, Any],
    main_signature: str,
    profiles_by_index: dict[int, dict[str, Any]],
    name: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    template = core_template(name, family_metadata, smarts_list)
    rows: list[dict[str, Any]] = []
    signature_cache: dict[str, str] = {}
    started = time.perf_counter()
    for record in records:
        index = int(record["index"])
        profile = profiles_by_index[index]
        instance = match_without_explicit_hydrogens(str(record["mapped_reaction"]), template)
        matched = bool(instance.matched)
        predicted_a = instance.roles.get("Core_A_1") if matched else None
        predicted_b = instance.roles.get("Core_B_1") if matched else None
        aligned_endpoints: list[dict[str, Any]] = []
        role_margin = 0.0
        role_ambiguous = True
        if profile.get("single_form"):
            aligned_endpoints, role_margin, role_ambiguous = align_endpoint_pair(
                list(profile["canonical_endpoints"]), role_model
            )
        formed_pair = set(profile.get("formed_pairs", [[]])[0]) if profile.get("single_form") else set()
        predicted_pair = (
            {int(predicted_a), int(predicted_b)}
            if predicted_a is not None and predicted_b is not None
            else set()
        )
        center_correct = bool(profile.get("single_form") and predicted_pair == formed_pair)
        role_order_correct = bool(
            center_correct
            and aligned_endpoints
            and int(predicted_a) == int(aligned_endpoints[0]["map"])
            and int(predicted_b) == int(aligned_endpoints[1]["map"])
        )
        signature = analyze_record_signature(record, signature_cache)
        main_event = signature == main_signature
        strict_success = bool(matched and center_correct and role_order_correct)
        rows.append(
            {
                "index": index,
                "single_form": bool(profile.get("single_form")),
                "new_bond_count": int(profile.get("new_bond_count") or 0),
                "learned_main_event": main_event,
                "generic_edit_signature": signature,
                "matched": matched,
                "center_correct": center_correct,
                "role_order_correct": role_order_correct,
                "role_alignment_margin": role_margin,
                "role_alignment_ambiguous": role_ambiguous,
                "strict_success": strict_success,
                "predicted_role0": predicted_a,
                "predicted_role1": predicted_b,
                "actual_role0": aligned_endpoints[0]["map"] if aligned_endpoints else None,
                "actual_role1": aligned_endpoints[1]["map"] if aligned_endpoints else None,
                "canonical_role0_scaffold_key": profile.get("canonical_role0_scaffold_key"),
                "matched_smarts": instance.smarts_matches.get("generic_reaction_smarts") if matched else "",
                "failure_reason": "" if matched else instance.diagnostics.get("error", "unmatched"),
            }
        )
    elapsed = time.perf_counter() - started
    total = len(rows)
    main_rows = [row for row in rows if row["learned_main_event"]]
    single_rows = [row for row in rows if row["single_form"]]
    strict = sum(bool(row["strict_success"]) for row in rows)
    lower, upper = wilson_interval(strict, total)
    metrics = {
        "name": name,
        "template_count": len(smarts_list),
        "all_technical_success_total": total,
        "single_formed_bond_count": len(single_rows),
        "learned_main_event_count": len(main_rows),
        "matched": sum(bool(row["matched"]) for row in rows),
        "center_correct": sum(bool(row["center_correct"]) for row in rows),
        "role_order_correct": sum(bool(row["role_order_correct"]) for row in rows),
        "strict_success": strict,
        "match_rate_all": ratio(sum(bool(row["matched"]) for row in rows), total),
        "center_rate_all": ratio(sum(bool(row["center_correct"]) for row in rows), total),
        "role_rate_all": ratio(sum(bool(row["role_order_correct"]) for row in rows), total),
        "strict_rate_all": ratio(strict, total),
        "strict_rate_single_form": ratio(sum(bool(row["strict_success"]) for row in single_rows), len(single_rows)),
        "strict_rate_main_event": ratio(sum(bool(row["strict_success"]) for row in main_rows), len(main_rows)),
        "ambiguous_role_rate_single_form": ratio(sum(bool(row["role_alignment_ambiguous"]) for row in single_rows), len(single_rows)),
        "wilson_95_all": [lower, upper],
        "elapsed_seconds": round(elapsed, 6),
        "milliseconds_per_record": round(1000.0 * elapsed / max(1, total), 4),
        "matched_indices": sorted(int(row["index"]) for row in rows if row["matched"]),
        "strict_success_indices": sorted(int(row["index"]) for row in rows if row["strict_success"]),
        "metric_policy": "No family-specific chemistry gate; denominator is every mapped+RDChiral technical-success record in the frozen split.",
    }
    return metrics, rows


def candidate_selection_key(metrics: dict[str, Any], candidate: dict[str, Any]) -> tuple[float, float, float, int]:
    return (
        float(metrics["strict_rate_all"]),
        float(metrics["role_rate_all"]),
        -float(candidate.get("broadness_risk", 1.0)),
        -len(str(candidate["smarts"])),
    )


def prototype_jaccard(left: dict[str, Any], right: dict[str, Any]) -> float:
    scores = []
    for left_proto, right_proto in zip(left["prototype_probabilities"], right["prototype_probabilities"]):
        left_tokens = {token for token, value in left_proto.items() if float(value) >= 0.05}
        right_tokens = {token for token, value in right_proto.items() if float(value) >= 0.05}
        union = left_tokens | right_tokens
        scores.append(1.0 if not union else len(left_tokens & right_tokens) / len(union))
    return round(sum(scores) / max(1, len(scores)), 6)
