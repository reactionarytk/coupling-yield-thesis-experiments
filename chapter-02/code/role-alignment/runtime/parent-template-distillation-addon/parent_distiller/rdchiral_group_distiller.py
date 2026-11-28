from __future__ import annotations

import json
import math
import re
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rdkit import Chem
from rdkit.Chem import rdChemReactions

from .config import DISTILLATION_ROOT, safe_id
from .distiller import (
    build_template,
    evaluate_candidate,
    infer_family,
    public_candidate,
    successful_records,
    utc_now,
    write_csv,
)
from .graph_lattice import _build_smarts, _observed_risk


ARTIFACT_FILENAMES = {
    "report": "distillation_report.json",
    "source_evidence": "source_extraction_evidence.json",
    "template_package": "parent_template_package.json",
    "candidate_scores": "candidate_scores.csv",
    "residual_records": "residual_records.csv",
    "rdchiral_groups": "rdchiral_weighted_groups.csv",
    "group_validation": "rdchiral_group_validation.csv",
}


def _rdchiral_payload(record: dict[str, Any]) -> dict[str, Any]:
    payload = record.get("diagnostics", {}).get("rdchiral", {})
    return payload if isinstance(payload, dict) else {}


def _canonical_group_key(record: dict[str, Any]) -> str:
    payload = _rdchiral_payload(record)
    value = payload.get("canonical_forward_smarts") or payload.get("forward_smarts")
    return str(value or "").strip()


def build_weighted_rdchiral_groups(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        key = _canonical_group_key(record)
        if key:
            grouped[key].append(record)

    groups: list[dict[str, Any]] = []
    for number, (key, members) in enumerate(
        sorted(grouped.items(), key=lambda item: (-len(item[1]), item[0])),
        start=1,
    ):
        representative = members[0]
        payload = _rdchiral_payload(representative)
        groups.append(
            {
                "group_id": f"rdchiral_group_{number:04d}",
                "canonical_forward_smarts": key,
                "forward_smarts": str(payload.get("forward_smarts") or key),
                "platform_forward_smarts": str(payload.get("platform_forward_smarts") or ""),
                "support_count": len(members),
                "reaction_indices": [int(member.get("index", 0)) for member in members],
                "representative_index": int(representative.get("index", 0)),
                "quality": payload.get("quality") or {},
            }
        )
    return groups


def _atom_token(atom: Chem.Atom) -> str:
    atomic_number = int(atom.GetAtomicNum())
    if atomic_number <= 0:
        query = str(atom.GetSmarts() or "*")
        return query if query else "*"
    symbol = Chem.GetPeriodicTable().GetElementSymbol(atomic_number)
    return symbol.lower() if atom.GetIsAromatic() else symbol


def _atom_query_without_map(atom: Chem.Atom) -> str:
    query = str(atom.GetSmarts() or _atom_token(atom))
    return re.sub(r":\d+", "", query)


def _bond_token(bond: Chem.Bond) -> str:
    return str(bond.GetBondType()).upper()


def _mapped_atoms(templates: tuple[Chem.Mol, ...]) -> dict[int, Chem.Atom]:
    result: dict[int, Chem.Atom] = {}
    for template in templates:
        for atom in template.GetAtoms():
            map_number = int(atom.GetAtomMapNum() or 0)
            if map_number <= 0:
                continue
            if map_number in result:
                raise ValueError(f"duplicate mapped atom number in RDChiral SMARTS: {map_number}")
            result[map_number] = atom
    return result


def _mapped_bonds(templates: tuple[Chem.Mol, ...]) -> dict[tuple[int, int], str]:
    result: dict[tuple[int, int], str] = {}
    for template in templates:
        for bond in template.GetBonds():
            begin = int(bond.GetBeginAtom().GetAtomMapNum() or 0)
            end = int(bond.GetEndAtom().GetAtomMapNum() or 0)
            if begin <= 0 or end <= 0:
                continue
            result[tuple(sorted((begin, end)))] = _bond_token(bond)
    return result


def _unmapped_neighbors(
    templates: tuple[Chem.Mol, ...],
) -> dict[int, Counter[tuple[str, str]]]:
    result: dict[int, Counter[tuple[str, str]]] = defaultdict(Counter)
    for template in templates:
        for bond in template.GetBonds():
            begin = bond.GetBeginAtom()
            end = bond.GetEndAtom()
            begin_map = int(begin.GetAtomMapNum() or 0)
            end_map = int(end.GetAtomMapNum() or 0)
            if begin_map > 0 and end_map == 0:
                result[begin_map][(_atom_token(end), _bond_token(bond))] += 1
            elif end_map > 0 and begin_map == 0:
                result[end_map][(_atom_token(begin), _bond_token(bond))] += 1
    return result


def _persistent_context(
    center_map: int,
    other_core_map: int,
    reactant_atoms: dict[int, Chem.Atom],
    reactant_bonds: dict[tuple[int, int], str],
    product_bonds: dict[tuple[int, int], str],
) -> dict[str, Any] | None:
    center = reactant_atoms[center_map]
    candidates: list[dict[str, Any]] = []
    for neighbor in center.GetNeighbors():
        neighbor_map = int(neighbor.GetAtomMapNum() or 0)
        if neighbor_map <= 0 or neighbor_map == other_core_map:
            continue
        key = tuple(sorted((center_map, neighbor_map)))
        reactant_bond = reactant_bonds.get(key)
        product_bond = product_bonds.get(key)
        if not reactant_bond or product_bond != reactant_bond:
            continue
        candidates.append(
            {
                "map": neighbor_map,
                "token": _atom_token(neighbor),
                "bond": reactant_bond,
            }
        )
    if not candidates:
        return None
    bond_priority = {"DOUBLE": 0, "TRIPLE": 1, "AROMATIC": 2, "SINGLE": 3}
    candidates.sort(
        key=lambda item: (
            bond_priority.get(str(item["bond"]), 9),
            str(item["token"]),
            int(item["map"]),
        )
    )
    return candidates[0]


def analyze_rdchiral_smarts_group(group: dict[str, Any]) -> dict[str, Any]:
    smarts = str(group.get("forward_smarts") or "")
    reaction = rdChemReactions.ReactionFromSmarts(smarts, useSmiles=False)
    if reaction is None:
        raise ValueError("RDKit could not parse RDChiral reaction SMARTS")
    reactants = tuple(reaction.GetReactants())
    products = tuple(reaction.GetProducts())
    reactant_atoms = _mapped_atoms(reactants)
    product_atoms = _mapped_atoms(products)
    common_maps = set(reactant_atoms) & set(product_atoms)
    if len(common_maps) < 2:
        raise ValueError("RDChiral SMARTS does not preserve at least two mapped atoms")

    reactant_bonds = _mapped_bonds(reactants)
    product_bonds = _mapped_bonds(products)
    formed = [
        {"maps": key, "bond": bond}
        for key, bond in product_bonds.items()
        if key not in reactant_bonds
    ]
    broken = [
        {"maps": key, "bond": bond}
        for key, bond in reactant_bonds.items()
        if key not in product_bonds
    ]
    changed = [
        {"maps": key, "before": reactant_bonds[key], "after": product_bonds[key]}
        for key in reactant_bonds.keys() & product_bonds.keys()
        if reactant_bonds[key] != product_bonds[key]
    ]
    if len(formed) != 1:
        raise ValueError(
            f"expected exactly one newly formed mapped bond in RDChiral SMARTS, found {len(formed)}"
        )

    reactant_unmapped = _unmapped_neighbors(reactants)
    product_unmapped = _unmapped_neighbors(products)
    lost_by_center: dict[int, list[dict[str, str]]] = defaultdict(list)
    for center_map, counter in reactant_unmapped.items():
        remaining = counter - product_unmapped.get(center_map, Counter())
        for (token, bond), count in remaining.items():
            for _ in range(count):
                lost_by_center[center_map].append({"element": token, "bond": bond})

    atom_changes: list[dict[str, Any]] = []
    for map_number in sorted(common_maps):
        before = _atom_query_without_map(reactant_atoms[map_number])
        after = _atom_query_without_map(product_atoms[map_number])
        if before != after:
            atom_changes.append({"map": map_number, "before": before, "after": after})

    core_maps = tuple(int(value) for value in formed[0]["maps"])
    endpoints: list[dict[str, Any]] = []
    for center_map, other_map in ((core_maps[0], core_maps[1]), (core_maps[1], core_maps[0])):
        endpoints.append(
            {
                "map": center_map,
                "token": _atom_token(reactant_atoms[center_map]),
                "lost_neighbors": lost_by_center.get(center_map, []),
                "context": _persistent_context(
                    center_map,
                    other_map,
                    reactant_atoms,
                    reactant_bonds,
                    product_bonds,
                ),
            }
        )
    endpoints.sort(
        key=lambda endpoint: (
            0 if endpoint.get("lost_neighbors") else 1,
            str(endpoint.get("token") or ""),
            int(endpoint.get("map") or 0),
        )
    )

    exact_parts: list[str] = []
    generic_parts: list[str] = []
    for event in formed:
        begin, end = event["maps"]
        exact_parts.append(
            f"FORM({_atom_token(reactant_atoms[begin])}-{_atom_token(reactant_atoms[end])}:{event['bond']})"
        )
        generic_parts.append("FORM_BOND")
    for event in broken:
        begin, end = event["maps"]
        exact_parts.append(
            f"BREAK({_atom_token(reactant_atoms[begin])}-{_atom_token(reactant_atoms[end])}:{event['bond']})"
        )
        generic_parts.append("BREAK_BOND")
    for event in changed:
        begin, end = event["maps"]
        exact_parts.append(
            "CHANGE("
            f"{_atom_token(reactant_atoms[begin])}-{_atom_token(reactant_atoms[end])}:"
            f"{event['before']}>{event['after']})"
        )
        generic_parts.append("CHANGE_BOND")
    for center_map, lost_items in sorted(lost_by_center.items()):
        center_token = _atom_token(reactant_atoms[center_map])
        for lost in lost_items:
            exact_parts.append(f"LOST({center_token}-{lost['element']}:{lost['bond']})")
            generic_parts.append("LOST_UNMAPPED_NEIGHBOR")
    if atom_changes:
        generic_parts.append("ATOM_QUERY_CHANGE")

    return {
        **group,
        "formed_bond": str(formed[0]["bond"]),
        "formed_events": formed,
        "broken_events": broken,
        "changed_events": changed,
        "lost_by_center": dict(lost_by_center),
        "atom_query_changes": atom_changes,
        "endpoints": endpoints,
        "exact_edit_signature": ";".join(sorted(exact_parts)),
        "generic_edit_signature": ";".join(sorted(generic_parts)),
    }


def _significant_weighted(
    counter: Counter[str],
    support_weight: int,
    minimum_fraction: float,
) -> list[str]:
    threshold = max(1, int(math.ceil(max(1, support_weight) * minimum_fraction)))
    selected = [value for value, count in counter.items() if count >= threshold]
    if not selected and counter:
        selected = [counter.most_common(1)[0][0]]
    periodic_order = {symbol: index for index, symbol in enumerate(
        ["B", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I", "c", "n", "o", "p", "s"]
    )}
    return sorted(selected, key=lambda value: (periodic_order.get(value, 999), value))


def _weighted_endpoint_profile(rows: list[dict[str, Any]], position: int) -> dict[str, Any]:
    tokens: Counter[str] = Counter()
    lost_elements: Counter[str] = Counter()
    lost_bonds: Counter[str] = Counter()
    contexts: Counter[str] = Counter()
    context_bonds: Counter[str] = Counter()
    lost_support = 0
    context_support = 0
    total_weight = sum(int(row["support_count"]) for row in rows)
    for row in rows:
        weight = int(row["support_count"])
        endpoint = row["endpoints"][position]
        tokens[str(endpoint["token"])] += weight
        lost = list(endpoint.get("lost_neighbors") or [])
        if lost:
            lost_support += weight
            for item in lost:
                lost_elements[str(item["element"])] += weight
                lost_bonds[str(item["bond"])] += weight
        context = endpoint.get("context")
        if context:
            context_support += weight
            contexts[str(context["token"])] += weight
            context_bonds[str(context["bond"])] += weight

    observed_tokens = _significant_weighted(tokens, total_weight, 0.05)
    observed_lost = _significant_weighted(lost_elements, total_weight, 0.01)
    observed_context = _significant_weighted(contexts, total_weight, 0.05)
    return {
        "exact_tokens": [tokens.most_common(1)[0][0]],
        "observed_tokens": observed_tokens,
        "class_tokens": observed_tokens,
        "exact_lost": [lost_elements.most_common(1)[0][0]] if lost_elements else [],
        "observed_lost": observed_lost,
        "class_lost": observed_lost,
        "lost_bond": lost_bonds.most_common(1)[0][0] if lost_bonds else "SINGLE",
        "lost_support": round(lost_support / max(1, total_weight), 4),
        "exact_context": [contexts.most_common(1)[0][0]] if contexts else [],
        "observed_context": observed_context,
        "class_context": observed_context,
        "context_bond": context_bonds.most_common(1)[0][0] if context_bonds else "SINGLE",
        "context_support": round(context_support / max(1, total_weight), 4),
        "weighted_counts": {
            "center_tokens": dict(tokens),
            "lost_elements": dict(lost_elements),
            "context_tokens": dict(contexts),
        },
    }


def _group_is_covered(
    row: dict[str, Any],
    main_signature: str,
    endpoint_profiles: list[dict[str, Any]],
    formed_bond: str,
) -> tuple[bool, str]:
    if row["generic_edit_signature"] != main_signature:
        return False, "different_rdchiral_graph_edit_signature"
    if str(row["formed_bond"]) != formed_bond:
        return False, "different_formed_bond_type"
    for position, endpoint in enumerate(row["endpoints"]):
        profile = endpoint_profiles[position]
        if str(endpoint["token"]) not in set(profile["observed_tokens"]):
            return False, f"endpoint_{position}_atom_outside_parent"
        allowed_lost = set(profile["observed_lost"])
        for item in endpoint.get("lost_neighbors") or []:
            if str(item["element"]) not in allowed_lost:
                return False, f"endpoint_{position}_leaving_group_outside_parent"
        context = endpoint.get("context")
        allowed_context = set(profile["observed_context"])
        context_is_constrained = (
            not allowed_lost
            and bool(allowed_context)
            and float(profile.get("context_support", 0.0)) >= 0.50
        )
        if context_is_constrained and (
            not context or str(context["token"]) not in allowed_context
        ):
            return False, f"endpoint_{position}_context_outside_parent"
    return True, "covered_by_weighted_parent_constraints"


def _artifact_path(extraction_id: str, artifact_name: str) -> Path:
    if artifact_name not in ARTIFACT_FILENAMES:
        raise KeyError(f"Unknown artifact: {artifact_name}")
    root = DISTILLATION_ROOT.resolve()
    directory = (root / safe_id(extraction_id)).resolve()
    if directory.parent != root:
        raise ValueError("Invalid extraction path")
    path = (directory / ARTIFACT_FILENAMES[artifact_name]).resolve()
    if path.parent != directory or not path.exists():
        raise FileNotFoundError(f"Artifact not found: {artifact_name}")
    return path


def artifact_path(extraction_id: str, artifact_name: str) -> Path:
    return _artifact_path(extraction_id, artifact_name)


def run_rdchiral_group_weighted_extraction_from_report(
    report: dict[str, Any],
    *,
    family_hint: str | None = None,
    min_role_completion: float = 0.90,
    source_reference: str | Path | None = None,
) -> dict[str, Any]:
    records = successful_records(report)
    if not records:
        raise ValueError("Source report has no successful mapped reaction records.")
    family = infer_family(report, family_hint)
    groups = build_weighted_rdchiral_groups(records)
    if not groups:
        raise ValueError("No successful records contained RDChiral exact reaction SMARTS.")

    analyzed: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for group in groups:
        try:
            analyzed.append(analyze_rdchiral_smarts_group(group))
        except Exception as exc:
            rejected.append(
                {
                    **group,
                    "parse_status": "rejected",
                    "parse_reason": str(exc),
                }
            )
    if not analyzed:
        raise ValueError("No RDChiral SMARTS group could be converted into graph-edit evidence.")

    weighted_signatures: Counter[str] = Counter()
    for row in analyzed:
        weighted_signatures[str(row["generic_edit_signature"])] += int(row["support_count"])
    main_signature, main_weight = weighted_signatures.most_common(1)[0]
    main_rows = [row for row in analyzed if row["generic_edit_signature"] == main_signature]
    total_weight = sum(int(group["support_count"]) for group in groups)
    parsed_weight = sum(int(row["support_count"]) for row in analyzed)
    endpoint_profiles = [
        _weighted_endpoint_profile(main_rows, 0),
        _weighted_endpoint_profile(main_rows, 1),
    ]
    formed_bond_counts: Counter[str] = Counter()
    for row in main_rows:
        formed_bond_counts[str(row["formed_bond"])] += int(row["support_count"])
    formed_bond = formed_bond_counts.most_common(1)[0][0]
    parent_smarts, role_spec = _build_smarts(
        endpoint_profiles,
        formed_bond,
        "observed",
        "observed",
        "observed",
        True,
    )
    candidate = {
        "id": "RDChiral_group_weighted_parent",
        "level": "rdchiral_group_weighted_parent",
        "smarts": parent_smarts,
        "principle": (
            "Directly parses unique RDChiral reaction SMARTS query graphs, extracts mapped graph edits once "
            "per exact SMARTS group, and weights every constraint by the group's source-reaction count."
        ),
        "generalization_operations": [
            "canonical_rdchiral_smarts_grouping",
            "smarts_query_graph_edit_difference",
            "support_count_weighted_role_alignment",
            "observed_alternative_union",
        ],
        "broadness_risk": _observed_risk(endpoint_profiles),
        "evidence_support": round(main_weight / max(1, total_weight), 4),
        "role_spec": role_spec,
    }
    evaluated = evaluate_candidate(candidate, records, family)

    validation_rows: list[dict[str, Any]] = []
    covered_group_weight = 0
    covered_group_count = 0
    for row in analyzed:
        covered, reason = _group_is_covered(
            row,
            main_signature,
            endpoint_profiles,
            formed_bond,
        )
        if covered:
            covered_group_weight += int(row["support_count"])
            covered_group_count += 1
        validation_rows.append(
            {
                "group_id": row["group_id"],
                "support_count": row["support_count"],
                "covered": covered,
                "reason": reason,
                "generic_edit_signature": row["generic_edit_signature"],
                "exact_edit_signature": row["exact_edit_signature"],
                "forward_smarts": row["forward_smarts"],
            }
        )
    for row in rejected:
        validation_rows.append(
            {
                "group_id": row["group_id"],
                "support_count": row["support_count"],
                "covered": False,
                "reason": f"SMARTS parse rejected: {row['parse_reason']}",
                "generic_edit_signature": "",
                "exact_edit_signature": "",
                "forward_smarts": row["forward_smarts"],
            }
        )
    group_weighted_coverage = covered_group_weight / max(1, total_weight)
    feature_ready = (
        float(evaluated["chemical_validity"]) >= 1.0
        and float(evaluated["mean_role_completion"]) >= float(min_role_completion)
        and int(evaluated["matched"]) > 0
        and covered_group_weight > 0
    )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    extraction_id = safe_id(f"{family}_RDChiral_Group_Weighted_{timestamp}_{uuid.uuid4().hex[:6]}")
    output_dir = DISTILLATION_ROOT / extraction_id
    output_dir.mkdir(parents=True, exist_ok=False)
    template_name = safe_id(
        f"{family}_RDChiral_Group_Weighted_Parent_{timestamp}_{uuid.uuid4().hex[:6]}"
    )
    template_payload = build_template(evaluated, template_name, family).model_dump()
    template_payload["description"] = (
        "Parent template distilled directly from support-count-weighted RDChiral exact SMARTS groups. "
        "Graph edits and role alternatives are derived from SMARTS query graphs; mapped reactions are "
        "used only for final replay validation."
    )
    template_payload["tags"] = list(
        dict.fromkeys(
            [
                *template_payload.get("tags", []),
                "rdchiral-group-weighted",
                "smarts-native-graph-edit",
                "support-count-weighted",
                "feature-ready" if feature_ready else "review-required",
            ]
        )
    )

    matched_indices = set(evaluated["_matched_indices"])
    residual_records = [
        {
            "index": int(record["index"]),
            "category": "rdchiral_group_weighted_parent_match_gap",
            "rdchiral_smarts_group_id": record.get("diagnostics", {}).get("rdchiral_smarts_group_id"),
            "reaction": record.get("reaction"),
            "mapped_reaction": record.get("mapped_reaction"),
            "exact_edit_signature": record.get("exact_edit_signature"),
            "atom_class_signature": record.get("atom_class_signature"),
            "generic_edit_signature": record.get("generic_edit_signature"),
            "exact_rdchiral_smarts": _rdchiral_payload(record).get("forward_smarts"),
        }
        for record in records
        if int(record["index"]) not in matched_indices
    ]
    status = "completed" if feature_ready else "review_required"
    public_result = public_candidate(evaluated)
    rdchiral_validation = {
        "total_source_reactions": total_weight,
        "total_exact_smarts_groups": len(groups),
        "parsed_smarts_groups": len(analyzed),
        "rejected_smarts_groups": len(rejected),
        "parsed_reaction_weight": parsed_weight,
        "covered_smarts_groups": covered_group_count,
        "covered_reaction_weight": covered_group_weight,
        "weighted_group_coverage": round(group_weighted_coverage, 4),
        "method": "query-graph edit and role-constraint containment weighted by support_count",
    }
    compatibility = {
        "reaction_template_schema": True,
        "generic_matcher_compatible": True,
        "template_registry_compatible": True,
        "batch_feature_pipeline_compatible": True,
        "template_evaluation_compatible": True,
        "yield_prediction_comparison_ready": feature_ready,
        "xtb_dft_role_contract": {
            "feature_roles": template_payload["feature_roles"],
            "required_role_count": len(template_payload["feature_roles"]),
            "validated_mean_role_completion": evaluated["mean_role_completion"],
        },
    }
    selection = {
        "mode": "rdchiral_group_weighted_only",
        "candidate_id": evaluated["id"],
        "coverage": evaluated["coverage"],
        "matched_records": evaluated["matched"],
        "total_records": evaluated["sample_size"],
        "rdchiral_group_weighted_coverage": round(group_weighted_coverage, 4),
        "feature_ready": feature_ready,
        "decision": (
            "RDChiral group-weighted parent passed SMARTS-group validation and full reaction replay."
            if feature_ready
            else "RDChiral group-weighted parent requires review before feature extraction."
        ),
    }
    evidence = {
        "generator": "rdchiral_group_weighted_smarts_graph_v1",
        "extraction_input": "unique RDChiral exact reaction SMARTS query graphs",
        "raw_mapped_reaction_usage": "final replay validation only",
        "source_reaction_count": total_weight,
        "unique_rdchiral_smarts_group_count": len(groups),
        "parsed_group_count": len(analyzed),
        "rejected_group_count": len(rejected),
        "main_weighted_graph_edit_signature": main_signature,
        "main_weighted_support_count": main_weight,
        "main_weighted_support_fraction": round(main_weight / max(1, total_weight), 4),
        "weighted_graph_edit_signatures": dict(weighted_signatures),
        "formed_bond": formed_bond,
        "endpoint_profiles": endpoint_profiles,
        "thresholds": {
            "center_atom_min_support": 0.05,
            "persistent_context_min_support": 0.05,
            "leaving_group_min_support": 0.01,
        },
        "rejected_examples": [
            {
                "group_id": row["group_id"],
                "support_count": row["support_count"],
                "reason": row["parse_reason"],
            }
            for row in rejected[:10]
        ],
    }
    report_payload = {
        "distillation_id": extraction_id,
        "extraction_id": extraction_id,
        "mode": "rdchiral_group_weighted_template_extraction",
        "status": status,
        "generated_at": utc_now(),
        "source": {
            "report_path": str(source_reference) if source_reference is not None else None,
            "input_kind": report.get("source_metadata", {}).get("input_kind", "saved_extraction_report"),
            "input_filename": report.get("source_metadata", {}).get("input_filename"),
            "total_successful_records": len(records),
        },
        "family": family,
        "evidence": evidence,
        "rdchiral_group_candidate": public_result,
        "candidate_results": [public_result],
        "rdchiral_group_validation": rdchiral_validation,
        "selection": selection,
        "residual_summary": {
            "count": len(residual_records),
            "examples": residual_records[:10],
        },
        "compatibility": compatibility,
    }
    package_payload = {
        "extraction_id": extraction_id,
        "mode": "rdchiral_group_weighted_template_extraction",
        "status": status,
        "proposed_template": template_payload,
        "proposed_templates": [template_payload],
        "rdchiral_group_validation": rdchiral_validation,
        "selection": selection,
        "compatibility": compatibility,
    }
    (output_dir / ARTIFACT_FILENAMES["report"]).write_text(
        json.dumps(report_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / ARTIFACT_FILENAMES["source_evidence"]).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / ARTIFACT_FILENAMES["template_package"]).write_text(
        json.dumps(package_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_csv(
        output_dir / ARTIFACT_FILENAMES["candidate_scores"],
        [
            {
                "candidate_id": evaluated["id"],
                "level": evaluated["level"],
                "reaction_smarts": evaluated["smarts"],
                "matched": evaluated["matched"],
                "sample_size": evaluated["sample_size"],
                "reaction_replay_coverage": evaluated["coverage"],
                "rdchiral_group_weighted_coverage": round(group_weighted_coverage, 4),
                "mean_role_completion": evaluated["mean_role_completion"],
                "chemical_validity": evaluated["chemical_validity"],
                "raw_complexity": evaluated["complexity"]["raw_complexity"],
                "broadness_risk": evaluated["complexity"]["broadness_risk"],
                "score": evaluated["score"],
                "selected": True,
            }
        ],
        [
            "candidate_id",
            "level",
            "reaction_smarts",
            "matched",
            "sample_size",
            "reaction_replay_coverage",
            "rdchiral_group_weighted_coverage",
            "mean_role_completion",
            "chemical_validity",
            "raw_complexity",
            "broadness_risk",
            "score",
            "selected",
        ],
    )
    group_rows = [
        {
            "group_id": row["group_id"],
            "support_count": row["support_count"],
            "support_fraction": round(int(row["support_count"]) / max(1, total_weight), 6),
            "representative_index": row["representative_index"],
            "parse_status": "parsed",
            "generic_edit_signature": row["generic_edit_signature"],
            "exact_edit_signature": row["exact_edit_signature"],
            "forward_smarts": row["forward_smarts"],
        }
        for row in analyzed
    ] + [
        {
            "group_id": row["group_id"],
            "support_count": row["support_count"],
            "support_fraction": round(int(row["support_count"]) / max(1, total_weight), 6),
            "representative_index": row["representative_index"],
            "parse_status": f"rejected: {row['parse_reason']}",
            "generic_edit_signature": "",
            "exact_edit_signature": "",
            "forward_smarts": row["forward_smarts"],
        }
        for row in rejected
    ]
    write_csv(
        output_dir / ARTIFACT_FILENAMES["rdchiral_groups"],
        group_rows,
        [
            "group_id",
            "support_count",
            "support_fraction",
            "representative_index",
            "parse_status",
            "generic_edit_signature",
            "exact_edit_signature",
            "forward_smarts",
        ],
    )
    write_csv(
        output_dir / ARTIFACT_FILENAMES["group_validation"],
        validation_rows,
        [
            "group_id",
            "support_count",
            "covered",
            "reason",
            "generic_edit_signature",
            "exact_edit_signature",
            "forward_smarts",
        ],
    )
    write_csv(
        output_dir / ARTIFACT_FILENAMES["residual_records"],
        residual_records,
        [
            "index",
            "category",
            "rdchiral_smarts_group_id",
            "reaction",
            "mapped_reaction",
            "exact_edit_signature",
            "atom_class_signature",
            "generic_edit_signature",
            "exact_rdchiral_smarts",
        ],
    )
    return {
        **report_payload,
        "output_dir": str(output_dir.resolve()),
        "artifacts": {
            key: str((output_dir / filename).resolve())
            for key, filename in ARTIFACT_FILENAMES.items()
        },
        "download_urls": {
            key: f"/api/rdchiral-group-weighted-extraction/artifacts/{extraction_id}/{key}"
            for key in ARTIFACT_FILENAMES
        },
        "template": template_payload,
        "selected_templates": [template_payload],
        "feature_ready": feature_ready,
    }
