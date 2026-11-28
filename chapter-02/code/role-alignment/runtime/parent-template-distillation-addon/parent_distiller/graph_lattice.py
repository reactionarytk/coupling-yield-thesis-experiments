from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any

from app.services.auto_center_extractor import (
    analyze_mapped_reaction,
    bond_label,
    parse_mols,
    split_reaction,
)


CHEMICAL_CLASSES: dict[str, tuple[str, ...]] = {
    "Hydrogen": ("H",),
    "Halogen": ("F", "Cl", "Br", "I"),
    "Group13": ("B", "Al", "Ga", "In"),
    "Carbon": ("c", "C"),
    "Pnictogen": ("n", "N", "P", "As"),
    "Chalcogen": ("o", "O", "s", "S", "Se", "Te"),
}
ELEMENT_TO_CLASS = {
    member.capitalize(): class_name
    for class_name, members in CHEMICAL_CLASSES.items()
    for member in members
}
LEAVING_CLASS_PRIORITY = {
    "Group13": 0,
    "Halogen": 1,
    "Chalcogen": 2,
    "Pnictogen": 3,
    "Hydrogen": 4,
    "Other": 8,
    "None": 9,
}
BOND_SMARTS = {
    "SINGLE": "-",
    "DOUBLE": "=",
    "TRIPLE": "#",
    "AROMATIC": ":",
}
BOND_PRIORITY = {"DOUBLE": 0, "TRIPLE": 0, "AROMATIC": 1, "SINGLE": 2}
TOKEN_ORDER = {
    "c": 10,
    "C": 11,
    "n": 20,
    "N": 21,
    "o": 30,
    "O": 31,
    "s": 32,
    "S": 33,
    "P": 40,
    "B": 50,
    "F": 60,
    "Cl": 61,
    "Br": 62,
    "I": 63,
}


def _rdchiral_platform_smarts(record: dict[str, Any]) -> str | None:
    value = record.get("diagnostics", {}).get("rdchiral", {}).get("platform_forward_smarts")
    return str(value) if isinstance(value, str) and ">>" in value else None


def _element_from_signature(signature: str) -> str:
    atom_text = str(signature).split(":", 1)[0]
    match = re.match(r"([A-Z][a-z]?)", atom_text)
    return match.group(1) if match else atom_text


def _element_class(element: str) -> str:
    return ELEMENT_TO_CLASS.get(str(element).capitalize(), "Other")


def _atom_token(symbol: str, aromatic: bool) -> str:
    if aromatic and symbol in {"C", "N", "O", "P", "S"}:
        return symbol.lower()
    return symbol


def _bond_smarts(label: str) -> str:
    return BOND_SMARTS.get(str(label).upper(), "-")


def _mapped_atom_index(mols: list[Any]) -> dict[int, tuple[int, Any]]:
    index: dict[int, tuple[int, Any]] = {}
    for mol_idx, mol in enumerate(mols):
        for atom in mol.GetAtoms():
            atom_map = int(atom.GetAtomMapNum() or 0)
            if atom_map:
                index[atom_map] = (mol_idx, atom)
    return index


def _persistent_context(
    atom_map: int,
    other_core_map: int,
    reactant_index: dict[int, tuple[int, Any]],
    product_index: dict[int, tuple[int, Any]],
) -> dict[str, Any] | None:
    record = reactant_index.get(atom_map)
    if record is None:
        return None
    _mol_idx, atom = record
    candidates: list[dict[str, Any]] = []
    for neighbor in atom.GetNeighbors():
        neighbor_map = int(neighbor.GetAtomMapNum() or 0)
        if not neighbor_map or neighbor_map == other_core_map or neighbor_map not in product_index:
            continue
        reactant_bond = atom.GetOwningMol().GetBondBetweenAtoms(atom.GetIdx(), neighbor.GetIdx())
        product_atom_record = product_index.get(atom_map)
        product_neighbor_record = product_index.get(neighbor_map)
        if product_atom_record is None or product_neighbor_record is None:
            continue
        product_atom = product_atom_record[1]
        product_neighbor = product_neighbor_record[1]
        product_bond = product_atom.GetOwningMol().GetBondBetweenAtoms(
            product_atom.GetIdx(), product_neighbor.GetIdx()
        )
        if product_bond is None or bond_label(product_bond) != bond_label(reactant_bond):
            continue
        label = bond_label(reactant_bond)
        candidates.append(
            {
                "mapnum": neighbor_map,
                "token": _atom_token(neighbor.GetSymbol(), bool(neighbor.GetIsAromatic())),
                "element": neighbor.GetSymbol(),
                "bond": label,
            }
        )
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda item: (
            BOND_PRIORITY.get(str(item["bond"]), 9),
            TOKEN_ORDER.get(str(item["token"]), 999),
            int(item["mapnum"]),
        ),
    )


def _endpoint_profile(
    atom_map: int,
    other_core_map: int,
    analysis: dict[str, Any],
    reactant_index: dict[int, tuple[int, Any]],
    product_index: dict[int, tuple[int, Any]],
) -> dict[str, Any]:
    center_row = next(
        (row for row in analysis.get("center_atoms", []) if int(row.get("mapnum", 0)) == atom_map),
        None,
    )
    if center_row is None:
        raise ValueError(f"Reaction-center atom map {atom_map} is missing from graph evidence.")

    props = center_row.get("reactant_props") or center_row.get("product_props") or {}
    symbol = str(center_row.get("symbol") or props.get("symbol") or "*")
    lost_neighbors: list[dict[str, str]] = []
    for event in analysis.get("events", []):
        if event.get("event") == "lost_unmapped_neighbor" and int(event.get("center_mapnum", 0)) == atom_map:
            signature = str(event.get("neighbor_signature") or "")
            lost_neighbors.append(
                {
                    "element": _element_from_signature(signature),
                    "bond": signature.split(":", 1)[1] if ":" in signature else "SINGLE",
                    "source": "lost_unmapped_neighbor",
                }
            )
        elif event.get("event") == "broken_bond" and atom_map in [int(x) for x in event.get("mapnums", [])]:
            other_maps = [int(x) for x in event.get("mapnums", []) if int(x) != atom_map]
            if other_maps and other_maps[0] in reactant_index:
                other_atom = reactant_index[other_maps[0]][1]
                lost_neighbors.append(
                    {
                        "element": other_atom.GetSymbol(),
                        "bond": str(event.get("bond") or "SINGLE"),
                        "source": "broken_mapped_bond",
                    }
                )

    reactant_record = reactant_index.get(atom_map)
    reactant_mol_idx = int(reactant_record[0]) if reactant_record else -1
    token = _atom_token(symbol, bool(props.get("is_aromatic")))
    return {
        "mapnum": atom_map,
        "reactant_mol_idx": reactant_mol_idx,
        "symbol": symbol,
        "token": token,
        "is_aromatic": bool(props.get("is_aromatic")),
        "lost_neighbors": lost_neighbors,
        "context": _persistent_context(atom_map, other_core_map, reactant_index, product_index),
    }


def _endpoint_sort_key(profile: dict[str, Any]) -> tuple[Any, ...]:
    classes = [_element_class(item["element"]) for item in profile.get("lost_neighbors", [])]
    priority = min((LEAVING_CLASS_PRIORITY.get(name, 8) for name in classes), default=9)
    return (
        priority,
        tuple(sorted(classes)),
        TOKEN_ORDER.get(str(profile.get("token")), 999),
        int(profile.get("reactant_mol_idx", -1)),
    )


def analyze_record_graph(record: dict[str, Any]) -> dict[str, Any]:
    mapped_reaction = str(record.get("mapped_reaction") or "")
    analysis = analyze_mapped_reaction(mapped_reaction, radius=1)
    formed_events = [event for event in analysis.get("events", []) if event.get("event") == "formed_bond"]
    if len(formed_events) != 1:
        raise ValueError(
            "graph_edit_lattice_v1 currently requires exactly one newly formed mapped bond; "
            f"observed {len(formed_events)}"
        )
    formed = formed_events[0]
    core_maps = [int(value) for value in formed.get("mapnums", [])]
    if len(core_maps) != 2:
        raise ValueError("The formed-bond event does not contain exactly two mapped endpoints.")

    reactant_smiles, product_smiles = split_reaction(mapped_reaction)
    reactant_mols = parse_mols(reactant_smiles, "reactant")
    product_mols = parse_mols(product_smiles, "product")
    reactant_index = _mapped_atom_index(reactant_mols)
    product_index = _mapped_atom_index(product_mols)
    endpoints = [
        _endpoint_profile(core_maps[0], core_maps[1], analysis, reactant_index, product_index),
        _endpoint_profile(core_maps[1], core_maps[0], analysis, reactant_index, product_index),
    ]
    endpoints.sort(key=_endpoint_sort_key)
    return {
        "index": int(record.get("index", 0)),
        "generic_signature": str(analysis.get("summary", {}).get("generic_edit_signature") or ""),
        "atom_class_signature": str(analysis.get("summary", {}).get("atom_class_signature") or ""),
        "exact_signature": str(analysis.get("summary", {}).get("exact_edit_signature") or ""),
        "formed_bond": str(formed.get("bond") or "SINGLE"),
        "endpoints": endpoints,
        "platform_smarts": _rdchiral_platform_smarts(record),
    }


def _significant(
    counter: Counter[str],
    support_size: int,
    minimum_fraction: float = 0.05,
) -> list[str]:
    threshold = max(1, int(math.ceil(max(1, support_size) * minimum_fraction)))
    selected = [value for value, count in counter.items() if count >= threshold]
    if not selected and counter:
        selected = [counter.most_common(1)[0][0]]
    return sorted(selected, key=lambda value: (TOKEN_ORDER.get(value, 999), value))


def _class_expansion(tokens: list[str]) -> list[str]:
    expanded: set[str] = set()
    for token in tokens:
        class_name = _element_class(token)
        members = CHEMICAL_CLASSES.get(class_name)
        if members:
            expanded.update(members)
        else:
            expanded.add(token)
    return sorted(expanded, key=lambda value: (TOKEN_ORDER.get(value, 999), value))


def _query_atom(tokens: list[str], label: int | None = None) -> str:
    cleaned = [token for token in tokens if token and token != "*"] or ["*"]
    body = ",".join(dict.fromkeys(cleaned))
    suffix = f":{label}" if label is not None else ""
    return f"[{body}{suffix}]"


def _aggregate_endpoint(evidence_rows: list[dict[str, Any]], position: int) -> dict[str, Any]:
    tokens: Counter[str] = Counter()
    lost_elements: Counter[str] = Counter()
    lost_bonds: Counter[str] = Counter()
    context_tokens: Counter[str] = Counter()
    context_bonds: Counter[str] = Counter()
    lost_record_count = 0
    context_record_count = 0
    for row in evidence_rows:
        endpoint = row["endpoints"][position]
        tokens[str(endpoint["token"])] += 1
        lost = endpoint.get("lost_neighbors") or []
        if lost:
            lost_record_count += 1
            for item in lost:
                lost_elements[str(item["element"])] += 1
                lost_bonds[str(item["bond"])] += 1
        context = endpoint.get("context")
        if context:
            context_record_count += 1
            context_tokens[str(context["token"])] += 1
            context_bonds[str(context["bond"])] += 1

    support_size = len(evidence_rows)
    exact_tokens = [tokens.most_common(1)[0][0]]
    observed_tokens = _significant(tokens, support_size)
    exact_lost = [lost_elements.most_common(1)[0][0]] if lost_elements else []
    observed_lost = _significant(lost_elements, support_size, minimum_fraction=0.01)
    exact_context = [context_tokens.most_common(1)[0][0]] if context_tokens else []
    observed_context = _significant(context_tokens, support_size)
    return {
        "exact_tokens": exact_tokens,
        "observed_tokens": observed_tokens,
        "class_tokens": _class_expansion(observed_tokens),
        "exact_lost": exact_lost,
        "observed_lost": observed_lost,
        "class_lost": _class_expansion(observed_lost),
        "lost_bond": lost_bonds.most_common(1)[0][0] if lost_bonds else "SINGLE",
        "lost_support": round(lost_record_count / max(1, support_size), 4),
        "exact_context": exact_context,
        "observed_context": observed_context,
        "class_context": _class_expansion(observed_context),
        "context_bond": context_bonds.most_common(1)[0][0] if context_bonds else "SINGLE",
        "context_support": round(context_record_count / max(1, support_size), 4),
        "counts": {
            "center_tokens": dict(tokens),
            "lost_elements": dict(lost_elements),
            "context_tokens": dict(context_tokens),
        },
    }


def _mode_values(profile: dict[str, Any], field: str, mode: str) -> list[str]:
    return list(profile.get(f"{mode}_{field}") or [])


def _build_smarts(
    endpoint_profiles: list[dict[str, Any]],
    formed_bond: str,
    center_mode: str,
    leaving_mode: str,
    context_mode: str,
    include_context: bool,
) -> tuple[str, dict[str, Any]]:
    left_patterns: list[str] = []
    context_specs: list[dict[str, Any] | None] = []
    center_queries: list[str] = []
    next_context_label = 3
    for position, profile in enumerate(endpoint_profiles):
        center_label = position + 1
        center = _query_atom(_mode_values(profile, "tokens", center_mode), center_label)
        center_queries.append(center)
        lost_values = _mode_values(profile, "lost", leaving_mode)
        context_values = _mode_values(profile, "context", context_mode)
        use_context = (
            include_context
            and not lost_values
            and bool(context_values)
            and float(profile.get("context_support", 0.0)) >= 0.50
        )
        context_spec: dict[str, Any] | None = None
        if lost_values:
            leaving = _query_atom(lost_values)
            left_pattern = f"{leaving}{_bond_smarts(profile['lost_bond'])}{center}"
        elif use_context:
            context_label = next_context_label
            next_context_label += 1
            context = _query_atom(context_values, context_label)
            context_spec = {
                "label": context_label,
                "query": context,
                "bond": str(profile["context_bond"]),
                "position": position,
            }
            left_pattern = f"{center}{_bond_smarts(profile['context_bond'])}{context}"
        else:
            left_pattern = center
        context_specs.append(context_spec)
        left_patterns.append(left_pattern)

    product = center_queries[0]
    if context_specs[0] is not None:
        context = context_specs[0]
        product = f"{context['query']}{_bond_smarts(context['bond'])}{product}"
    product = f"{product}{_bond_smarts(formed_bond)}{center_queries[1]}"
    if context_specs[1] is not None:
        context = context_specs[1]
        product = f"{product}{_bond_smarts(context['bond'])}{context['query']}"

    role_spec = {
        "left_patterns": left_patterns,
        "product_pattern": product,
        "formed_bond": formed_bond,
        "contexts": context_specs,
    }
    return f"{'.'.join(left_patterns)}>>{product}", role_spec


def _observed_risk(endpoint_profiles: list[dict[str, Any]]) -> float:
    extra_variants = 0
    aromaticity_mixtures = 0
    for profile in endpoint_profiles:
        for field in ("observed_tokens", "observed_lost", "observed_context"):
            extra_variants += max(0, len(profile.get(field) or []) - 1)
        tokens = set(profile.get("observed_tokens") or [])
        if any(token.islower() for token in tokens) and any(token[:1].isupper() for token in tokens):
            aromaticity_mixtures += 1
    return round(min(0.48, 0.10 + 0.07 * extra_variants + 0.18 * aromaticity_mixtures), 4)


def _class_risk(endpoint_profiles: list[dict[str, Any]]) -> float:
    risk = 0.18
    for profile in endpoint_profiles:
        observed = set(profile.get("observed_tokens") or [])
        lifted = set(profile.get("class_tokens") or [])
        if lifted - observed:
            risk += 0.55
        observed_lost = set(profile.get("observed_lost") or [])
        class_lost = set(profile.get("class_lost") or [])
        if class_lost - observed_lost:
            risk += 0.08
        observed_context = set(profile.get("observed_context") or [])
        class_context = set(profile.get("class_context") or [])
        if class_context - observed_context:
            risk += 0.20
    return round(min(1.0, risk), 4)


def _leaving_class_risk(endpoint_profiles: list[dict[str, Any]]) -> float:
    risk = _observed_risk(endpoint_profiles)
    for profile in endpoint_profiles:
        if set(profile.get("class_lost") or []) - set(profile.get("observed_lost") or []):
            risk += 0.08
    return round(min(0.48, risk), 4)


def _center_class_risk(endpoint_profiles: list[dict[str, Any]]) -> float:
    risk = _observed_risk(endpoint_profiles)
    for profile in endpoint_profiles:
        if set(profile.get("class_tokens") or []) - set(profile.get("observed_tokens") or []):
            risk += 0.55
        if set(profile.get("class_context") or []) - set(profile.get("observed_context") or []):
            risk += 0.20
    return round(min(1.0, risk), 4)


def _candidate(
    candidate_id: str,
    level: str,
    smarts: str,
    principle: str,
    operations: list[str],
    broadness_risk: float,
    role_spec: dict[str, Any],
    evidence_support: float,
) -> dict[str, Any]:
    return {
        "id": candidate_id,
        "level": level,
        "smarts": smarts,
        "principle": principle,
        "generalization_operations": operations,
        "broadness_risk": round(float(broadness_risk), 4),
        "evidence_support": round(float(evidence_support), 4),
        "role_spec": role_spec,
    }


def generate_graph_edit_lattice(
    records: list[dict[str, Any]],
    family: str,
    *,
    deduplicate: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    analyzed_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    for record in records:
        try:
            analyzed_rows.append(analyze_record_graph(record))
        except Exception as exc:
            rejected_rows.append({"index": record.get("index"), "reason": str(exc)})
    if not analyzed_rows:
        raise ValueError(
            "No records could be converted into a one-new-bond graph-edit lattice. "
            "The host generic matcher currently requires at least one newly formed mapped bond."
        )

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in analyzed_rows:
        grouped[row["generic_signature"]].append(row)
    main_signature, main_rows = max(grouped.items(), key=lambda item: len(item[1]))
    endpoint_profiles = [
        _aggregate_endpoint(main_rows, 0),
        _aggregate_endpoint(main_rows, 1),
    ]
    formed_bond = Counter(str(row["formed_bond"]) for row in main_rows).most_common(1)[0][0]
    evidence_support = len(main_rows) / max(1, len(records))

    specific_smarts, specific_roles = _build_smarts(
        endpoint_profiles, formed_bond, "exact", "exact", "exact", True
    )
    observed_smarts, observed_roles = _build_smarts(
        endpoint_profiles, formed_bond, "observed", "observed", "observed", True
    )
    leaving_class_smarts, leaving_class_roles = _build_smarts(
        endpoint_profiles, formed_bond, "observed", "class", "observed", True
    )
    center_class_smarts, center_class_roles = _build_smarts(
        endpoint_profiles, formed_bond, "class", "observed", "class", True
    )
    class_smarts, class_roles = _build_smarts(
        endpoint_profiles, formed_bond, "class", "class", "class", True
    )
    context_free_smarts, context_free_roles = _build_smarts(
        endpoint_profiles, formed_bond, "class", "class", "class", False
    )

    source_counter = Counter(
        row["platform_smarts"] for row in main_rows if row.get("platform_smarts")
    )
    representative_smarts = source_counter.most_common(1)[0][0] if source_counter else specific_smarts
    candidates = [
        _candidate(
            "L0_evidence_representative",
            "evidence_representative",
            representative_smarts,
            "Most-supported exact/RDChiral representative retained as the lower lattice bound.",
            ["select_main_graph_edit_topology", "retain_representative_context"],
            0.0,
            specific_roles,
            evidence_support,
        ),
        _candidate(
            "L1_reaction_core_specific",
            "reaction_core",
            specific_smarts,
            "Reconstructed directly from the formed bond, lost neighbors and persistent one-hop bond evidence.",
            ["project_to_graph_edit_core", "prune_nonpersistent_radius_context"],
            0.05,
            specific_roles,
            evidence_support,
        ),
        _candidate(
            "L2_observed_parent",
            "observed_parent",
            observed_smarts,
            "Merges center/context alternatives with 5% support and low-risk leaving-group alternatives with 1% support.",
            ["merge_supported_atom_alternatives", "merge_supported_leaving_groups"],
            _observed_risk(endpoint_profiles),
            observed_roles,
            evidence_support,
        ),
        _candidate(
            "L3a_leaving_class_parent",
            "leaving_class_parent",
            leaving_class_smarts,
            "Raises only evidence-backed leaving groups to chemical classes while preserving center atom types.",
            ["lift_leaving_groups_to_chemical_classes", "preserve_center_atom_types"],
            _leaving_class_risk(endpoint_profiles),
            leaving_class_roles,
            evidence_support,
        ),
        _candidate(
            "L3b_center_class_parent",
            "center_class_parent",
            center_class_smarts,
            "Raises reaction-center and persistent-context atoms to chemical classes without broadening leaving groups.",
            ["lift_center_atoms_to_chemical_classes", "preserve_observed_leaving_groups"],
            _center_class_risk(endpoint_profiles),
            center_class_roles,
            evidence_support,
        ),
        _candidate(
            "L4_full_chemical_class_parent",
            "full_chemical_class_parent",
            class_smarts,
            "Raises both center atoms and leaving groups to chemical classes while retaining context anchors.",
            ["lift_all_elements_to_chemical_classes", "retain_persistent_context"],
            _class_risk(endpoint_profiles),
            class_roles,
            evidence_support,
        ),
        _candidate(
            "L5_context_free_parent",
            "context_free_parent",
            context_free_smarts,
            "Removes optional persistent context after chemical-class lifting; retained only as a high-risk boundary probe.",
            ["lift_elements_to_chemical_classes", "remove_persistent_context"],
            min(1.0, _class_risk(endpoint_profiles) + 0.30),
            context_free_roles,
            evidence_support,
        ),
    ]

    unique_candidates: list[dict[str, Any]] = []
    seen_smarts: set[str] = set()
    for candidate in candidates:
        if deduplicate and candidate["smarts"] in seen_smarts:
            continue
        seen_smarts.add(candidate["smarts"])
        unique_candidates.append(candidate)

    topology_counts = Counter(row["generic_signature"] for row in analyzed_rows)
    atom_class_counts = Counter(row["atom_class_signature"] for row in main_rows)
    exact_counts = Counter(row["exact_signature"] for row in main_rows)
    evidence = {
        "generator": "graph_edit_lattice_v1",
        "family_label_used_for_naming_only": family,
        "analyzed_record_count": len(analyzed_rows),
        "rejected_record_count": len(rejected_rows),
        "rejected_examples": rejected_rows[:10],
        "main_generic_edit_signature": main_signature,
        "main_topology_count": len(main_rows),
        "main_topology_fraction": round(evidence_support, 4),
        "topology_counts": dict(topology_counts),
        "main_atom_class_signatures": dict(atom_class_counts),
        "main_exact_signatures": dict(exact_counts),
        "formed_bond": formed_bond,
        "endpoint_profiles": endpoint_profiles,
        "lattice_edges": [
            ["L0_evidence_representative", "L1_reaction_core_specific"],
            ["L1_reaction_core_specific", "L2_observed_parent"],
            ["L2_observed_parent", "L3a_leaving_class_parent"],
            ["L2_observed_parent", "L3b_center_class_parent"],
            ["L3a_leaving_class_parent", "L4_full_chemical_class_parent"],
            ["L3b_center_class_parent", "L4_full_chemical_class_parent"],
            ["L4_full_chemical_class_parent", "L5_context_free_parent"],
        ],
        "invariants": [
            "formed mapped bond topology",
            "consensus lost-neighbor positions",
            "persistent one-hop bond anchors when the endpoint has no leaving group",
        ],
        "scope": (
            "Family-agnostic for mapped reactions containing exactly one newly formed bond. "
            "Zero-new-bond and multi-new-bond reactions are reported as unsupported instead of being over-generalized."
        ),
    }
    return unique_candidates, evidence
