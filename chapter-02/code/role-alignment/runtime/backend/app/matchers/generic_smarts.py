from __future__ import annotations

import re
from typing import Any

from app.domain.template_models import ReactionTemplate, TemplateInstance, unmatched_instance
from app.matchers.common import (
    find_atom_by_mapnum,
    get_atom_symbol,
    get_neighbors_with_map,
    get_smarts_hits,
    new_bond_maps,
    parse_mapped_reaction,
    safe_mapnum,
)

try:
    from rdkit import Chem
except Exception:  # pragma: no cover - handled by common.require_rdkit
    Chem = None


def match_generic_smarts_template(mapped_rxn: str, template: ReactionTemplate) -> TemplateInstance:
    try:
        reactant_mols, prod_mol, _prod_map2idx = parse_mapped_reaction(mapped_rxn)
    except Exception as exc:
        return unmatched_instance(template, str(exc))

    new_bonds = new_bond_maps(reactant_mols, prod_mol)
    required = max(1, int(template.required_new_bonds or 1))
    if len(new_bonds) < required:
        return unmatched_instance(
            template,
            "No enough newly formed mapped bonds were detected for this template.",
            {"new_bonds": [sorted(list(pair)) for pair in new_bonds], "required_new_bonds": required},
        )

    candidate = find_reaction_smarts_candidate(template.reaction_smarts, reactant_mols, prod_mol, new_bonds, required)
    if candidate is None:
        return unmatched_instance(
            template,
            "No reaction SMARTS candidate passed reactant SMARTS and product new-bond confirmation.",
            {"new_bonds": [sorted(list(pair)) for pair in new_bonds], "reaction_smarts": template.reaction_smarts},
        )

    return instantiate_generic_roles(template, reactant_mols, prod_mol, new_bonds, candidate)


def find_reaction_smarts_candidate(
    reaction_smarts: list[str],
    reactant_mols: list[tuple[Any, dict[int, int]]],
    prod_mol: Any,
    new_bonds: set[frozenset[int]],
    required_new_bonds: int,
) -> dict[str, Any] | None:
    if Chem is None:
        return None

    for smarts in reaction_smarts:
        if ">>" not in smarts:
            continue
        left, right = smarts.split(">>", 1)
        product_patterns = [part for part in right.split(".") if part]
        for product_pattern in product_patterns:
            query = Chem.MolFromSmarts(product_pattern)
            if query is None:
                continue
            query_atom_labels = [atom.GetAtomMapNum() for atom in query.GetAtoms()]
            for hit in prod_mol.GetSubstructMatches(query):
                label_to_product_map: dict[int, int] = {}
                product_label_order: list[int] = []
                for query_idx, product_idx in enumerate(hit):
                    label = int(query_atom_labels[query_idx] or 0)
                    if not label:
                        continue
                    atom_map = safe_mapnum(prod_mol.GetAtomWithIdx(product_idx))
                    if atom_map is None:
                        continue
                    label_to_product_map[label] = atom_map
                    product_label_order.append(label)

                formed_pairs: list[dict[str, Any]] = []
                for bond in query.GetBonds():
                    label_a = int(query.GetAtomWithIdx(bond.GetBeginAtomIdx()).GetAtomMapNum() or 0)
                    label_b = int(query.GetAtomWithIdx(bond.GetEndAtomIdx()).GetAtomMapNum() or 0)
                    if not label_a or not label_b:
                        continue
                    map_a = label_to_product_map.get(label_a)
                    map_b = label_to_product_map.get(label_b)
                    if map_a is None or map_b is None:
                        continue
                    pair = frozenset((map_a, map_b))
                    if pair in new_bonds:
                        formed_pairs.append({"labels": [label_a, label_b], "maps": [map_a, map_b]})

                if len(formed_pairs) < required_new_bonds:
                    continue

                for oriented_label_map in product_label_map_orientations(label_to_product_map, formed_pairs):
                    oriented_formed_pairs = formed_pairs_for_orientation(formed_pairs, oriented_label_map, new_bonds)
                    if len(oriented_formed_pairs) < required_new_bonds:
                        continue
                    reactant_matches = match_reactant_side(left, reactant_mols, oriented_label_map)
                    if not reactant_matches["matched_all"]:
                        continue
                    core_maps = ordered_core_maps(oriented_formed_pairs)
                    return {
                        "smarts": smarts,
                        "product_pattern": product_pattern,
                        "product_hit": list(hit),
                        "product_label_order": product_label_order,
                        "label_to_product_map": oriented_label_map,
                        "reactant_label_maps": reactant_matches["label_maps"],
                        "reactant_pattern_matches": reactant_matches["pattern_matches"],
                        "formed_pairs": oriented_formed_pairs,
                        "core_maps": core_maps,
                    }
    return None


def product_label_map_orientations(
    label_to_product_map: dict[int, int],
    formed_pairs: list[dict[str, Any]],
) -> list[dict[int, int]]:
    orientations = [dict(label_to_product_map)]
    for pair in formed_pairs:
        labels = pair.get("labels", [])
        maps = pair.get("maps", [])
        if len(labels) != 2 or len(maps) != 2:
            continue
        label_a, label_b = int(labels[0]), int(labels[1])
        map_a, map_b = int(maps[0]), int(maps[1])
        if label_a == label_b or map_a == map_b:
            continue
        expanded: list[dict[int, int]] = []
        for orientation in orientations:
            expanded.append(orientation)
            swapped = dict(orientation)
            swapped[label_a] = map_b
            swapped[label_b] = map_a
            expanded.append(swapped)
        orientations = dedupe_label_maps(expanded)
    return orientations


def dedupe_label_maps(items: list[dict[int, int]]) -> list[dict[int, int]]:
    seen: set[tuple[tuple[int, int], ...]] = set()
    unique: list[dict[int, int]] = []
    for item in items:
        key = tuple(sorted((int(label), int(atom_map)) for label, atom_map in item.items()))
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique


def formed_pairs_for_orientation(
    formed_pairs: list[dict[str, Any]],
    label_to_product_map: dict[int, int],
    new_bonds: set[frozenset[int]],
) -> list[dict[str, Any]]:
    oriented: list[dict[str, Any]] = []
    for pair in formed_pairs:
        labels = [int(label) for label in pair.get("labels", [])]
        if len(labels) != 2:
            continue
        map_a = label_to_product_map.get(labels[0])
        map_b = label_to_product_map.get(labels[1])
        if map_a is None or map_b is None:
            continue
        maps = [int(map_a), int(map_b)]
        if frozenset(maps) in new_bonds:
            oriented.append({"labels": labels, "maps": maps})
    return oriented


def match_reactant_side(
    left_smarts: str,
    reactant_mols: list[tuple[Any, dict[int, int]]],
    label_to_product_map: dict[int, int],
) -> dict[str, Any]:
    label_maps: dict[int, int] = {}
    pattern_matches: list[dict[str, Any]] = []
    patterns = [part for part in left_smarts.split(".") if part]
    if Chem is None:
        return {"label_maps": label_maps, "pattern_matches": pattern_matches, "matched_all": False, "missing_patterns": patterns}

    missing_patterns: list[str] = []
    for pattern in patterns:
        query = Chem.MolFromSmarts(pattern)
        if query is None:
            missing_patterns.append(pattern)
            continue
        labels = [int(atom.GetAtomMapNum() or 0) for atom in query.GetAtoms()]
        accepted = None
        for mol_idx, (mol, _map2idx) in enumerate(reactant_mols):
            for hit in mol.GetSubstructMatches(query):
                current: dict[int, int] = {}
                for query_idx, atom_idx in enumerate(hit):
                    label = labels[query_idx]
                    if not label:
                        continue
                    atom_map = safe_mapnum(mol.GetAtomWithIdx(atom_idx))
                    if atom_map is None:
                        continue
                    current[label] = atom_map
                if not current:
                    continue
                consistent = all(
                    label not in label_to_product_map or atom_map == label_to_product_map[label]
                    for label, atom_map in current.items()
                )
                normalized = dict(current)
                if not consistent:
                    expected_maps = {
                        label_to_product_map[label]
                        for label in current
                        if label in label_to_product_map
                    }
                    observed_maps = set(current.values())
                    consistent = bool(expected_maps) and expected_maps.issubset(observed_maps)
                    if consistent:
                        for label in current:
                            if label in label_to_product_map:
                                normalized[label] = label_to_product_map[label]
                if consistent:
                    accepted = {"pattern": pattern, "mol_idx": mol_idx, "hit": list(hit), "label_maps": normalized}
                    break
            if accepted is not None:
                break
        if accepted is not None:
            label_maps.update(accepted["label_maps"])
            pattern_matches.append(accepted)
        else:
            missing_patterns.append(pattern)
    return {
        "label_maps": label_maps,
        "pattern_matches": pattern_matches,
        "matched_all": bool(patterns) and not missing_patterns,
        "missing_patterns": missing_patterns,
    }


def ordered_core_maps(formed_pairs: list[dict[str, Any]]) -> list[int]:
    maps: list[int] = []
    for pair in formed_pairs:
        for atom_map in pair["maps"]:
            if atom_map not in maps:
                maps.append(atom_map)
    return maps


def instantiate_generic_roles(
    template: ReactionTemplate,
    reactant_mols: list[tuple[Any, dict[int, int]]],
    prod_mol: Any,
    new_bonds: set[frozenset[int]],
    candidate: dict[str, Any],
) -> TemplateInstance:
    roles = {role: None for role in template.feature_roles}
    role_symbols = {role: None for role in template.feature_roles}
    role_local_idx = {role: None for role in template.feature_roles}
    group_mol_index: dict[str, int] = {"P": 0}

    reactant_atoms = build_reactant_atom_index(reactant_mols)
    product_atoms = build_product_atom_index(prod_mol)
    core_maps = list(candidate.get("core_maps") or [])
    leaving_maps = [
        atom_map
        for label, atom_map in candidate.get("reactant_label_maps", {}).items()
        if label not in candidate.get("label_to_product_map", {})
    ]
    context_maps = collect_context_maps(core_maps, leaving_maps, reactant_atoms)

    core_roles = [
        role
        for role in template.feature_roles
        if is_reaction_center_group(template.role_groups.get(role)) or is_core_role_name(role)
    ]
    product_roles = [
        role
        for role in template.feature_roles
        if template.role_groups.get(role) == "P" or role.startswith("P_")
    ]
    hal_roles = [
        role
        for role in template.feature_roles
        if role not in core_roles
        and role not in product_roles
        and (is_leaving_group(template.role_groups.get(role)) or any(token in role.lower() for token in ("hal", "leaving", "x_")))
    ]
    context_roles = [
        role
        for role in template.feature_roles
        if role not in core_roles
        and role not in product_roles
        and role not in hal_roles
        and (is_local_environment_group(template.role_groups.get(role)) or is_context_role_name(role))
    ]
    remaining_roles = [
        role
        for role in template.feature_roles
        if role not in core_roles and role not in product_roles and role not in hal_roles and role not in context_roles
    ]

    assign_role_set(core_roles, core_maps, roles, role_symbols, role_local_idx, template, group_mol_index, reactant_atoms, product_atoms, "reactant")
    assign_role_set(product_roles, core_maps, roles, role_symbols, role_local_idx, template, group_mol_index, reactant_atoms, product_atoms, "product")
    assign_role_set(hal_roles, leaving_maps, roles, role_symbols, role_local_idx, template, group_mol_index, reactant_atoms, product_atoms, "reactant")
    assign_role_set(context_roles, context_maps, roles, role_symbols, role_local_idx, template, group_mol_index, reactant_atoms, product_atoms, "reactant")

    remaining_pool = [atom_map for atom_map in [*leaving_maps, *context_maps] if atom_map not in set(roles.values())]
    assign_role_set(remaining_roles, remaining_pool, roles, role_symbols, role_local_idx, template, group_mol_index, reactant_atoms, product_atoms, "reactant")

    return TemplateInstance(
        template_name=template.name,
        family=template.family,
        superfamily=template.superfamily,
        matched=True,
        roles=roles,
        role_symbols=role_symbols,
        role_local_idx=role_local_idx,
        role_groups=template.role_groups,
        group_mol_index=group_mol_index,
        smarts_matches={
            "generic_reaction_smarts": candidate.get("smarts"),
            "product_pattern": candidate.get("product_pattern"),
            "product_hit": candidate.get("product_hit"),
            "reactant_pattern_matches": candidate.get("reactant_pattern_matches", []),
        },
        diagnostics={
            "matching_strategy": "generic_reaction_smarts_new_bond_confirmation",
            "new_bonds": [sorted(list(pair)) for pair in new_bonds],
            "confirmed_core_maps": core_maps,
            "leaving_maps": leaving_maps,
            "scope_note": "Generic matcher is intended for user-added derived templates; expert matchers remain preferred for built-in templates.",
        },
    )


def build_reactant_atom_index(reactant_mols: list[tuple[Any, dict[int, int]]]) -> dict[int, dict[str, Any]]:
    index: dict[int, dict[str, Any]] = {}
    for mol_idx, (mol, _map2idx) in enumerate(reactant_mols):
        for atom in mol.GetAtoms():
            atom_map = safe_mapnum(atom)
            if atom_map is not None and atom_map not in index:
                index[atom_map] = {"mol_idx": mol_idx, "atom": atom}
    return index


def build_product_atom_index(prod_mol: Any) -> dict[int, Any]:
    index: dict[int, Any] = {}
    for atom in prod_mol.GetAtoms():
        atom_map = safe_mapnum(atom)
        if atom_map is not None:
            index[atom_map] = atom
    return index


def collect_context_maps(core_maps: list[int], leaving_maps: list[int], reactant_atoms: dict[int, dict[str, Any]]) -> list[int]:
    blocked = set(core_maps) | set(leaving_maps)
    context: list[int] = []
    for atom_map in core_maps:
        record = reactant_atoms.get(atom_map)
        if not record:
            continue
        atom = record["atom"]
        for neighbor in get_neighbors_with_map(atom, max_neighbors=4):
            nb_map = safe_mapnum(neighbor)
            if nb_map is None or nb_map in blocked or nb_map in context:
                continue
            context.append(nb_map)
    return context


def assign_role_set(
    role_names: list[str],
    atom_maps: list[int],
    roles: dict[str, int | None],
    role_symbols: dict[str, str | None],
    role_local_idx: dict[str, int | None],
    template: ReactionTemplate,
    group_mol_index: dict[str, int],
    reactant_atoms: dict[int, dict[str, Any]],
    product_atoms: dict[int, Any],
    side: str,
) -> None:
    used_maps: set[int] = set()
    for index, role in enumerate(role_names):
        atom_map = pick_atom_map_for_role(role, atom_maps, used_maps, template, reactant_atoms)
        if atom_map is None:
            continue
        used_maps.add(atom_map)
        roles[role] = atom_map
        group = template.role_groups.get(role)
        if side == "product":
            atom = product_atoms.get(atom_map)
            role_symbols[role] = get_atom_symbol(atom)
            role_local_idx[role] = atom.GetIdx() if atom is not None else None
            if group:
                group_mol_index[group] = 0
            continue

        record = reactant_atoms.get(atom_map)
        atom = record["atom"] if record else None
        role_symbols[role] = get_atom_symbol(atom)
        role_local_idx[role] = atom.GetIdx() if atom is not None else None
        if group and group != "P" and record and group not in group_mol_index:
            group_mol_index[group] = int(record["mol_idx"])


def is_reaction_center_group(group: str | None) -> bool:
    return bool(group) and (group == "ReactionCenter" or group.endswith("_ReactionCenter"))


def is_local_environment_group(group: str | None) -> bool:
    return bool(group) and (group == "LocalEnvironment" or group.endswith("_LocalEnvironment"))


def is_leaving_group(group: str | None) -> bool:
    return bool(group) and (group == "LeavingGroup" or group.endswith("_LeavingGroup"))


def is_core_role_name(role: str) -> bool:
    return role.startswith("Core_") or bool(re.match(r"(?:P_)?R\d+_Core_", role))


def is_context_role_name(role: str) -> bool:
    return role.startswith("Context_") or bool(re.match(r"(?:P_)?R\d+_Context_", role))


def role_reactant_mol_idx(role: str, group: str | None) -> int | None:
    for text in (role, group or ""):
        match = re.search(r"(?:^|_)R(\d+)(?:_|$)", text)
        if match:
            return int(match.group(1)) - 1
    return None


def pick_atom_map_for_role(
    role: str,
    atom_maps: list[int],
    used_maps: set[int],
    template: ReactionTemplate,
    reactant_atoms: dict[int, dict[str, Any]],
) -> int | None:
    if not atom_maps:
        return None
    group = template.role_groups.get(role)
    target_mol_idx = role_reactant_mol_idx(role, group)
    candidates = [atom_map for atom_map in atom_maps if atom_map not in used_maps]
    if target_mol_idx is not None:
        for atom_map in candidates:
            record = reactant_atoms.get(atom_map)
            if record and int(record["mol_idx"]) == target_mol_idx:
                return atom_map
        for atom_map in atom_maps:
            record = reactant_atoms.get(atom_map)
            if record and int(record["mol_idx"]) == target_mol_idx:
                return atom_map
    if candidates:
        return candidates[0]
    return atom_maps[0]
