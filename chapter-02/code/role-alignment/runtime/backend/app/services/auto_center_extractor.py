from __future__ import annotations

import re
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from typing import Any, Iterable

from app.schemas.reaction import ReactionCenterExtractRequest, ReactionCenterExtractResponse
from app.services.atom_mapper import atom_mapper_service
from app.services.reaction_standardizer import build_reaction

try:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.warning")
except Exception:  # pragma: no cover
    Chem = None


ATOM_MAP_RE = re.compile(r":\d+\]")
HALOGENS = {"F", "Cl", "Br", "I", "At", "Ts"}
CHALCOGENS = {"O", "S", "Se", "Te", "Po", "Lv"}
PNICTOGENS = {"N", "P", "As", "Sb", "Bi", "Mc"}
GROUP13 = {"B", "Al", "Ga", "In", "Tl", "Nh"}
TETRELS = {"Si", "Ge", "Sn", "Pb", "Fl"}
ALKALI_METALS = {"Li", "Na", "K", "Rb", "Cs", "Fr"}
ALKALINE_EARTHS = {"Be", "Mg", "Ca", "Sr", "Ba", "Ra"}
TRANSITION_METALS = {
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
}
F_BLOCK_METALS = {
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Ac",
    "Th",
    "Pa",
    "U",
    "Np",
    "Pu",
    "Am",
    "Cm",
    "Bk",
    "Cf",
    "Es",
    "Fm",
    "Md",
    "No",
    "Lr",
}


@dataclass(frozen=True)
class AtomRef:
    mol_idx: int
    atom_idx: int
    symbol: str
    props: dict[str, Any]
    unmapped_neighbors: Counter[str]


def extract_reaction_center(request: ReactionCenterExtractRequest) -> ReactionCenterExtractResponse:
    diagnostics: dict[str, Any] = {}
    reaction = normalize_reaction_smiles(request.reaction or "")
    mapped_reaction = normalize_reaction_smiles(request.mapped_reaction or "")

    if not reaction and mapped_reaction:
        reaction = mapped_reaction
    elif not reaction:
        reaction, build_diag = build_reaction(request.reactants, request.product or "")
        diagnostics["standardization"] = build_diag
        reaction = normalize_reaction_smiles(reaction or "")

    if not reaction:
        diagnostics["error"] = "Reaction construction failed. Submit either reaction or reactants plus product."
        return empty_response(None, None, "failed", diagnostics)

    mapping_status = "provided" if mapped_reaction else "skipped"
    if not mapped_reaction and ATOM_MAP_RE.search(reaction):
        mapped_reaction = reaction
        mapping_status = "provided"
    elif not mapped_reaction and request.run_mapping:
        mapped_reaction, map_diag = atom_mapper_service.map_reaction(
            reaction,
            backend=request.mapping_backend,
        )
        mapped_reaction = normalize_reaction_smiles(mapped_reaction or "")
        diagnostics["mapping"] = map_diag
        mapping_status = "succeeded" if mapped_reaction else "failed"

    if not mapped_reaction:
        diagnostics["error"] = "No mapped reaction available. Enable mapping or submit mapped_reaction."
        return empty_response(reaction, None, mapping_status, diagnostics)

    if Chem is None:
        diagnostics["error"] = "RDKit is not available in the backend environment."
        return empty_response(reaction, mapped_reaction, mapping_status, diagnostics, extraction_status="failed")

    try:
        analysis = analyze_mapped_reaction(mapped_reaction, radius=request.radius)
    except Exception as exc:
        diagnostics["extraction_error"] = str(exc)
        return empty_response(reaction, mapped_reaction, mapping_status, diagnostics, extraction_status="failed")

    atom_groups = split_center_atom_groups(analysis["center_atoms"])
    return ReactionCenterExtractResponse(
        reaction=reaction,
        mapped_reaction=mapped_reaction,
        mapping_status=mapping_status,
        extraction_status="succeeded" if analysis["events"] else "no_graph_edit_detected",
        events=analysis["events"],
        core_center_atoms=[row for row in analysis["center_atoms"] if row["is_core"]],
        product_retained_core_atoms=atom_groups["product_retained_core_atoms"],
        reactant_only_core_atoms=atom_groups["reactant_only_core_atoms"],
        product_only_core_atoms=atom_groups["product_only_core_atoms"],
        context_atoms=atom_groups["context_atoms"],
        expanded_center_atoms=analysis["center_atoms"],
        center_bonds=[event for event in analysis["events"] if event.get("event") in {"formed_bond", "broken_bond", "changed_bond"}],
        center_summary=analysis["summary"],
        diagnostics=diagnostics,
    )


def empty_response(
    reaction: str | None,
    mapped_reaction: str | None,
    mapping_status: str,
    diagnostics: dict[str, Any],
    extraction_status: str = "failed",
) -> ReactionCenterExtractResponse:
    return ReactionCenterExtractResponse(
        reaction=reaction,
        mapped_reaction=mapped_reaction,
        mapping_status=mapping_status,
        extraction_status=extraction_status,
        events=[],
        core_center_atoms=[],
        product_retained_core_atoms=[],
        reactant_only_core_atoms=[],
        product_only_core_atoms=[],
        context_atoms=[],
        expanded_center_atoms=[],
        center_bonds=[],
        center_summary={
            "core_center_mapnums": [],
            "expanded_center_mapnums": [],
            "center_groups": empty_center_group_summary(),
            "core_atom_count": 0,
            "expanded_atom_count": 0,
            "event_count": 0,
            "event_types": {},
        },
        diagnostics=diagnostics,
    )


def normalize_reaction_smiles(raw: str) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    if ">>" in text:
        left, right = text.split(">>", 1)
        return f"{left.strip()}>>{right.strip()}"
    parts = text.split(">")
    if len(parts) == 3:
        return f"{parts[0].strip()}>>{parts[2].strip()}"
    return text


def split_reaction(mapped_rxn: str) -> tuple[list[str], list[str]]:
    rxn = normalize_reaction_smiles(mapped_rxn)
    if ">>" not in rxn:
        raise ValueError("reaction SMILES is missing >>")
    left, right = rxn.split(">>", 1)
    reactants = [s for s in left.split(".") if s]
    products = [s for s in right.split(".") if s]
    if not reactants or not products:
        raise ValueError("reaction must contain at least one reactant and one product")
    return reactants, products


def parse_mols(smiles_list: list[str], side: str) -> list[Any]:
    mols: list[Any] = []
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"cannot parse {side} SMILES: {smiles}")
        mols.append(mol)
    return mols


def bond_label(bond: Any) -> str:
    if bond.GetIsAromatic():
        return "AROMATIC"
    return str(bond.GetBondType()).upper()


def atom_props(atom: Any) -> dict[str, Any]:
    return {
        "symbol": atom.GetSymbol(),
        "formal_charge": int(atom.GetFormalCharge()),
        "total_h": int(atom.GetTotalNumHs()),
        "degree": int(atom.GetDegree()),
        "is_aromatic": bool(atom.GetIsAromatic()),
        "chiral_tag": str(atom.GetChiralTag()),
    }


def neighbor_signature(neighbor: Any, bond: Any) -> str:
    charge = int(neighbor.GetFormalCharge())
    charge_text = f"{charge:+d}" if charge else ""
    return f"{neighbor.GetSymbol()}{charge_text}:{bond_label(bond)}"


def collect_atom_refs(mols: list[Any]) -> dict[int, AtomRef]:
    refs: dict[int, AtomRef] = {}
    for mol_idx, mol in enumerate(mols):
        for atom in mol.GetAtoms():
            mapnum = int(atom.GetAtomMapNum())
            if not mapnum:
                continue
            unmapped: Counter[str] = Counter()
            for neighbor in atom.GetNeighbors():
                if int(neighbor.GetAtomMapNum()):
                    continue
                bond = mol.GetBondBetweenAtoms(atom.GetIdx(), neighbor.GetIdx())
                unmapped[neighbor_signature(neighbor, bond)] += 1
            refs[mapnum] = AtomRef(
                mol_idx=int(mol_idx),
                atom_idx=int(atom.GetIdx()),
                symbol=atom.GetSymbol(),
                props=atom_props(atom),
                unmapped_neighbors=unmapped,
            )
    return refs


def collect_bonds(mols: list[Any]) -> dict[tuple[int, int], dict[str, Any]]:
    bonds: dict[tuple[int, int], dict[str, Any]] = {}
    for mol_idx, mol in enumerate(mols):
        for bond in mol.GetBonds():
            begin = bond.GetBeginAtom()
            end = bond.GetEndAtom()
            m1 = int(begin.GetAtomMapNum())
            m2 = int(end.GetAtomMapNum())
            if not m1 or not m2:
                continue
            key = tuple(sorted((m1, m2)))
            bonds[key] = {
                "mapnums": list(key),
                "mol_idx": int(mol_idx),
                "bond": bond_label(bond),
                "bond_order": float(bond.GetBondTypeAsDouble()),
                "symbols": {str(m1): begin.GetSymbol(), str(m2): end.GetSymbol()},
            }
    return bonds


def analyze_mapped_reaction(mapped_rxn: str, radius: int = 1) -> dict[str, Any]:
    reactant_smiles, product_smiles = split_reaction(mapped_rxn)
    reactant_mols = parse_mols(reactant_smiles, "reactant")
    product_mols = parse_mols(product_smiles, "product")

    reactant_atoms = collect_atom_refs(reactant_mols)
    product_atoms = collect_atom_refs(product_mols)
    reactant_bonds = collect_bonds(reactant_mols)
    product_bonds = collect_bonds(product_mols)

    events: list[dict[str, Any]] = []
    core: set[int] = set()

    for key in sorted(set(product_bonds) - set(reactant_bonds)):
        info = product_bonds[key]
        maps = [int(x) for x in key]
        core.update(maps)
        events.append(
            {
                "event": "formed_bond",
                "mapnums": maps,
                "bond": info["bond"],
                "signature": pair_signature(maps, product_atoms, reactant_atoms, info["bond"]),
            }
        )

    for key in sorted(set(reactant_bonds) - set(product_bonds)):
        info = reactant_bonds[key]
        maps = [int(x) for x in key]
        core.update(maps)
        events.append(
            {
                "event": "broken_bond",
                "mapnums": maps,
                "bond": info["bond"],
                "signature": pair_signature(maps, reactant_atoms, product_atoms, info["bond"]),
            }
        )

    for key in sorted(set(reactant_bonds) & set(product_bonds)):
        before = reactant_bonds[key]
        after = product_bonds[key]
        if before["bond"] == after["bond"] and abs(before["bond_order"] - after["bond_order"]) <= 1e-6:
            continue
        maps = [int(x) for x in key]
        core.update(maps)
        events.append(
            {
                "event": "changed_bond",
                "mapnums": maps,
                "reactant_bond": before["bond"],
                "product_bond": after["bond"],
                "signature": (
                    f"{pair_signature(maps, reactant_atoms, product_atoms, before['bond'])}"
                    f">{pair_signature(maps, product_atoms, reactant_atoms, after['bond'])}"
                ),
            }
        )

    atom_change_props = ["symbol", "formal_charge", "total_h", "degree", "is_aromatic", "chiral_tag"]
    for mapnum in sorted(set(reactant_atoms) & set(product_atoms)):
        before = reactant_atoms[mapnum]
        after = product_atoms[mapnum]
        changes = {
            prop: {"reactant": before.props.get(prop), "product": after.props.get(prop)}
            for prop in atom_change_props
            if before.props.get(prop) != after.props.get(prop)
        }
        if changes:
            core.add(mapnum)
            events.append(
                {
                    "event": "atom_property_change",
                    "center_mapnum": int(mapnum),
                    "symbol": after.symbol,
                    "changes": changes,
                }
            )

        lost, gained = counter_delta(before.unmapped_neighbors, after.unmapped_neighbors)
        for signature, count in sorted(lost.items()):
            core.add(mapnum)
            events.append(
                {
                    "event": "lost_unmapped_neighbor",
                    "center_mapnum": int(mapnum),
                    "symbol": before.symbol,
                    "neighbor_signature": signature,
                    "count": int(count),
                }
            )
        for signature, count in sorted(gained.items()):
            core.add(mapnum)
            events.append(
                {
                    "event": "gained_unmapped_neighbor",
                    "center_mapnum": int(mapnum),
                    "symbol": after.symbol,
                    "neighbor_signature": signature,
                    "count": int(count),
                }
            )

    expanded = expand_center_maps(reactant_mols + product_mols, core, radius)
    components = edit_components(events, sorted(core))
    exact_signature = signature_from_features(event_to_exact_feature(event) for event in events)
    atom_class_signature = signature_from_features(event_to_atom_class_feature(event) for event in events)
    generic_signature = signature_from_features(event_to_generic_feature(event) for event in events)
    center_atoms = build_center_atom_rows(core, expanded, events, reactant_atoms, product_atoms)
    atom_groups = split_center_atom_groups(center_atoms)

    summary = {
        "core_center_mapnums": sorted(core),
        "expanded_center_mapnums": sorted(expanded),
        "center_groups": center_group_summary(atom_groups),
        "recommended_feature_layers": {
            "primary": "product_retained_core_atoms",
            "auxiliary": "reactant_only_core_atoms",
            "diagnostic": "product_only_core_atoms",
            "context": "context_atoms",
        },
        "core_atom_count": len(core),
        "expanded_atom_count": len(expanded),
        "event_count": len(events),
        "event_types": dict(Counter(event["event"] for event in events)),
        "edit_components": components,
        "component_count": len(components),
        "exact_edit_signature": exact_signature,
        "atom_class_signature": atom_class_signature,
        "generic_edit_signature": generic_signature,
        "reactant_center_fragments": fragment_smiles_by_maps(reactant_mols, expanded),
        "product_center_fragments": fragment_smiles_by_maps(product_mols, expanded),
        "radius": int(max(radius, 0)),
        "mapped_atom_counts": {"reactant": len(reactant_atoms), "product": len(product_atoms)},
    }
    return {
        "events": events,
        "center_atoms": center_atoms,
        "summary": summary,
    }


def symbol_for(mapnum: int, primary: dict[int, AtomRef], fallback: dict[int, AtomRef]) -> str:
    ref = primary.get(mapnum) or fallback.get(mapnum)
    return ref.symbol if ref else "?"


def pair_signature(mapnums: list[int], primary: dict[int, AtomRef], fallback: dict[int, AtomRef], bond: str) -> str:
    symbols = sorted(symbol_for(mapnum, primary, fallback) for mapnum in mapnums)
    return f"{'-'.join(symbols)}:{bond}"


def counter_delta(before: Counter[str], after: Counter[str]) -> tuple[Counter[str], Counter[str]]:
    lost = Counter(before)
    gained = Counter(after)
    lost.subtract(after)
    gained.subtract(before)
    return (
        Counter({key: value for key, value in lost.items() if value > 0}),
        Counter({key: value for key, value in gained.items() if value > 0}),
    )


def expand_center_maps(mols: list[Any], seed: set[int], radius: int) -> set[int]:
    expanded = set(seed)
    frontier = set(seed)
    for _ in range(max(radius, 0)):
        next_frontier: set[int] = set()
        for mol in mols:
            map_to_atom = {int(atom.GetAtomMapNum()): atom for atom in mol.GetAtoms() if int(atom.GetAtomMapNum())}
            for mapnum in frontier:
                atom = map_to_atom.get(mapnum)
                if atom is None:
                    continue
                for neighbor in atom.GetNeighbors():
                    neighbor_map = int(neighbor.GetAtomMapNum())
                    if neighbor_map and neighbor_map not in expanded:
                        next_frontier.add(neighbor_map)
        expanded.update(next_frontier)
        frontier = next_frontier
        if not frontier:
            break
    return expanded


def fragment_smiles_by_maps(mols: list[Any], mapnums: set[int]) -> list[str]:
    fragments: list[str] = []
    for mol in mols:
        atom_ids = [atom.GetIdx() for atom in mol.GetAtoms() if int(atom.GetAtomMapNum()) in mapnums]
        if not atom_ids:
            continue
        try:
            fragments.append(Chem.MolFragmentToSmiles(mol, atomsToUse=atom_ids, canonical=True, isomericSmiles=True))
        except Exception:
            fragments.append("")
    return fragments


def build_center_atom_rows(
    core: set[int],
    expanded: set[int],
    events: list[dict[str, Any]],
    reactant_atoms: dict[int, AtomRef],
    product_atoms: dict[int, AtomRef],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for mapnum in sorted(expanded):
        reactant = reactant_atoms.get(mapnum)
        product = product_atoms.get(mapnum)
        reasons = sorted({event["event"] for event in events if event_mentions_map(event, mapnum)})
        side = "both" if reactant and product else "reactant_only" if reactant else "product_only" if product else "unknown"
        is_core = bool(mapnum in core)
        center_layer = classify_center_layer(is_core, side)
        rows.append(
            {
                "mapnum": int(mapnum),
                "is_core": is_core,
                "symbol": (product or reactant).symbol if (product or reactant) else None,
                "side": side,
                "center_layer": center_layer,
                "feature_usage": feature_usage_for_layer(center_layer),
                "reactant_mol_idx": reactant.mol_idx if reactant else None,
                "reactant_atom_idx": reactant.atom_idx if reactant else None,
                "product_mol_idx": product.mol_idx if product else None,
                "product_atom_idx": product.atom_idx if product else None,
                "reasons": reasons or (["radius_context"] if mapnum not in core else []),
                "reactant_props": reactant.props if reactant else {},
                "product_props": product.props if product else {},
            }
        )
    return rows


def classify_center_layer(is_core: bool, side: str) -> str:
    if not is_core:
        return "context"
    if side == "both":
        return "product_retained_core"
    if side == "reactant_only":
        return "reactant_only_core"
    if side == "product_only":
        return "product_only_core"
    return "unresolved_core"


def feature_usage_for_layer(center_layer: str) -> str:
    usage = {
        "product_retained_core": "primary_yield_feature",
        "reactant_only_core": "auxiliary_leaving_group_or_consumed_fragment",
        "product_only_core": "diagnostic_new_or_unmapped_product_fragment",
        "context": "local_environment",
        "unresolved_core": "diagnostic_unresolved_mapping",
    }
    return usage.get(center_layer, "unknown")


def split_center_atom_groups(center_atoms: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    return {
        "product_retained_core_atoms": [
            row for row in center_atoms if row.get("is_core") and row.get("side") == "both"
        ],
        "reactant_only_core_atoms": [
            row for row in center_atoms if row.get("is_core") and row.get("side") == "reactant_only"
        ],
        "product_only_core_atoms": [
            row for row in center_atoms if row.get("is_core") and row.get("side") == "product_only"
        ],
        "context_atoms": [row for row in center_atoms if not row.get("is_core")],
    }


def center_group_summary(atom_groups: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    labels = {
        "product_retained_core_atoms": "core atoms present in both reactants and products",
        "reactant_only_core_atoms": "core atoms consumed from reactant side, often leaving groups",
        "product_only_core_atoms": "core atoms present only on product side, often new/diagnostic mapping cases",
        "context_atoms": "radius-expanded neighboring atoms for local environment features",
    }
    return {
        key: {
            "count": len(rows),
            "mapnums": [int(row["mapnum"]) for row in rows],
            "description": labels[key],
            "feature_usage": feature_usage_for_layer(rows[0]["center_layer"]) if rows else key.replace("_atoms", ""),
        }
        for key, rows in atom_groups.items()
    }


def empty_center_group_summary() -> dict[str, dict[str, Any]]:
    return center_group_summary(
        {
            "product_retained_core_atoms": [],
            "reactant_only_core_atoms": [],
            "product_only_core_atoms": [],
            "context_atoms": [],
        }
    )


def event_mentions_map(event: dict[str, Any], mapnum: int) -> bool:
    center_mapnum = event.get("center_mapnum")
    if center_mapnum is not None and int(center_mapnum) == int(mapnum):
        return True
    return int(mapnum) in {int(value) for value in event.get("mapnums", [])}


def edit_components(events: list[dict[str, Any]], core_maps: list[int]) -> list[list[int]]:
    graph: dict[int, set[int]] = defaultdict(set)
    for mapnum in core_maps:
        graph[int(mapnum)]
    for event in events:
        maps = [int(value) for value in event.get("mapnums", [])]
        if len(maps) < 2:
            continue
        for start in maps:
            for end in maps:
                if start != end:
                    graph[start].add(end)
    components: list[list[int]] = []
    seen: set[int] = set()
    for node in sorted(graph):
        if node in seen:
            continue
        queue = deque([node])
        seen.add(node)
        component: list[int] = []
        while queue:
            current = queue.popleft()
            component.append(current)
            for neighbor in graph[current]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)
        components.append(sorted(component))
    return components


def canonical_symbol(symbol: Any) -> str:
    text = str(symbol or "?").strip()
    match = re.match(r"([A-Z][a-z]?)", text)
    return match.group(1) if match else text


def atom_class(symbol: Any) -> str:
    symbol_text = canonical_symbol(symbol)
    if symbol_text == "C":
        return "Carbon"
    if symbol_text == "H":
        return "Hydrogen"
    if symbol_text in HALOGENS:
        return "Halogen"
    if symbol_text in GROUP13:
        return "Group13"
    if symbol_text in PNICTOGENS:
        return "Pnictogen"
    if symbol_text in CHALCOGENS:
        return "Chalcogen"
    if symbol_text in TETRELS:
        return "Tetrel"
    if symbol_text in ALKALI_METALS:
        return "AlkaliMetal"
    if symbol_text in ALKALINE_EARTHS:
        return "AlkalineEarthMetal"
    if symbol_text in TRANSITION_METALS:
        return "TransitionMetal"
    if symbol_text in F_BLOCK_METALS:
        return "FBlockMetal"
    return "OtherElement"


def normalize_bond_label(label: Any) -> str:
    return str(label or "UNKNOWN").upper()


def split_pair_signature(signature: str) -> tuple[list[str], str]:
    if ":" not in signature:
        return [signature], "UNKNOWN"
    atom_part, bond = signature.rsplit(":", 1)
    return atom_part.split("-"), normalize_bond_label(bond)


def event_to_exact_feature(event: dict[str, Any]) -> str:
    kind = event.get("event", "unknown")
    if kind == "formed_bond":
        return f"FORM({event.get('signature', '?')})"
    if kind == "broken_bond":
        return f"BREAK({event.get('signature', '?')})"
    if kind == "changed_bond":
        return f"CHANGE({event.get('signature', '?')})"
    if kind in {"lost_unmapped_neighbor", "gained_unmapped_neighbor"}:
        direction = "LOST_UNMAPPED" if str(kind).startswith("lost") else "GAINED_UNMAPPED"
        return f"{direction}({event.get('symbol', '?')}-{event.get('neighbor_signature', '?')})"
    if kind == "atom_property_change":
        props = "+".join(sorted(event.get("changes", {}).keys()))
        return f"ATOM({event.get('symbol', '?')}:{props})"
    return str(kind).upper()


def event_to_atom_class_feature(event: dict[str, Any]) -> str:
    kind = event.get("event", "unknown")
    if kind in {"formed_bond", "broken_bond"}:
        atoms, bond = split_pair_signature(str(event.get("signature", "?")))
        classes = sorted(atom_class(atom) for atom in atoms)
        prefix = "FORM" if kind == "formed_bond" else "BREAK"
        return f"{prefix}({'-'.join(classes)}:{bond})"
    if kind == "changed_bond":
        parts = str(event.get("signature", "?")).split(">", 1)
        if len(parts) == 2:
            left_atoms, left_bond = split_pair_signature(parts[0])
            right_atoms, right_bond = split_pair_signature(parts[1])
            left = f"{'-'.join(sorted(atom_class(atom) for atom in left_atoms))}:{left_bond}"
            right = f"{'-'.join(sorted(atom_class(atom) for atom in right_atoms))}:{right_bond}"
            return f"CHANGE({left}>{right})"
        return f"CHANGE({event.get('signature', '?')})"
    if kind in {"lost_unmapped_neighbor", "gained_unmapped_neighbor"}:
        direction = "LOST_UNMAPPED" if str(kind).startswith("lost") else "GAINED_UNMAPPED"
        neighbor_signature_text = str(event.get("neighbor_signature", "?"))
        neighbor_symbol, bond = (
            neighbor_signature_text.rsplit(":", 1) if ":" in neighbor_signature_text else (neighbor_signature_text, "UNKNOWN")
        )
        return f"{direction}({atom_class(event.get('symbol'))}-{atom_class(neighbor_symbol)}:{normalize_bond_label(bond)})"
    if kind == "atom_property_change":
        props = "+".join(sorted(event.get("changes", {}).keys()))
        return f"ATOM({atom_class(event.get('symbol'))}:{props})"
    return str(kind).upper()


def event_to_generic_feature(event: dict[str, Any]) -> str:
    kind = event.get("event", "unknown")
    if kind == "formed_bond":
        return "FORM_BOND"
    if kind == "broken_bond":
        return "BREAK_BOND"
    if kind == "changed_bond":
        return "CHANGE_BOND"
    if kind == "atom_property_change":
        props = "+".join(sorted(event.get("changes", {}).keys()))
        return f"ATOM_PROPERTY_CHANGE({props})" if props else "ATOM_PROPERTY_CHANGE"
    if kind == "lost_unmapped_neighbor":
        return "LOST_UNMAPPED_NEIGHBOR"
    if kind == "gained_unmapped_neighbor":
        return "GAINED_UNMAPPED_NEIGHBOR"
    return str(kind).upper()


def signature_from_features(features: Iterable[str]) -> str:
    values = sorted(str(value) for value in features if str(value))
    return ";".join(values) if values else "NO_GRAPH_EDIT"
