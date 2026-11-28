"""Learn and apply a fixed A/B convention to unordered reaction records."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem

from common import (
    _weighted_jaccard,
    aggregate_endpoint,
    atom_token,
    bond_token,
    build_candidates,
    clear_atom_maps,
    core_template,
    endpoint_feature_tokens,
    fit_role_model,
    match_without_explicit_hydrogens,
    technical_profile,
)
from app.services.atom_mapper import AtomMapperService


def parse_molecule(smiles):
    mol = Chem.MolFromSmiles(smiles, sanitize=True)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError('invalid_smiles')
    return mol


def structure_key(mol):
    return Chem.MolToSmiles(clear_atom_maps(mol), isomericSmiles=True)


def prepare(reaction, mapper=None):
    """Extract graph edits before any template or role-order assumption."""
    try:
        fields = reaction.strip().split('>')
        if len(fields) != 3:
            raise ValueError('reaction_format_expected')
        left, agents, right = fields
        source_components = left.split('.')
        original = [parse_molecule(part) for part in source_components]
        if not right or '.' in right:
            raise ValueError('one_target_product_required')
        product = parse_molecule(right)
        source_positions = defaultdict(list)
        for index, mol in enumerate(original):
            source_positions[structure_key(mol)].append(index)
        mapped = f'{left}>>{right}'
        mapped_by_tool = False
        if not any(a.GetAtomMapNum() for a in product.GetAtoms()):
            if mapper is None:
                raise ValueError('product_atom_mapping_required')
            # Present the same component order to the mapper for every input permutation.
            canonical_left = '.'.join(sorted(key for key in source_positions for _ in source_positions[key]))
            mapped, diagnostics = mapper.map_reaction(f'{canonical_left}>>{structure_key(product)}', 'localmapper')
            if not mapped or diagnostics.get('confident') is False:
                raise ValueError('local_mapping_failed_or_uncertain')
            mapped_by_tool = True
        mapped_left, mapped_right = mapped.split('>>')
        components = [parse_molecule(part) for part in mapped_left.split('.')]
        target = parse_molecule(mapped_right)
        if structure_key(target) != structure_key(product):
            raise ValueError('target_changed_during_mapping')
        reactant_maps = {}
        for mol in components:
            for atom in mol.GetAtoms():
                number = atom.GetAtomMapNum()
                if number:
                    if number in reactant_maps:
                        raise ValueError('duplicate_reactant_atom_map')
                    reactant_maps[number] = atom.GetAtomicNum()
        product_maps = set()
        for atom in target.GetAtoms():
            if atom.GetAtomicNum() == 1:
                continue
            number = atom.GetAtomMapNum()
            if number in product_maps or reactant_maps.get(number) != atom.GetAtomicNum():
                raise ValueError('incomplete_or_inconsistent_product_mapping')
            product_maps.add(number)
        profile = technical_profile({'index': 0, 'mapped_reaction': mapped})
        if not profile['single_form']:
            raise ValueError(profile['reason'])
        pair = profile['canonical_endpoints']
        if pair[0]['component_index'] == pair[1]['component_index']:
            raise ValueError('intramolecular_formation')
        product_atoms = {atom.GetAtomMapNum(): atom.GetIdx() for atom in target.GetAtoms()}
        for endpoint in pair:
            mapped_index = endpoint['component_index']
            mol = components[mapped_index]
            key = structure_key(mol)
            if mapped_by_tool and len(source_positions[key]) != 1:
                raise ValueError('mapped_component_origin_ambiguous')
            source_index = source_positions[key][0] if mapped_by_tool else mapped_index
            original_mol = original[source_index]
            center = next(a for a in mol.GetAtoms() if a.GetAtomMapNum() == endpoint['map'])
            if mapped_by_tool:
                query = clear_atom_maps(mol)
                matches = clear_atom_maps(original_mol).GetSubstructMatches(
                    query, uniquify=False, useChirality=True,
                )
                centers = {match[center.GetIdx()] for match in matches}
                if len(centers) != 1:
                    raise ValueError('source_center_index_ambiguous')
                source_center = centers.pop()
            else:
                matches = [range(mol.GetNumAtoms())]
                source_center = center.GetIdx()
            distances = Chem.GetDistanceMatrix(original_mol)[source_center]
            changed_atoms = []
            for bond in center.GetBonds():
                neighbor = bond.GetOtherAtom(center)
                if neighbor.GetAtomicNum() == 1:
                    continue
                product_neighbor = product_atoms.get(neighbor.GetAtomMapNum()) if neighbor.GetAtomMapNum() else None
                remaining = (target.GetBondBetweenAtoms(product_atoms[endpoint['map']], product_neighbor)
                             if product_neighbor is not None else None)
                if remaining is None or remaining.GetBondType() != bond.GetBondType():
                    changed_atoms.extend(match[neighbor.GetIdx()] for match in matches)
            endpoint.update(
                source_component_index_0b=source_index,
                source_center_index_0b=source_center,
                canonical_smiles=key,
                source_smiles=source_components[source_index],
                changed_neighbor_indices_0b=sorted(set(changed_atoms)),
                neighbor_shells_0b=[
                    [a.GetIdx() for a in original_mol.GetAtoms()
                     if a.GetAtomicNum() > 1 and distances[a.GetIdx()] == radius]
                    for radius in range(3)
                ],
            )
        a, b = (endpoint['map'] for endpoint in pair)
        return dict(status='prepared', endpoints=pair, mapped_reaction=mapped,
                    agents=agents, source_components=source_components, source_product=right,
                    target_smiles=structure_key(target),
                    formed_bond=bond_token(target.GetBondBetweenAtoms(product_atoms[a], product_atoms[b])))
    except ValueError as error:
        return dict(status='review', reason=str(error))


def _assign(pair, model):
    prototypes = model['prototype_probabilities']
    tokens = [endpoint_feature_tokens(endpoint) for endpoint in pair]
    scores = [[_weighted_jaccard(tokens[i], prototypes[j]) for j in range(2)] for i in range(2)]
    direct, swapped = scores[0][0] + scores[1][1], scores[0][1] + scores[1][0]
    margin = abs(direct - swapped)
    if math.isclose(direct, swapped, abs_tol=1e-12) or margin < model['ambiguity_margin_threshold']:
        return None, margin, 'role_margin_low'
    indices = (0, 1) if direct > swapped else (1, 0)
    for slot, index in enumerate(indices):
        center = f"CENTER={pair[index]['token']}"
        if center not in prototypes[slot] or scores[index][slot] < model['minimum_side_similarity']:
            return None, margin, 'role_outside_training_support'
    return [pair[i] for i in indices], margin, ''


def fit(prepared, anchor_a_smiles=None):
    """Fit from training records only. An optional training anchor fixes the A name."""
    unique = {}
    for row in prepared:
        if row['status'] != 'prepared':
            continue
        # Repeated condition rows with identical structure/edit evidence get one vote.
        key = (row['formed_bond'], tuple(sorted(
            (e['canonical_smiles'], tuple(sorted(endpoint_feature_tokens(e)))) for e in row['endpoints']
        )))
        unique.setdefault(key, dict(endpoints=row['endpoints'], formed_bond=row['formed_bond'], support_count=1))
    if not unique:
        raise ValueError('训练批次没有检出的分子间单一成键记录。')
    rows = [unique[key] for key in sorted(unique)]
    model, _ = fit_role_model(rows)
    model['minimum_side_similarity'] = 0.25
    if anchor_a_smiles:
        key = structure_key(parse_molecule(anchor_a_smiles))
        slots = set()
        for row in rows:
            pair, _, _ = _assign(row['endpoints'], model)
            if pair:
                slots.update(i for i, endpoint in enumerate(pair) if endpoint['canonical_smiles'] == key)
        if len(slots) != 1:
            raise ValueError('A 侧锚点必须在训练批次中唯一对应一个角色。')
        if slots == {1}:
            model['prototype_probabilities'].reverse()
            model['prototype_signatures'].reverse()
            model['prototype_order_keys'].reverse()

    aligned = []
    for row in rows:
        pair, _, _ = _assign(row['endpoints'], model)
        if pair:
            aligned.append({**row, 'endpoints': pair})
    if not aligned:
        raise ValueError('训练批次的两侧无法可靠区分。')
    formed = sorted(Counter(row['formed_bond'] for row in aligned).items(), key=lambda item: (-item[1], item[0]))[0][0]
    family_rows = [row for row in aligned if row['formed_bond'] == formed]
    profiles = [aggregate_endpoint(family_rows, i) for i in range(2)]
    candidate = build_candidates(profiles, formed)['balanced']
    return dict(schema_version=1, model=model, formed_bond=formed, parent_smarts=candidate['smarts'],
                training_unique_edits=len(rows), template_training_edits=len(family_rows))


def apply(prepared, package, verify_parent=True):
    if prepared['status'] != 'prepared':
        return prepared.copy()
    if prepared['formed_bond'] != package['formed_bond']:
        return dict(status='review', reason='formed_bond_outside_training_support')
    pair, margin, reason = _assign(prepared['endpoints'], package['model'])
    if pair is None:
        return dict(status='review', reason=reason, role_margin=margin)
    positions = [item['source_component_index_0b'] for item in pair]
    spectators = [value for i, value in enumerate(prepared['source_components']) if i not in positions]
    ordered = '.'.join([item['source_smiles'] for item in pair] + spectators)
    result = dict(status='aligned', role_margin=margin, A=pair[0], B=pair[1],
                  target_smiles=prepared['target_smiles'],
                  ordered_reaction=f"{ordered}>{prepared['agents']}>{prepared['source_product']}")
    if verify_parent:
        template = core_template('inferred_parent', 'batch', [package['parent_smarts']])
        instance = match_without_explicit_hydrogens(prepared['mapped_reaction'], template)
        result['parent_agrees'] = bool(instance.matched and [instance.roles.get('Core_A_1'),
                                       instance.roles.get('Core_B_1')] == [item['map'] for item in pair])
        result['feature_ready'] = result['parent_agrees']
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('fit', 'apply'))
    parser.add_argument('input', type=Path, help='UTF-8 text, one reaction per line, or CSV with reaction/mapped_reaction')
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--anchor-a', help='Optional training substrate SMILES to name role A')
    args = parser.parse_args()
    if args.input.suffix.lower() == '.csv':
        with args.input.open(encoding='utf-8-sig', newline='') as f:
            rows = [(row.get('id') or str(i), row.get('mapped_reaction') or row.get('reaction') or '')
                    for i, row in enumerate(csv.DictReader(f), 1)]
    else:
        rows = [(str(i), line) for i, line in enumerate(args.input.read_text(encoding='utf-8-sig').splitlines(), 1)
                if line.strip()]
    mapper = AtomMapperService()
    prepared = [(key, prepare(reaction, mapper)) for key, reaction in rows]
    if args.mode == 'fit':
        package = fit([row for _, row in prepared], args.anchor_a)
        args.package.write_text(json.dumps(package, ensure_ascii=False, indent=2), encoding='utf-8')
    else:
        package = json.loads(args.package.read_text(encoding='utf-8'))
    results = [dict(id=key, **apply(row, package)) for key, row in prepared]
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print(dict(Counter(row['status'] for row in results)))


if __name__ == '__main__':
    main()
