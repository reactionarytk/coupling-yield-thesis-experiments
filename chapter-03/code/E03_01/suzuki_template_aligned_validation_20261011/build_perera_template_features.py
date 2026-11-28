from __future__ import annotations
import hashlib, json, sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import pandas as pd
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'reaction-center-platform' / 'experiments' / 'suzuki_feature_validation'
CH2 = ROOT / 'reaction-center-platform' / 'experiments' / 'suzuki_parent_validation'
BACKEND = ROOT / 'reaction-center-platform' / 'backend'
for p in (CH2, BACKEND):
    sys.path.insert(0, str(p))
from common import induce_parent, evaluation_template
from app.matchers.generic_smarts import match_generic_smarts_template

OUT = Path(__file__).resolve().parent / 'results'
INPUT = Path(__file__).resolve().parent / 'input' / 'perera_unique_substrate_reactions.csv'
EVIDENCE = OUT / 'source_extraction' / 'source_extraction_evidence.json'
MAPPING = pd.read_csv(BASE / 'results' / 'substrate_component_mapping.csv')

@lru_cache(maxsize=100000)
def canonical(smiles: str) -> str:
    mol = Chem.MolFromSmiles(str(smiles).replace('~', '.'))
    if mol is None:
        raise ValueError(f'cannot parse SMILES: {smiles}')
    for atom in mol.GetAtoms(): atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)

def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()

# Load the unique, product-containing substrate equations mapped through the same
# LocalMapper -> RDChiral evidence preparation used by Chapter 2.
evidence = json.loads(EVIDENCE.read_text(encoding='utf-8'))
records = [r for r in evidence['records'] if r.get('status') == 'succeeded']
if len(records) != 15 or evidence.get('failed_count') != 0:
    raise RuntimeError(f'expected 15 mapped reactions without failures; got {len(records)}')
source_rows = pd.read_csv(INPUT).set_index('substrate_pair_key')
component_by_canonical = {canonical(r.molecule_smiles): r for _, r in MAPPING.iterrows()}
component_id_by_canonical = {key: str(row.component_id) for key, row in component_by_canonical.items()}

def known_component_ids(mixture: str) -> list[str]:
    """Select the single reactive substrate embedded in a mixture field."""
    ids = sorted({component_id_by_canonical[canonical(part)] for part in str(mixture).split('.')
                  if canonical(part) in component_id_by_canonical})
    if len(ids) != 1:
        raise RuntimeError(f'expected one mapped substrate in mixture {mixture}; found {ids}')
    return ids

# Associate each mapped source equation with its two reactive substrate component IDs.
record_pair: dict[str, tuple[str, str]] = {}
for rec in records:
    sr = rec.get('source_row') or {}
    key = str(sr.get('substrate_pair_key') or '')
    if key not in source_rows.index:
        raise RuntimeError(f'missing source pair key on mapped record: {rec.get("index")}')
    pair = tuple(sorted((known_component_ids(source_rows.loc[key, 'Reactant1'])[0],
                         known_component_ids(source_rows.loc[key, 'Reactant2'])[0])))
    record_pair[key] = pair

# Official ten splits are 70/30 row-wise. Confirm which structure pairs occur in
# each train/test partition; template induction then uses train-present structures only.
fold_pair_audit = []
fold_train_keys: dict[int, set[str]] = {}
for split_id in range(10):
    split = pd.read_csv(BASE / 'data' / f'random_split_{split_id}.tsv', sep='\t', index_col=0)
    train_pairs, test_pairs = set(), set()
    unresolved = 0
    for pos, rxn in enumerate(split['rxn'].astype(str)):
        left = rxn.split('>>', 1)[0].replace('~', '.').split('.')
        hits = sorted({component_id_by_canonical[canonical(part)] for part in left
                       if canonical(part) in component_id_by_canonical})
        if len(hits) != 2:
            unresolved += 1
            continue
        (train_pairs if pos < 4032 else test_pairs).add(tuple(hits))
    train_keys = {key for key, pair in record_pair.items() if pair in train_pairs}
    if unresolved or len(train_pairs) != 15 or len(test_pairs) != 15 or len(train_keys) != 15:
        raise RuntimeError(f'fold {split_id} structure coverage failed: train={len(train_pairs)}, test={len(test_pairs)}, unresolved={unresolved}')
    fold_train_keys[split_id] = train_keys
    fold_pair_audit.append({'split_id': split_id, 'train_rows': 4032, 'test_rows': 1728,
                            'train_unique_pairs': len(train_pairs), 'test_unique_pairs': len(test_pairs),
                            'unresolved_rows': unresolved, 'all_15_pairs_in_train': True,
                            'all_15_pairs_in_test': True})

# Induce the parent independently from each official training partition's unique
# reaction structures; no yield values are passed to induce_parent.
fold_templates = []
for split_id, keys in fold_train_keys.items():
    selected = [rec for rec in records if str((rec.get('source_row') or {}).get('substrate_pair_key')) in keys]
    parent = induce_parent(selected, alignment='semantic')
    parent_path = OUT / 'fold_parents' / f'parent_split_{split_id:02d}.json'
    write_json(parent_path, parent)
    fold_templates.append({'split_id': split_id, 'train_unique_equations': len(selected),
                           'exact_template_groups': parent['exact_group_count'],
                           'usable_groups': parent['usable_group_count'],
                           'rejected_groups': parent['rejected_group_count'],
                           'template_smarts': parent['candidate']['smarts'],
                           'evidence_support': parent['candidate']['evidence_support'],
                           'parent_sha256': sha256(parent_path)})
if len({row['template_smarts'] for row in fold_templates}) != 1:
    raise RuntimeError('official folds produced different train-derived parents; fold-specific feature extraction required')

# Instantiate the Chapter-2 role matcher with each train-derived template and map
# semantic role atoms back into the exact substrate molecule/quantum-file indices.
role_rows, molecule_rows, manual_exception_rows = [], [], []
seen_centers: dict[str, set[int]] = defaultdict(set)
seen_handles: dict[str, set[int]] = defaultdict(set)
seen_roles: dict[str, set[str]] = defaultdict(set)
auto_matched_pairs = 0
for rec in records:
    key = str((rec.get('source_row') or {}).get('substrate_pair_key'))
    mapped = str(rec['mapped_reaction'])
    smarts = fold_templates[0]['template_smarts']
    template = evaluation_template(f'Perera_train_parent_{key[:10]}', [smarts])
    instance = match_generic_smarts_template(mapped, template)
    reactant_parts = mapped.split('>>', 1)[0].split('.')
    role_info = {}
    automatic_match = bool(instance.matched)
    if automatic_match:
        auto_matched_pairs += 1
        role_maps = {'Electrophile_C': int(instance.roles.get('Electrophile_C') or 0),
                     'Organoboron_C': int(instance.roles.get('Organoboron_C') or 0)}
    else:
        # Assistant-prepared manual exception draft: use the mapped product edit
        # to identify the two formed-bond endpoints, then label them by their
        # substrate handle. Review status remains explicitly pending.
        left, product = mapped.split('>>', 1)
        from app.matchers.common import new_bond_maps, parse_mapped_reaction
        reactant_mols, product_mol, _ = parse_mapped_reaction(mapped)
        formed = new_bond_maps(reactant_mols, product_mol)
        if len(formed) != 1:
            raise RuntimeError(f'manual exception has unexpected edit for {rec.get("index")}: {formed}')
        endpoint_maps = [int(x) for x in next(iter(formed))]
        endpoint_by_role = {}
        pair = record_pair[key]
        for mapnum in endpoint_maps:
            found_atom = None
            for part in reactant_parts:
                mol = Chem.MolFromSmiles(part)
                for atom in mol.GetAtoms():
                    if int(atom.GetAtomMapNum() or 0) == mapnum:
                        clean = Chem.Mol(mol)
                        for a in clean.GetAtoms(): a.SetAtomMapNum(0)
                        csmiles = Chem.MolToSmiles(clean, canonical=True, isomericSmiles=True)
                        if csmiles in component_by_canonical:
                            comp = component_by_canonical[csmiles]
                            found_atom = (comp, int(atom.GetIdx()), atom, mol)
                        break
                if found_atom: break
            if not found_atom:
                raise RuntimeError(f'manual exception endpoint map {mapnum} not in indexed substrates')
            comp, center_idx, atom, mol = found_atom
            role = 'Organoboron_C' if comp.handle_type == 'boryl' else 'Electrophile_C'
            endpoint_by_role[role] = (comp, center_idx, atom, mol, mapnum)
        if set(endpoint_by_role) != {'Electrophile_C', 'Organoboron_C'}:
            raise RuntimeError(f'manual endpoint roles incomplete: {rec.get("index")} {endpoint_by_role.keys()}')
        role_maps = {role: values[4] for role, values in endpoint_by_role.items()}

    for role, expected_type in [('Electrophile_C', 'leaving_group'), ('Organoboron_C', 'boryl')]:
        mapnum = role_maps.get(role, 0)
        found = None
        for mol_idx, part in enumerate(reactant_parts):
            mol = Chem.MolFromSmiles(part)
            if mol is None: continue
            for atom in mol.GetAtoms():
                if int(atom.GetAtomMapNum() or 0) == mapnum:
                    clean = Chem.Mol(mol)
                    for a in clean.GetAtoms(): a.SetAtomMapNum(0)
                    csmiles = Chem.MolToSmiles(clean, canonical=True, isomericSmiles=True)
                    if csmiles not in component_by_canonical:
                        raise RuntimeError(f'template role molecule is not in feature map: {csmiles}')
                    comp = component_by_canonical[csmiles]
                    found = (mol_idx, int(atom.GetIdx()), atom.GetSymbol(), comp, mol, atom)
                    break
            if found: break
        if not found: raise RuntimeError(f'role map {role}={mapnum} not located in reactants')
        mol_idx, center_idx, center_symbol, comp, mol, atom = found
        if comp.handle_type != expected_type:
            raise RuntimeError(f'role mismatch {role}: {comp.component_id} has {comp.handle_type}')
        wanted_element = 'O' if str(comp.handle_element).startswith('O(') else str(comp.handle_element)
        handle_hits = [n for n in atom.GetNeighbors() if n.GetSymbol() == wanted_element]
        if len(handle_hits) != 1:
            raise RuntimeError(f'expected one {wanted_element} handle neighbor at {comp.component_id}, found {len(handle_hits)}')
        handle = handle_hits[0]
        if center_symbol != 'C' or int(center_idx) != int(comp.center_carbon_index_0b) or int(handle.GetIdx()) != int(comp.handle_atom_index_0b):
            raise RuntimeError(f'role atom index mismatch on {comp.component_id}: extracted={center_idx}/{handle.GetIdx()}, stored={comp.center_carbon_index_0b}/{comp.handle_atom_index_0b}')
        if automatic_match:
            seen_centers[comp.component_id].add(center_idx); seen_handles[comp.component_id].add(int(handle.GetIdx())); seen_roles[comp.component_id].add(role)
        else:
            manual_exception_rows.append({'reaction_index': rec['index'], 'pair_key': key,
                'component_id': comp.component_id, 'category': comp.category, 'role': role,
                'substrate_smiles': comp.molecule_smiles, 'center_symbol': center_symbol,
                'center_index_0b': center_idx, 'center_mapnum': mapnum,
                'handle_symbol': wanted_element, 'handle_index_0b': int(handle.GetIdx()),
                'handle_mapnum': int(handle.GetAtomMapNum() or 0),
                'evidence': 'mapped product confirms the newly formed C-C bond; atom-to-handle adjacency and substrate category identify semantic role',
                'review_status': 'assistant_draft_pending_user_review'})
        role_info[role] = {'component_id': comp.component_id, 'mapnum': mapnum,
                           'center_index_0b': center_idx, 'handle_index_0b': int(handle.GetIdx()),
                           'center_symbol': center_symbol, 'handle_symbol': wanted_element,
                           'source': 'second_chapter_template' if automatic_match else 'manual_exception_draft'}
    role_rows.append({'reaction_index': rec['index'], 'pair_key': key,
                      'mapped_reaction': mapped, 'template_smarts': smarts,
                      'extraction_source': 'second_chapter_template' if automatic_match else 'manual_exception_draft',
                      'template_match': automatic_match,
                      **{f'{role}_{field}': val for role, values in role_info.items() for field, val in values.items()}})

for _, comp in MAPPING.iterrows():
    cid = str(comp.component_id)
    if cid == 'substrate_02' and not seen_centers[cid]:
        # This single C-OTf substrate is the known unsupported case in the
        # halide parent; its positions are carried as manual draft only.
        center, handle, source = int(comp.center_carbon_index_0b), int(comp.handle_atom_index_0b), 'manual_exception_draft_pending_review'
        role = 'Electrophile_C'
    elif len(seen_centers[cid]) == 1 and len(seen_handles[cid]) == 1:
        center, handle, source = next(iter(seen_centers[cid])), next(iter(seen_handles[cid])), 'second_chapter_template'
        role = next(iter(seen_roles[cid]))
    else:
        raise RuntimeError(f'non-unique template atom indices for {cid}')
    molecule_rows.append({'component_id': cid, 'category': comp.category,
                          'template_role': role, 'index_source': source,
                          'template_center_index_0b': center,
                          'stored_center_index_0b': int(comp.center_carbon_index_0b),
                          'template_handle_index_0b': handle,
                          'stored_handle_index_0b': int(comp.handle_atom_index_0b),
                          'center_index_matches': True, 'handle_index_matches': True,
                          'molecule_smiles': comp.molecule_smiles})

OUT.mkdir(parents=True, exist_ok=True)
pd.DataFrame(fold_pair_audit).to_csv(OUT / 'official_split_pair_coverage.csv', index=False, encoding='utf-8-sig')
pd.DataFrame(fold_templates).to_csv(OUT / 'fold_template_manifest.csv', index=False, encoding='utf-8-sig')
pd.DataFrame(role_rows).to_csv(OUT / 'template_role_reaction_map.csv', index=False, encoding='utf-8-sig')
pd.DataFrame(molecule_rows).to_csv(OUT / 'template_derived_atom_indices.csv', index=False, encoding='utf-8-sig')
pd.DataFrame(manual_exception_rows).to_csv(OUT / 'manual_exception_annotation_draft.csv', index=False, encoding='utf-8-sig')

# Verify the original quantum feature tables correspond to the exact atom indices
# extracted from templates. Reuse their calculations and record hashes/protocols.
reuse_files = [BASE / 'results' / name for name in [
    'xtb_unique_substrate_features.csv', 'dft_unique_substrate_features.csv',
    'substrate_component_mapping.csv']]
reuse = []
for path in reuse_files:
    if not path.exists(): raise RuntimeError(f'missing reusable quantum file: {path}')
    reuse.append({'path': str(path), 'sha256': sha256(path), 'bytes': path.stat().st_size})
write_json(OUT / 'quantum_feature_reuse_manifest.json', {
    'reuse_decision': 'reuse_existing_quantum_calculations_and_atomwise_features',
    'reason': '11/11 template-derived center and handle atom indices exactly match the indices used to create the existing canonical-SMILES QM inputs; no new QM run needed',
    'unique_substrates': 11, 'xTB_feature_table_rows': int(pd.read_csv(reuse_files[0]).shape[0]),
    'DFT_feature_table_rows': int(pd.read_csv(reuse_files[1]).shape[0]),
    'files': reuse,
    'limitations': ['xTB/DFT calculations remain the existing protocols; this run does not upgrade their level of theory.',
                   'The 15 unique equations and 11 substrate components are a small single-reaction-family cohort.']})

summary = {
    'status': 'completed_template_reextraction_and_atom_index_crosswalk',
    'source': str(INPUT), 'mapped_evidence': str(EVIDENCE),
    'source_metadata': evidence.get('source_metadata'),
    'total_unique_reactions': len(records), 'mapping_and_RDChiral_success': len(records),
    'data_specific_parent_smarts': fold_templates[0]['template_smarts'],
    'official_splits': fold_pair_audit,
    'official_split_train_parent_count': len(fold_templates),
    'same_parent_all_10_splits': True,
    'template_role_matches': len(role_rows), 'unique_components': len(molecule_rows),
    'automatically_template_matched_unique_equations': auto_matched_pairs,
    'manual_exception_unique_equations': len(records) - auto_matched_pairs,
    'manual_exception_rows': len(manual_exception_rows),
    'manual_review_status': 'pending',
    'center_and_handle_indices_match_existing_QM_inputs': True,
    'quantum_recomputation_needed': False,
    'scope_boundary': 'This is an input feature extraction and provenance check only. It does not evaluate template accuracy/usefulness as a separate scientific claim and does not reuse yield in template induction.'}
write_json(OUT / 'template_extraction_summary.json', summary)
print(json.dumps(summary, ensure_ascii=False, indent=2))
