"""Recover eligible Suzuki equations with reversible, structurally checked edits."""
import csv
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

from rdkit import Chem

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob('08_*'))))
import pilot as prior

ROOT = prior.ROOT
SOURCE = prior.EXPERIMENTS / 'suzuki_parent_validation/results/source_extraction_evidence.json'
BENCH = prior.EXPERIMENTS / 'family_conditioned_parent_validation/results/suzuki'
SEARCH_LIMIT = 1600


def dump(name, data):
    (HERE / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def write_rows(name, rows):
    if rows:
        with (HERE / name).open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def parse_side(smiles, side):
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        return prior.clear_maps(mol), []
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        return None, []
    repairs = []
    for atom in mol.GetAtoms():
        valence = sum(b.GetBondTypeAsDouble() for b in atom.GetBonds()) + atom.GetNumExplicitHs()
        if valence == 4 and atom.GetFormalCharge() == 0 and atom.GetAtomicNum() in (5, 7):
            charge = -1 if atom.GetAtomicNum() == 5 else 1
            repairs.append(dict(side=side, index_0b=atom.GetIdx(), element=atom.GetSymbol(), old=0, new=charge))
            atom.SetFormalCharge(charge)
    try:
        Chem.SanitizeMol(mol)
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        return prior.clear_maps(mol), repairs
    except (ValueError, RuntimeError):
        return None, repairs


def reactant_sites(mol):
    pieces = {i: k for k, fragment in enumerate(Chem.GetMolFrags(mol)) for i in fragment}
    borons = mol.GetSubstructMatches(prior.BORON, uniquify=False)
    leavings = {m[:2] for query in prior.QUERIES.values() for m in mol.GetSubstructMatches(query, uniquify=False)}
    return sorted({(*b, *l) for b, l in itertools.product(borons, leavings) if pieces[b[0]] != pieces[l[0]]})


def assignment_key(mol, events):
    keys = []
    for order in itertools.permutations(events):
        tagged = Chem.Mol(mol)
        for slot, index in enumerate(itertools.chain.from_iterable(order)):
            atom = tagged.GetAtomWithIdx(index)
            atom.SetAtomMapNum(atom.GetAtomMapNum() | (1 << slot))
        keys.append(prior.canonical(tagged))
    return min(keys)


def apply_events(mol, events):
    removals = {(c, h): other for b, bh, l, lh in events for c, h, other in ((b, bh, l), (l, lh, b))}
    additions = {tuple(sorted((b, l))) for b, _, l, _ in events}
    if len(removals) != 2*len(events) or len(additions) != len(events):
        return None
    edited = Chem.RWMol(mol)
    try:
        for i, j in removals:
            edited.RemoveBond(i, j)
        for i, j in additions:
            if edited.GetBondBetweenAtoms(i, j) is not None:
                return None
            edited.AddBond(i, j, Chem.BondType.SINGLE)
        centers = {i for e in events for i in (e[0], e[2])}
        handles = {i for e in events for i in (e[1], e[3])}
        atom_mapping = []
        fragments = Chem.GetMolFrags(edited, asMols=True, sanitizeFrags=False, fragsMolAtomMapping=atom_mapping)
        for fragment, indices in zip(fragments, atom_mapping):
            ids = set(indices)
            if not centers <= ids or handles & ids:
                continue
            lookup = {old: new for new, old in enumerate(indices)}
            Chem.SanitizeMol(fragment)
            Chem.RemoveStereochemistry(fragment)
            # Preserve tetrahedral stereo on unaffected atoms. Edited centers with stereo need review.
            for old, new in lookup.items():
                before = mol.GetAtomWithIdx(old)
                after = fragment.GetAtomWithIdx(new)
                if before.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
                    if old in centers or [a.GetIdx() for a in before.GetNeighbors()] != [indices[a.GetIdx()] for a in after.GetNeighbors()]:
                        return None
                    after.SetChiralTag(before.GetChiralTag())
            for bond in mol.GetBonds():
                source_i, source_j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                if source_i not in ids or source_j not in ids or len(bond.GetStereoAtoms()) != 2:
                    continue
                after = fragment.GetBondBetweenAtoms(lookup[source_i], lookup[source_j])
                if after is None:
                    continue
                refs = [removals.get((end, atom), atom) for end, atom in zip((source_i, source_j), bond.GetStereoAtoms())]
                if not all(atom in ids for atom in refs):
                    return None
                if after.GetBeginAtomIdx() != lookup[source_i]:
                    refs.reverse()
                after.SetStereoAtoms(lookup[refs[0]], lookup[refs[1]])
                after.SetStereo(bond.GetStereo())
            Chem.SetDoubleBondNeighborDirections(fragment)
            Chem.AssignStereochemistry(fragment, cleanIt=False, force=True)
            return prior.canonical(fragment)
    except (ValueError, RuntimeError):
        return None
    return None


def find_edits(mol, target, order):
    sites = reactant_sites(mol)
    matches = {}
    attempts = 0
    for events in itertools.combinations(sites, order):
        attempts += 1
        if attempts > SEARCH_LIMIT:
            return {}, attempts, True
        if apply_events(mol, events) == target:
            matches.setdefault(assignment_key(mol, events), []).append(events)
    return matches, attempts, False


def parse_reaction(reaction):
    reactant, _, product = reaction.split('>')
    left, fix_left = parse_side(reactant, 'reactant')
    right, fix_right = parse_side(product, 'product')
    return left, right, fix_left + fix_right


def inspect(row, prepared=None):
    left, right, repairs = parse_reaction(row['reaction']) if prepared is None else prepared
    result = dict(index=row['index'], cohort=row['cohort'], source_failure=row['reason'], status='human_review',
                  method='', repairs_json=json.dumps(repairs), center_sites_json='', hypotheses='',
                  single_attempts=0, double_attempts=0, explicit_reaction=row['reaction'])
    if left is None or right is None:
        result['hypotheses'] = 'parse_unresolved'
        return result
    target = prior.canonical(right)
    old_exact = {}
    for site in reactant_sites(left):
        if prior.replay(left, site) == target:
            old_exact.setdefault(assignment_key(left, (site,)), []).append(site)
    if len(old_exact) == 1:
        result.update(status='verified_single', method='valence' if repairs else 'prior_replay',
                      center_sites_json=json.dumps([(site,) for site in next(iter(old_exact.values()))]))
        return result
    one, attempts, truncated = find_edits(left, target, 1)
    result['single_attempts'] = attempts
    if len(one) == 1:
        result.update(status='verified_single', method='stereo' if not repairs else 'valence+stereo',
                      center_sites_json=json.dumps(next(iter(one.values()))))
        return result
    two, attempts, truncated_two = find_edits(left, target, 2)
    result['double_attempts'] = attempts
    if len(two) == 1 and not one and not truncated:
        result.update(status='verified_double', method='double' if not repairs else 'valence+double',
                      center_sites_json=json.dumps(next(iter(two.values()))))
        return result
    diagnostics = []
    if truncated or truncated_two:
        diagnostics.append('bounded_search_exhausted')
    if len(one) > 1 or len(two) > 1 or len(old_exact) > 1:
        diagnostics.append('ambiguous')
    if len(Chem.GetMolFrags(right)) > 1:
        diagnostics.append('extra_product')
    # Duplication is a diagnostic hypothesis and cannot become a verified source record.
    fragments = Chem.GetMolFrags(left, asMols=True)
    if not diagnostics:
        for piece in fragments:
            if not any(piece.HasSubstructMatch(q) for q in (prior.BORON, *prior.QUERIES.values())):
                continue
            evidence, _, _ = find_edits(Chem.CombineMols(left, piece), target, 2)
            if evidence:
                diagnostics.append('repeat_component')
                break
    result['hypotheses'] = '|'.join(diagnostics or ['no_supported_edit'])
    return result


def feature_manifest(rows, *, save=True, prepared_reactants=None):
    requests = []
    for row in rows:
        if row['status'] != 'verified_single':
            continue
        if prepared_reactants is None:
            mol, _ = parse_side(row['explicit_reaction'].split('>')[0], 'reactant')
        else:
            mol = prepared_reactants[row['index']]
        mapping = []
        fragments = Chem.GetMolFrags(mol, asMols=True, fragsMolAtomMapping=mapping)
        alternatives = json.loads(row['center_sites_json'])
        site = alternatives[0][0]
        for role, (center, handle) in zip(('boryl', 'leaving'), (site[:2],site[2:])):
            number = next(i for i, indices in enumerate(mapping) if center in indices and handle in indices)
            fragment, indices = fragments[number], mapping[number]
            center_local, handle_local = indices.index(center), indices.index(handle)
            tagged = Chem.Mol(fragment)
            for atom in tagged.GetAtoms():
                atom.SetAtomMapNum(atom.GetIdx()+1)
            requests.append(dict(index=row['index'], cohort=row['cohort'], source_method=row['method'], role=role,
                                 molecule=prior.canonical(fragment), atom_index_anchored_smiles=prior.canonical(tagged),
                                 component_index_0b=number, center_local_0b=center_local, handle_local_0b=handle_local,
                                 reactant_indices_by_local_position=list(indices), shell_indices_0b=prior.neighbors(fragment, center_local),
                                 symmetry_equivalent_edit_count=len(alternatives), status='structure_ready'))
    if save:
        dump('recovered_quantum_requests.json', requests)
    return requests


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    source = json.loads(SOURCE.read_text(encoding='utf-8'))
    by_id = {r['index']: r for r in source['records']}
    old = prior.read_csv(BENCH/'parent_test_predictions.csv')
    failures = [{**r, 'cohort': 'upstream_73'} for r in source['failures']]
    failures += [{**by_id[int(r['index'])], 'cohort': 'old_test_35', 'reason': f"mapped_new_bonds={r['new_bond_count']}"}
                 for r in old if r['strict_success'] == 'False']
    rows = [inspect(row) for row in failures]
    write_rows('recovery_audit.csv', rows)
    model_rows = []
    for arm, name in (('reaction_only','deepseek_diagnoses.json'), ('structural_evidence','deepseek_diagnoses_evidence.json')):
        model_file = HERE/name
        if not model_file.is_file():
            continue
        model = json.loads(model_file.read_text(encoding='utf-8'))
        lookup = {r['index']: r for r in rows}
        for diagnosis in model['cases']:
            r = lookup[diagnosis['id']]
            correct_action = set(r['method'].split('+')) - {'prior_replay', ''}
            listed = set(diagnosis['actions'])
            model_rows.append(dict(arm=arm, id=r['index'], status=r['status'], method=r['method'], hypotheses=r['hypotheses'],
                                   proposed_actions='|'.join(diagnosis['actions']), confidence=diagnosis['confidence'],
                                   verified_repair_proposed=bool(correct_action and correct_action <= listed),
                                   reason=diagnosis['reason']))
    write_rows('model_vs_replay.csv', model_rows)
    summary = {cohort: dict(Counter(f"{r['status']}:{r['method'] or r['hypotheses']}" for r in rows if r['cohort']==cohort))
               for cohort in ('upstream_73', 'old_test_35')}
    summary['model'] = {arm:dict(cases=len(part), verified_repairs_proposed=sum(x['verified_repair_proposed'] for x in part),
                                 already_recovered_by_program=sum(x['status']!='human_review' for x in part), additional_verified=0)
                        for arm in ('reaction_only','structural_evidence') for part in [[x for x in model_rows if x['arm']==arm]]}
    summary['structure_ready_role_requests'] = len(feature_manifest(rows))
    dump('recovery_summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
