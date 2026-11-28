"""Verify restored single Suzuki events by target-side bond cutting and fragment identity."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from rdkit import Chem

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob('09_*'))))
import recovery as forward

DUMMY_ISOTOPE = 137
SIZE_FILTER_ELEMENTS = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53}
SIZE_FILTER_BONDS = {Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC}


def cut(molecule, bond_index):
    fragments = Chem.FragmentOnBonds(molecule, [bond_index], dummyLabels=[(DUMMY_ISOTOPE, DUMMY_ISOTOPE)])
    indices = []
    parts = Chem.GetMolFrags(fragments, asMols=True, sanitizeFrags=True, fragsMolAtomMapping=indices)
    return [(forward.prior.canonical(part), set(atoms)) for part,atoms in zip(parts,indices)
            if any(atom.GetAtomicNum()==0 and atom.GetIsotope()==DUMMY_ISOTOPE for atom in part.GetAtoms())]


def side_fragments(reactants, queries, sizes=None):
    output = {}
    sites = {match[:2] for query in queries for match in reactants.GetSubstructMatches(query, uniquify=False)}
    for center, handle in sites:
        bond = reactants.GetBondBetweenAtoms(center,handle)
        if bond.IsInRing():
            continue
        for signature, ids in cut(reactants,bond.GetIdx()):
            if center in ids and handle not in ids:
                output.setdefault(signature, []).append((center,handle))
                if sizes is not None:
                    sizes.add(sum(reactants.GetAtomWithIdx(i).GetAtomicNum() > 1
                                  for i in ids if i < reactants.GetNumAtoms()))
    return output


def bridge_sizes(product):
    """Count heavy atoms across spanning-tree edges; valid cut sizes for bridges."""
    atoms = list(product.GetAtoms())
    counts = [int(a.GetAtomicNum() > 1) for a in atoms]
    total = sum(counts)
    order, parents = [0], {0: None}
    for i in order:
        for atom in atoms[i].GetNeighbors():
            j = atom.GetIdx()
            if j not in parents:
                parents[j] = i
                order.append(j)
    sizes = {}
    for i in reversed(order[1:]):
        j = parents[i]
        sizes[(min(i, j), max(i, j))] = counts[i], total - counts[i]
        counts[j] += counts[i]
    return sizes


def target_bonds(product):
    return [bond for bond in product.GetBonds()
            if not bond.IsInRing() and bond.GetBondType() == Chem.BondType.SINGLE
            and bond.GetBeginAtom().GetAtomicNum() == bond.GetEndAtom().GetAtomicNum() == 6]


def inverse_candidates(reactants, product, *, size_filter=False, stats=None):
    if len(Chem.GetMolFrags(product)) != 1:
        return {}
    bonds = target_bonds(product)
    # Restrict the size filter to conventional molecular graphs. The exact
    # signature matcher still handles other targets using full enumeration.
    use_sizes = size_filter and len(bonds) > 1 and all(
        a.GetAtomicNum() in SIZE_FILTER_ELEMENTS and not a.HasQuery() and not a.GetNumRadicalElectrons()
        for mol in (product,reactants) for a in mol.GetAtoms()) and all(
        b.GetBondType() in SIZE_FILTER_BONDS and not b.HasQuery()
        for mol in (product,reactants) for b in mol.GetBonds())
    size_sets = [set(), set()]
    roles = [side_fragments(reactants, queries, sizes if use_sizes else None)
             for queries, sizes in zip(([forward.prior.BORON], forward.prior.QUERIES.values()), size_sets)]
    component = {i:k for k,part in enumerate(Chem.GetMolFrags(reactants)) for i in part}
    compatible = {}
    if use_sizes:
        sizes_by_bridge = bridge_sizes(product)
        boryl_sizes, leaving_sizes = size_sets
    for bond in bonds:
        if stats is not None:
            stats['target_bonds'] += 1
        if use_sizes:
            key = tuple(sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())))
            a, b = sizes_by_bridge[key]
            if not ((a in boryl_sizes and b in leaving_sizes) or (b in boryl_sizes and a in leaving_sizes)):
                continue
        if stats is not None:
            stats['exact_target_cuts'] += 1
        signatures = [signature for signature,_ in cut(product,bond.GetIdx())]
        if len(signatures)!=2:
            continue
        for left,right in (signatures,signatures[::-1]):
            for b in roles[0].get(left,[]):
                for l in roles[1].get(right,[]):
                    if component[b[0]]==component[l[0]]:
                        continue
                    key = forward.assignment_key(reactants,((*b,*l),))
                    compatible.setdefault(key,set()).add(bond.GetIdx())
    return compatible


def audit(row, prepared=None, *, size_filter=False):
    left, right, _ = forward.parse_reaction(row['reaction']) if prepared is None else prepared
    if left is None or right is None:
        return dict(gate='review_parse_failure', inverse_roles=0, target_cuts=0)
    try:
        inverse = inverse_candidates(left,right,size_filter=size_filter)
    except (ValueError, RuntimeError):
        return dict(gate='review_fragment_sanitization', inverse_roles=0, target_cuts=0)
    target_cuts = len(set().union(*inverse.values())) if inverse else 0
    if row['forward_status']!='verified_single':
        return dict(gate='review_or_separate_multi_event',inverse_roles=len(inverse),target_cuts=target_cuts)
    sites = json.loads(row['forward_sites'])
    roles = {forward.assignment_key(left,tuple(map(tuple,s))) for s in sites}
    equivalent = len(roles)==len(inverse)==1 and roles==set(inverse)
    return dict(gate='admit_single' if equivalent else 'review_disagreement',inverse_roles=len(inverse),target_cuts=target_cuts)


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    source = read(forward.HERE/'recovery_audit.csv')
    real = []
    for r in source:
        result = audit(dict(reaction=r['explicit_reaction'],forward_status=r['status'],forward_sites=r['center_sites_json']))
        real.append(dict(index=r['index'],cohort=r['cohort'],forward_status=r['status'],method=r['method'],**result))
    controls = []
    for row in read(HERE/'controlled_recovery.csv'):
        r = forward.inspect(dict(index=row['case'],cohort='synthetic',reason='',reaction=row['reaction']))
        result = audit(dict(reaction=row['reaction'],forward_status=r['status'],forward_sites=r['center_sites_json']))
        controls.append(dict(case=row['case'],kind=row['kind'],expected=row['expected'],forward_status=r['status'],**result))
    for name,rows in (('inverse_recovery_ledger.csv',real),('inverse_control_ledger.csv',controls)):
        with (HERE/name).open('w',encoding='utf-8-sig',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    accepted = {int(r['index']) for r in real if r['gate']=='admit_single'}
    requests = json.loads((forward.HERE/'recovered_quantum_requests.json').read_text(encoding='utf-8'))
    admitted = [{**r,'admission':'forward_and_inverse_equivalent'} for r in requests if r['index'] in accepted]
    assert len(admitted)==2*len(accepted)
    (HERE/'admitted_quantum_requests.json').write_text(json.dumps(admitted,ensure_ascii=False,indent=2),encoding='utf-8')
    summary = dict(real={c:dict(Counter(r['gate'] for r in real if r['cohort']==c)) for c in sorted({r['cohort'] for r in real})},
                   accepted_by_method=dict(Counter(r['method'] for r in real if r['gate']=='admit_single')),
                   inverse_only_on_prior_pending=sum(r['inverse_roles']>0 for r in real if r['forward_status']=='human_review'),
                   admitted_role_requests=len(admitted),
                   controls={k:dict(Counter(r['gate'] for r in controls if r['kind']==k)) for k in sorted({r['kind'] for r in controls})})
    (HERE/'inverse_recovery_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
