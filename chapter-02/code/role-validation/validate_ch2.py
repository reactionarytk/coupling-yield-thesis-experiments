"""Scaffold holdout, independent reference rules, and input permutation check."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

from rdkit import Chem, RDLogger


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / '00_当前论文/07_分章代码数据与结果/第二章/数据/E02_01_父模板归纳与冻结测试'
sys.path.insert(0, str(ROOT / 'reaction-center-platform/experiments/family_conditioned_parent_validation'))
from role_alignment import apply, fit, prepare


def reference(reaction, family):
    """Read a chemistry reference from mapped inputs without using the role model."""
    if reaction.count('>') != 2:
        return None
    lhs, _, rhs = reaction.split('>')
    reactants = [Chem.MolFromSmiles(s) for s in lhs.split('.')]
    product = Chem.MolFromSmiles(rhs)
    if product is None or any(mol is None for mol in reactants):
        return None
    origins = {a.GetAtomMapNum(): (i, a) for i, mol in enumerate(reactants) for a in mol.GetAtoms()
               if a.GetAtomMapNum()}
    target = {a.GetAtomMapNum(): a for a in product.GetAtoms() if a.GetAtomMapNum()}
    edges = []
    for bond in product.GetBonds():
        a, b = (atom.GetAtomMapNum() for atom in (bond.GetBeginAtom(), bond.GetEndAtom()))
        if a in origins and b in origins and origins[a][0] != origins[b][0]:
            edges.append((a, b))
    if len(edges) != 1:
        return None

    def has_change(number, symbols, order):
        atom = origins[number][1]
        for bond in atom.GetBonds():
            neighbor = bond.GetOtherAtom(atom)
            if neighbor.GetSymbol() not in symbols or bond.GetBondTypeAsDouble() != order:
                continue
            other = target.get(neighbor.GetAtomMapNum())
            changed = None if other is None else product.GetBondBetweenAtoms(target[number].GetIdx(), other.GetIdx())
            if changed is None or changed.GetBondTypeAsDouble() != order:
                return True
            if family == 'Heck' and order == 2 and target[number].GetTotalNumHs() != atom.GetTotalNumHs():
                # Substitution on an alkene can retain its double bond order.
                return True
        return False

    for first, second in (edges[0], edges[0][::-1]):
        if family == 'Suzuki':
            matches_a = has_change(first, {'B'}, 1)
            leaving = {'F', 'Cl', 'Br', 'I', 'O'}
        elif family == 'Heck':
            matches_a = has_change(first, {'C'}, 2)
            leaving = {'F', 'Cl', 'Br', 'I', 'O'}
        else:
            matches_a = origins[first][1].GetSymbol() == 'N'
            leaving = {'Cl', 'Br', 'I'}
        if matches_a and has_change(second, leaving, 1):
            return (first, second)
    return None


def shuffle(reaction):
    if reaction.count('>') != 2:
        return reaction
    left, middle, right = reaction.split('>')
    return f"{'.'.join(reversed(left.split('.')))}>{middle}>{right}"


def signature(result):
    if result['status'] != 'aligned':
        return (result['status'], result['reason'])
    return tuple((result[k]['canonical_smiles'], result[k]['map'], result[k]['source_center_index_0b'],
                  result[k]['changed_neighbor_indices_0b'], result[k]['neighbor_shells_0b']) for k in ('A', 'B'))


def mapped_bh_examples():
    # Roles and centers C:1/N:7 are specified in the test fixture by construction.
    for index, (leaving, branch, amine_pre, amine_post) in enumerate([
        ('Br', '', '[NH2:7][CH3:8]', '[NH:7][CH3:8]'),
        ('Cl', '([F:9])', '[NH2:7][CH2:8][CH3:10]', '[NH:7][CH2:8][CH3:10]'),
        ('Br', '([CH3:9])', '[NH:7]([CH3:8])[CH3:10]', '[N:7]([CH3:8])[CH3:10]'),
        ('Cl', '([O:9][CH3:11])', '[NH2:7][CH3:8]', '[NH:7][CH3:8]'),
        ('Cl', '([CH3:9])', '[NH2:7][CH2:8][CH3:10]', '[NH:7][CH2:8][CH3:10]'),
        ('Br', '([F:9])', '[NH:7]([CH3:8])[CH3:10]', '[N:7]([CH3:8])[CH3:10]'),
        ('Br', '([C:9]#[N:11])', '[NH2:7][CH3:8]', '[NH:7][CH3:8]'),
        ('Cl', '([Cl:9])', '[NH:7]1[CH2:8][CH2:10][CH2:11][CH2:12]1', '[N:7]2[CH2:8][CH2:10][CH2:11][CH2:12]2'),
    ], 1):
        ring = f'1[cH:2][cH:3][c{("" if branch else "H")}:4]{branch}[cH:5][cH:6]1'
        left = f'{leaving}[c:1]{ring}.O.{amine_pre}'
        product = f'[c:1]1({amine_post}){ring[1:]}'
        yield index, 'train' if index <= 4 else 'test', f'{left}>>{product}'


def records(family):
    if family == 'BH':
        return list(mapped_bh_examples())
    folder = SOURCE / family
    with (folder / 'split_assignments.csv').open(encoding='utf-8-sig', newline='') as source:
        splits = {int(row['index']): row['split'] for row in csv.DictReader(source)}
    rows = json.loads((folder / '原始提取证据.json').read_text(encoding='utf-8-sig'))['records']
    return [(row['index'], splits[row['index']], row['mapped_reaction']) for row in rows if row['index'] in splits]


def experiment(family):
    data = records(family)
    train = [(index, reaction) for index, split, reaction in data if split == 'train']
    test = [(index, reaction) for index, split, reaction in data if split == 'test']
    prepared_train = [prepare(shuffle(reaction)) for _, reaction in train]
    package = fit(prepared_train)
    # Name the inferred axes using training references only. This does not alter the tool.
    names = Counter()
    for (_, reaction), row in zip(train, prepared_train):
        ref = reference(reaction, family)
        result = apply(row, package, verify_parent=False)
        if ref and result['status'] == 'aligned':
            names[tuple(result[k]['map'] for k in ('A', 'B')) == ref] += 1
    forward = names[True] >= names[False]
    details = []
    for index, reaction in test:
        ref = (7, 1) if family == 'BH' else reference(reaction, family)
        if ref and not forward:
            ref = ref[::-1]
        initial = apply(prepare(reaction), package)
        reversed_result = apply(prepare(shuffle(reaction)), package)
        aligned = initial['status'] == 'aligned'
        actual = tuple(initial[k]['map'] for k in ('A', 'B')) if aligned else None
        source_positions = tuple(initial[k]['source_component_index_0b'] for k in ('A', 'B')) if aligned else ()
        reversed_positions = tuple(reversed_result[k]['source_component_index_0b'] for k in ('A', 'B')) if reversed_result['status'] == 'aligned' else ()
        component_count = len(reaction.split('>')[0].split('.'))
        same = signature(initial) == signature(reversed_result) and initial.get('parent_agrees') == reversed_result.get('parent_agrees')
        same &= reversed_positions == tuple(component_count - 1 - i for i in source_positions)
        details.append(dict(id=index, reference=ref, prediction=actual, aligned=aligned,
                            correct=bool(ref and actual == ref), permutation_invariant=same,
                            parent_agrees=initial.get('parent_agrees', False), reason=initial.get('reason', '')))
    counts = dict(train=len(train), test=len(test), reference=sum(bool(row['reference']) for row in details),
                  aligned=sum(row['aligned'] for row in details), correct=sum(row['correct'] for row in details),
                  aligned_with_reference=sum(row['aligned'] and bool(row['reference']) for row in details),
                  permutation_invariant=sum(row['permutation_invariant'] for row in details),
                  invariant_and_aligned=sum(row['aligned'] and row['permutation_invariant'] for row in details),
                  parent_agrees=sum(row['parent_agrees'] for row in details),
                  independently_correct_parent=sum(row['correct'] and row['parent_agrees'] for row in details),
                  training_reference_agreement=dict(names), parent_smarts=package['parent_smarts'],
                  training_unique_edits=package['training_unique_edits'],
                  template_training_edits=package['template_training_edits'])
    assert all(row['permutation_invariant'] for row in details if row['correct'])
    return counts, details, package


if __name__ == '__main__':
    RDLogger.DisableLog('rdApp.error')
    metrics = {}
    for family in ('Suzuki', 'Heck', 'BH'):
        counts, details, package = experiment(family)
        metrics[family] = counts
        (HERE / f'{family}_role_package.json').write_text(json.dumps(package, indent=2), encoding='utf-8')
        with (HERE / f'{family}_holdout.csv').open('w', encoding='utf-8-sig', newline='') as target:
            writer = csv.DictWriter(target, fieldnames=details[0])
            writer.writeheader()
            writer.writerows(details)
        print(family, counts, flush=True)
    (HERE / 'ch2_summary.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
