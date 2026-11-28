"""Audit frozen recovery on controlled corruptions and existing mapped references."""
import csv
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob('09_*'))))
import recovery as rec


def write_csv(name, rows):
    with (HERE/name).open('w', encoding='utf-8-sig', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def dump(name, data):
    (HERE/name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def label_unordered_pair(mol, indices):
    marked = rec.prior.clear_maps(Chem.Mol(mol))
    for index in indices:
        marked.GetAtomWithIdx(index).SetAtomMapNum(1)
    return rec.prior.canonical(marked)


def reference_signature(mapped, source_mol):
    left, _, right = [Chem.MolFromSmiles(s) if i!=1 else None for i,s in enumerate(mapped.split('>'))]
    if left is None or right is None:
        return None

    def bonds(mol):
        return {tuple(sorted((b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum())))
                for b in mol.GetBonds() if b.GetBeginAtom().GetAtomMapNum() and b.GetEndAtom().GetAtomMapNum()}

    formed = bonds(right)-bonds(left)
    if len(formed)!=1 or rec.prior.canonical(rec.prior.clear_maps(Chem.Mol(left)))!=rec.prior.canonical(source_mol):
        return None
    indices = [a.GetIdx() for a in left.GetAtoms() if a.GetAtomMapNum() in next(iter(formed))]
    return label_unordered_pair(left, indices) if len(indices)==2 else None


def check_real(source):
    predicted = rec.prior.read_csv(rec.BENCH/'parent_test_predictions.csv')
    records = {r['index']:r for r in source['records']}
    output = []
    for row in predicted:
        if row['strict_success']!='True':
            continue
        i = int(row['index'])
        entry = records[i]
        result = rec.inspect({**entry,'cohort':'old_reference'})
        left, _ = rec.parse_side(entry['reaction'].split('>')[0], 'reactant')
        reference = reference_signature(entry['mapped_reaction'], left) if left else None
        agreement = ''
        if reference and result['status']=='verified_single':
            variants = json.loads(result['center_sites_json'])
            agreement = all(label_unordered_pair(left, (v[0][0],v[0][2]))==reference for v in variants)
        output.append(dict(index=i, state=result['status'], method=result['method'], mapped_reference_available=bool(reference),
                           agrees=agreement, center_sites_json=result['center_sites_json']))
    return output


def controlled_cases():
    cases = []
    for number,(x,y) in enumerate(itertools.product(('C','F','OC','C#N','C(F)(F)F','N(C)C'), ('C','OC','F','C#N','C(F)(F)F','N(C)C')),1):
        left = f'Brc1ccc({x})cc1.[K+].[B](F)(F)(F)c1ccc({y})cc1'
        good = f'c1(-c2ccc({y})cc2)ccc({x})cc1'
        wrong = f'c1(-c2ccc({y})cc2)cc({x})ccc1'
        cases.extend(((f'charge_{number}', 'charge_repair', left, good, True),
                      (f'position_{number}', 'wrong_position', left, wrong, False)))
        if number<=6:
            x = ('C','F','OC','C#N','C(F)(F)F','N(C)C')[number-1]
            left = f'Brc1ccc({x})cc1.[K+].F/C=C/[B](F)(F)F'
            good = f'F/C=C/c1ccc({x})cc1'
            wrong = f'F/C=C\\c1ccc({x})cc1'
            cases.extend(((f'stereo_good_{number}', 'stereo_repair', left, good, True),
                          (f'stereo_bad_{number}', 'wrong_stereo', left, wrong, False)))
    return cases


def check_controlled():
    results = []
    rng = np.random.default_rng(20261107)
    for cid, kind, left, target, expected in controlled_cases():
        mol, _ = rec.parse_side(left,'reactant')
        product = Chem.MolFromSmiles(target)
        sites = rec.reactant_sites(mol)
        assert len(sites)==1, cid
        atom_key = rec.assignment_key(mol, (sites[0],))
        out = rec.inspect(dict(index=cid, cohort='controlled', reason='', reaction=f'{left}>>{target}'))
        accepted = out['status'] in ('verified_single','verified_double')
        correct = ''
        if accepted:
            site = tuple(json.loads(out['center_sites_json'])[0][0])
            correct = rec.assignment_key(mol,(site,))==atom_key
        # Connectivity-only comparison is a deliberately relaxed negative control.
        product_generated = rec.apply_events(mol,(sites[0],))
        generated = Chem.MolFromSmiles(product_generated) if product_generated else None
        if generated is not None:
            assert rdMolDescriptors.CalcMolFormula(generated)==rdMolDescriptors.CalcMolFormula(product), cid
            Chem.RemoveStereochemistry(generated)
        Chem.RemoveStereochemistry(product)
        loose_accept = generated is not None and rec.prior.canonical(generated)==rec.prior.canonical(product)
        randomized = Chem.RenumberAtoms(mol, rng.permutation(mol.GetNumAtoms()).tolist())
        shuffled, _, _ = rec.find_edits(randomized, rec.prior.canonical(Chem.MolFromSmiles(target)),1)
        if len(shuffled)==1:
            assert next(iter(shuffled)) == atom_key, cid
        results.append(dict(case=cid, kind=kind, expected=expected, accepted=accepted, correct_atoms=correct,
                            connectivity_only_accept=loose_accept, shuffled_exact_accept=len(shuffled)==1,
                            method=out['method'], reaction=f'{left}>>{target}'))
    return results


def prepare_blind_review(real, source):
    rng = np.random.default_rng(20261107)
    previous = rec.prior.read_csv(rec.HERE/'recovery_audit.csv')
    by_id = {int(row['index']):row['reaction'] for row in source['records']}
    strata = [
        ('valence_and_stereo', [r for r in previous if r['method']=='valence+stereo'], 5),
        ('valence', [r for r in previous if r['method']=='valence'], 7),
        ('repeat_component', [r for r in previous if r['hypotheses']=='repeat_component'],4),
        ('other_pending', [r for r in previous if r['status']=='human_review' and r['hypotheses']!='repeat_component'],4),
        ('double', [r for r in previous if r['status']=='verified_double'],2),
        ('old_reference', [dict(index=r['index'],explicit_reaction=by_id[r['index']],status=r['state'],method=r['method'],
                                center_sites_json=r['center_sites_json']) for r in real if r['agrees'] is True],6),
    ]
    picked = [(label, subset[i]) for label,subset,n in strata for i in rng.permutation(len(subset))[:n]]
    cases, key = [],[]
    for position, i in enumerate(rng.permutation(len(picked)),1):
        label,r = picked[i]
        cid = f'B{position:02d}'
        cases.append(dict(case=cid,reaction=r['explicit_reaction'],manual_category='',manual_centers_0b='',manual_basis=''))
        key.append(dict(case=cid,source_index=r['index'],stratum=label,program_status=r['status'],program_method=r['method'],
                        program_center_sites=r['center_sites_json']))
    write_csv('real_blind_review_input.csv',cases)
    write_csv('real_blind_review_key.csv',key)


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    source = json.loads(rec.SOURCE.read_text(encoding='utf-8'))
    real = check_real(source)
    synthetic = check_controlled()
    write_csv('mapped_reference_audit.csv',real)
    write_csv('controlled_recovery.csv',synthetic)
    prepare_blind_review(real,source)
    results = dict(reference=dict(total=len(real), statuses=dict(Counter(r['state'] for r in real)),
                                  agreements=sum(r['agrees'] is True for r in real), disagreements=sum(r['agrees'] is False for r in real)),
                   controlled={kind:dict(n=len(sub), accepted=sum(r['accepted'] for r in sub),
                                         correct_atom_matches=sum(r['correct_atoms'] is True for r in sub),
                                         relaxed_accepted=sum(r['connectivity_only_accept'] for r in sub),
                                         atom_reorder_acceptances=sum(r['shuffled_exact_accept'] for r in sub))
                               for kind in sorted({r['kind'] for r in synthetic})
                               for sub in [[r for r in synthetic if r['kind']==kind]]})
    dump('recovery_validation_summary.json',results)
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
