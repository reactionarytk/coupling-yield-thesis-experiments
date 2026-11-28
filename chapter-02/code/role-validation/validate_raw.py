"""Exercise the local atom mapper on raw public and constructed reactions."""

import json

from rdkit import Chem

from validate_ch2 import HERE, ROOT, mapped_bh_examples, shuffle
from role_alignment import AtomMapperService, apply, clear_atom_maps, prepare, structure_key


def unmap(reaction):
    left, middle, right = reaction.split('>')
    clean_left = '.'.join(Chem.MolToSmiles(clear_atom_maps(Chem.MolFromSmiles(part)), canonical=False)
                          for part in left.split('.'))
    return f'{clean_left}>{middle}>{structure_key(Chem.MolFromSmiles(right))}'


if __name__ == '__main__':
    import csv

    mapper = AtomMapperService()
    source = ROOT / ('00_当前论文/07_分章代码数据与结果/第三章/数据/'
                     'E03_01_三套数据与角色特征接口/模板接口/template_role_reaction_map.csv')
    with source.open(encoding='utf-8-sig', newline='') as handle:
        perera = list(csv.DictReader(handle))[:5]
    sets = {
        'Suzuki': [(row['reaction_index'], row['mapped_reaction']) for row in perera],
        'BH': [(index, reaction) for index, split, reaction in mapped_bh_examples() if split == 'test'],
    }
    results = []
    for family, records in sets.items():
        package = json.loads((HERE / f'{family}_role_package.json').read_text(encoding='utf-8'))
        for index, mapped in records:
            expected = apply(prepare(mapped), package, verify_parent=False)
            raw = unmap(mapped)
            rows = [apply(prepare(reaction, mapper), package) for reaction in (raw, shuffle(raw))]
            observed = []
            for result in rows:
                if result['status'] != 'aligned':
                    observed.append(result['reason'])
                    continue
                # Compare molecular identity and symmetry-equivalent center atoms, not map numbers.
                equivalent = True
                for side in ('A', 'B'):
                    a, b = (item[side] for item in (expected, result))
                    target = clear_atom_maps(Chem.MolFromSmiles(a['source_smiles']))
                    query = clear_atom_maps(Chem.MolFromSmiles(b['source_smiles']))
                    matches = target.GetSubstructMatches(query, uniquify=False, useChirality=True)
                    equivalent &= (a['canonical_smiles'] == b['canonical_smiles'] and any(
                        m[b['source_center_index_0b']] == a['source_center_index_0b'] for m in matches))
                observed.append('expected_sites' if equivalent else 'different_sites')
            results.append(dict(family=family, id=index, original=observed[0], reversed=observed[1],
                                feature_ready=[row.get('feature_ready', False) for row in rows]))
    (HERE / 'raw_input_check.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(json.dumps(results, ensure_ascii=False), flush=True)
