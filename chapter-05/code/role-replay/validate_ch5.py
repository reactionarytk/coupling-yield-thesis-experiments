"""Replay archived Chapter 5 calibration with independently permuted public rows."""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CHAPTERS = ROOT / '00_当前论文/07_分章代码数据与结果'
CH5 = CHAPTERS / '第五章'
EXP = 'E05_01_公共图与受保护分组校正'
ARCHIVE = CH5 / '结果' / EXP / '60设置完整结果'
DATA = CH5 / '数据' / EXP / 'results'
EQUATIONS = CHAPTERS / '第三章/数据/E03_01_三套数据与角色特征接口/模板接口/template_role_reaction_map.csv'
sys.path.insert(0, str(CH5 / '代码' / EXP / 'chapter45_revision_20261031'))
from client_role_preprocessing import ClientPreprocessor, PublicPredictor, component_catalogue
from private_calibration import server_predictions
from role_alignment import fit, parse_molecule, prepare, structure_key


SIGMA_2 = 2.149658203125


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def role_reactions():
    rows = {}
    for row in read_csv(EQUATIONS):
        a, b = row['Organoboron_C_component_id'], row['Electrophile_C_component_id']
        reaction = row['mapped_reaction']
        left, right = reaction.split('>>')
        row['variants'] = [reaction, f"{'.'.join(reversed(left.split('.')))}>>{right}"]
        row['variants'] += [f"{'.'.join(left.split('.')[1:] + left.split('.')[:1])}>>{right}"]
        rows[f'{a}|{b}'] = row
    return rows


def public_group_parents(keys):
    parents = {}
    for index, (pair, solvent) in enumerate(keys):
        a, b = pair.split('|')
        for key in [('global',), ('solvent', solvent), ('boryl', a, solvent), ('leaving', b, solvent)]:
            parents.setdefault(key, []).append(index)
    return {key: np.array(indices, dtype=int) for key, indices in parents.items()}


def experiment(folder, equations, components, public_targets, y, output_dir=HERE):
    with np.load(folder / 'public_catalog.npz') as catalogue:
        reference_cats = catalogue['categories']
    with np.load(folder / 'public_evaluation.npz') as archive:
        evaluation = dict(archive)
    with np.load(folder / 'graph_RF_protected_sums.npz') as archive:
        protected = dict(archive)
    with (folder / 'complete.json').open(encoding='utf-8') as source:
        meta = json.load(source)

    keys = evaluation['keys']
    training_pairs = sorted(set(reference_cats[evaluation['pt'], 2]))
    training = [prepare(equations[pair]['variants'][1]) for pair in training_pairs]
    structures_by_id = {value: key for key, value in components.items()}
    anchor = structures_by_id[training_pairs[0].split('|')[0]]
    package = fit(training, anchor)
    package['public_targets'] = public_targets
    predictor = PublicPredictor(folder / 'public_catalog.npz')
    client = ClientPreprocessor(package, components, predictor, keys, public_targets)
    predicted_roles = {pair: [client.roles(rxn) for rxn in row['variants']] for pair, row in equations.items()}
    prediction_matches_site = 0
    for pair, results in predicted_roles.items():
        ref = equations[pair]
        for result in results:
            if (result['status'] == 'aligned'
                and result['A']['map'] == int(ref['Organoboron_C_mapnum'])
                and result['B']['map'] == int(ref['Electrophile_C_mapnum'])):
                prediction_matches_site += 1

    n = len(y)
    test, pt, pv = (evaluation[field] for field in ('test', 'pt', 'pv'))
    assert np.allclose(y[test], evaluation['y_test'])
    private = np.setdiff1d(np.arange(n), np.r_[test, pt, pv])
    private_ids = set(private)
    assert len(private) == meta['private_for_offline_diagnostics']
    fold = meta['fold']
    if meta['kind'] == 'random':
        seed = int(fold.removeprefix('random'))
    else:
        column = {'boryl': 0, 'leaving': 1, 'pair': 2}[meta['kind']]
        seed = 100 + 20 * column + int(fold[-2:])
    solvents = {value: i for i, value in enumerate(sorted(set(reference_cats[:, 5])))}
    probs = np.full((4, 4), .1)
    np.fill_diagonal(probs, .7)
    owner_rng = np.random.default_rng(71630 + seed)
    owners = [owner_rng.choice(4, p=probs[solvents[solvent]]) for solvent in reference_cats[:, 5]]

    original = []
    restated = []
    statuses = Counter()
    naive_catalogue = 0
    for index, (a, b, pair, ligand, reagent, solvent) in enumerate(reference_cats):
        pre = predicted_roles[pair]
        variant = int((owners[index] + index) % 3)
        output = client.encode(pre[variant], ligand, reagent, solvent)
        if output['status'] == 'encoded' and output['categories'] != tuple(reference_cats[index]):
            raise AssertionError(f'Incorrect catalogue assignment in {fold}, index {index}')
        if output['status'] == 'encoded':
            roles = pre[variant]
            ordered_by_column = sorted((roles['A'], roles['B']), key=lambda item: item['source_component_index_0b'])
            first, second = (components[item['canonical_smiles']] for item in ordered_by_column)
            if first == a and second == b and index in private_ids:
                naive_catalogue += 1
        if index in private_ids:
            statuses[output['status']] += 1
        leaf = client.leaves.get((pair, solvent), client.width - 1)
        original.append(dict(status='encoded', leaf=leaf, prediction=predictor.values[tuple(reference_cats[index])]))
        restated.append(output)

    def queries(records):
        return np.stack([client.query(((records[i], y[i]) for i in private if owners[i] == c), float(protected['R']))
                         for c in range(4)])

    truth = queries(original)
    recovered = queries(restated)
    raw_query = protected['query'][0]
    assert protected['names'][0] == 'e0_r0' and np.allclose(truth.sum(0), raw_query, atol=1e-10, rtol=0)
    diff = float(np.max(np.abs(truth - recovered)))
    all_noisy = protected['query'][protected['names'].astype(str).tolist().index('e2_r0')]
    e2 = all_noisy + (recovered.sum(0) - truth.sum(0))
    cats = evaluation['cats_evaluation']
    selection = evaluation['names'].astype(str).tolist().index('graph_RF')
    mu = evaluation['public_predictions'][selection]
    args = (float(protected['R']), keys, public_group_parents(keys), evaluation['public_prob'], len(pt),
            meta['public_reference_N'], SIGMA_2, 4)
    reference = server_predictions(mu, cats, *np.split(all_noisy, 2), *args)
    restored = server_predictions(mu, cats, *np.split(e2, 2), *args)
    pred_diff = max(float(np.max(abs(restored[name] - reference[name]))) for name in reference)
    mae = float(np.mean(abs(restored['adaptive'][len(pv):] - y[test])) * 100)
    assert prediction_matches_site == 3 * len(equations)
    assert statuses == {'encoded': len(private)} and diff == 0.0 and pred_diff == 0.0

    if folder.name == 'random6_matched':
        (output_dir / 'public_role_package.json').write_text(json.dumps(package, indent=2), encoding='utf-8')
        template = next(iter(predicted_roles.values()))[0]
        assert client.encode(template, '', '', '__UNKNOWN__')['status'] == 'outside_catalogue'
        assert client.encode(client.roles('O>>O'), '', '', '')['status'] == 'role_review'
        sample = int(private[0])
        row = reference_cats[sample]
        equation = equations[row[2]]['variants'][1]
        candidate = client.roles(equation)
        mismatch = client.encode({**candidate, 'target_smiles': 'O'}, *row[3:])
        assert mismatch == dict(status='outside_catalogue', reason='target_not_in_public_catalogue')
        novel_pair = ('Br[c:1]1[cH:3][cH:4][cH:5][cH:6][cH:7]1.'
                      'OB(O)[c:2]1[cH:8][cH:9][c:10]([F:11])[cH:12][cH:13]1>>'
                      '[c:1]1(-[c:2]2[cH:8][cH:9][c:10]([F:11])[cH:12][cH:13]2)'
                      '[cH:3][cH:4][cH:5][cH:6][cH:7]1')
        unseen = client.roles(novel_pair)
        assert unseen['status'] == 'aligned'
        outside = client.encode(unseen, *row[3:])
        assert outside == dict(status='outside_catalogue', reason='unknown_substrate')
        assert not client.query([(outside, 0.5), (mismatch, 0.5)], args[0]).any()
        with (output_dir / 'public_example_client_input.csv').open('w', encoding='utf-8', newline='') as output:
            writer = csv.writer(output)
            writer.writerow(['mapped_reaction', 'ligand', 'reagent', 'solvent', 'yield_pct'])
            writer.writerow([equation, *row[3:], y[sample] * 100])
        observations = [(restated[i], y[i]) for i in private[:2]]
        magnitude = np.linalg.norm(client.query(observations, args[0]) - client.query(observations[:1], args[0]))
        assert magnitude <= np.sqrt(2) + 1e-12

    return dict(setting=folder.name, reference_pairs=len(equations), training_pairs=len(training_pairs),
                checked_role_sites=prediction_matches_site, role_variant_checks=3 * len(equations),
                private_rows=len(private), ordered_column_catalogue_hits=naive_catalogue,
                restored_catalogue_hits=statuses['encoded'], role_review=statuses['role_review'],
                outside_catalogue=statuses['outside_catalogue'],
                overflow_rows=sum(restated[i].get('leaf') == client.width - 1 for i in private),
                max_client_query_difference=diff, max_epsilon2_prediction_difference=pred_diff,
                adaptive_epsilon2_mae=mae)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=HERE)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    equations = role_reactions()
    components = component_catalogue(DATA / 'substrate_component_mapping.csv')
    public_targets = {pair: structure_key(parse_molecule(row['mapped_reaction'].split('>>')[1]))
                      for pair, row in equations.items()}
    y = np.array([float(row['yield_pct']) / 100
                  for row in read_csv(DATA / 'categorical_baselines/suzuki_hte_5760_normalized.csv')])
    results = []
    for folder in sorted(ARCHIVE.iterdir()):
        if (folder / 'public_catalog.npz').is_file():
            result = experiment(folder, equations, components, public_targets, y, args.output_dir)
            results.append(result)
            print(result, flush=True)
    assert len(results) == 60
    with (args.output_dir / 'ch5_role_alignment_replay.csv').open('w', encoding='utf-8-sig', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
