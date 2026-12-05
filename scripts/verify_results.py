from pathlib import Path
import ast
import csv
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with (ROOT / path).open(encoding='utf-8-sig', newline='') as file:
        return list(csv.reader(file))


def table(chapter, number):
    return rows(f'chapter-{chapter:02}/tables/table-{number}.csv')


def verify_manifest():
    entries = rows('docs/provenance.csv')[1:]
    assert len({path for path, _, _, _ in entries}) == len(entries)
    for path, _, _, expected in entries:
        source = ROOT / path
        assert source.is_file(), path
        observed = hashlib.sha256(source.read_bytes()).hexdigest()
        assert observed == expected, path
    return entries


def verify_key_results():
    suzuki, heck = table(2, '2.2')[1:3]
    assert suzuki == ['Suzuki', '922', '901', '922', '880']
    assert heck == ['Heck', '332', '309', '332', '291']
    t = table(3, '3.3')
    assert (t[1][1], t[2][1]) == ('8.040', '7.899')
    assert table(4, '4.6')[1][1:5] == ['7.890', '8.867', '-0.977', '10/10']
    t = table(4, '4.9')
    assert t[1][2:4] == ['13.490', '4.578']
    assert t[3][1:4] == ['8', '12.071', '4.677']
    assert table(5, '5.1')[2][1:3] == ['11.396 ± 0.703', '10.750']
    t = table(5, '5.4')[1:]
    totals = [sum(int(row[c].replace(',', '')) for row in t) for c in range(1, 4)]
    assert totals == [60, 100499, 237778]
    repeats = rows('chapter-05/results/federated-calibration/metrics_by_repeat.csv')
    assert repeats[0][:5] == ['fold', 'kind', 'scenario', 'base', 'method']
    assert len({row[0] for row in repeats[1:]}) == 30
    assert len({tuple(row[:3]) for row in repeats[1:]}) == 60


def verify_role_first():
    result_dir = ROOT / 'chapter-02/results/role-first'
    with (result_dir / 'summary.csv').open(encoding='utf-8-sig', newline='') as file:
        summary = {(row['family'], row['split']): row for row in csv.DictReader(file)}
    assert len(summary) == 6
    for family, counts in {'Heck': (292, 308, 313), 'Suzuki': (880, 897, 905)}.items():
        report = json.loads((result_dir / f'{family.lower()}_role_first.json').read_text(encoding='utf-8'))
        for split, expected in zip(('historic_scaffold', 'neutral_scaffold', 'random'), counts):
            entry = report['protocols'][split]
            assert entry['metrics']['strict'] == int(summary[family, split]['strict']) == expected
        historical = report['protocols']['historic_scaffold']
        robustness = historical['robustness']
        for transform in ('swapped', 'map', 'random_smiles'):
            assert robustness[f'{transform}_invariant'] == historical['test']
            assert robustness[f'{transform}_source_indices_ok'] == robustness[f'{transform}_accepted']
    interface = json.loads((result_dir / 'chapter3_perera_interface.json').read_text(encoding='utf-8'))
    assert interface['agreed_with_saved_local_indices'] == interface['pairs'] == 15
    with (result_dir / 'chapter5_role_alignment_replay.csv').open(encoding='utf-8-sig', newline='') as file:
        replay = list(csv.DictReader(file))
    assert len(replay) == len({row['setting'] for row in replay}) == 60
    for key in ('max_client_query_difference', 'max_epsilon2_prediction_difference'):
        assert all(float(row[key]) == 0 for row in replay)


def verify_suzuki1():
    directory = ROOT / 'experiments/suzuki1/results'

    def read(filename):
        with (directory / filename).open(encoding='utf-8-sig', newline='') as file:
            return list(csv.DictReader(file))

    audit = json.loads((directory / 'cohort_audit.json').read_text(encoding='utf-8'))
    assert audit['chapter2_technical_success'] == audit['row_index_intersection'] == 4610
    assert audit['parsed_cohort'] == 4627 and audit['current_only'] == 17
    counts = read('fold_counts.csv')
    candidates = {(row['protocol'], row['model']): row for row in read('rf_gate_metrics.csv')}
    regressors = {
        (row['protocol'], row['model']): row for row in read('overall_metrics.csv')
        if row['subset'] == 'all'
    }
    tests = {
        'product_scaffold': (4627, 462, 13.88, 15.21, 75.5, 8.89, 8.01),
        'boryl_unseen': (4623, 460, 12.71, 13.85, 84.6, 7.34, 6.67),
    }
    for protocol, (n, k, rf, graph, hit_rate, before, after) in tests.items():
        folds = [row for row in counts if row['protocol'] == protocol and row['split'] == 'test']
        assert {int(row['fold']) for row in folds} == set(range(1, 6))
        assert len(folds) == 5 and sum(int(row['records']) for row in folds) == n
        assert round(float(regressors[protocol, 'rf_ecfp_fixed']['mae']), 2) == rf
        assert round(float(regressors[protocol, 'graph_original_long']['mae']), 2) == graph
        raw, shifted = (candidates[protocol, method] for method in ('rf', 'rf_shift'))
        assert float(raw['n']) == float(shifted['n']) == k
        assert raw['high_fraction'] == shifted['high_fraction']
        assert round(100 * float(raw['high_fraction']), 1) == hit_rate
        assert round(float(raw['mae']), 2) == before and round(float(shifted['mae']), 2) == after


def main():
    entries = verify_manifest()
    tables = sum(kind == '论文表' for _, kind, _, _ in entries)
    assert tables == 43, tables
    verify_key_results()
    verify_role_first()
    verify_suzuki1()
    scripts = list(ROOT.glob('chapter-*/code/**/*.py'))
    scripts.extend(ROOT.glob('experiments/*/code/**/*.py'))
    for script in scripts:
        ast.parse(script.read_text(encoding='utf-8-sig'), filename=str(script))
    print(f'OK: {tables} tables, {len(entries)} indexed artifacts, {len(scripts)} experiment scripts.')


if __name__ == '__main__':
    main()
