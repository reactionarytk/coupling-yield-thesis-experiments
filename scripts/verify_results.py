from pathlib import Path
import ast
import csv
import hashlib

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


def main():
    entries = verify_manifest()
    tables = sum(kind == '论文表' for _, kind, _, _ in entries)
    assert tables == 43, tables
    verify_key_results()
    scripts = list(ROOT.glob('chapter-*/code/**/*.py'))
    for script in scripts:
        ast.parse(script.read_text(encoding='utf-8-sig'), filename=str(script))
    print(f'OK: {tables} tables, {len(entries)} indexed artifacts, {len(scripts)} experiment scripts.')


if __name__ == '__main__':
    main()
