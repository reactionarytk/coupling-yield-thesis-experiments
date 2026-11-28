"""Compare full reverse enumeration to the size-screened implementation."""
import argparse
import csv
import json
from collections import Counter
from statistics import median
from time import perf_counter

from rdkit import RDLogger

from induce import (HERE, Evidence, Equation, audit_manifest, collect, csv_save, empty_library,
                    equation_key, external_rows, history_rows, matched, parse, prior, recovery, save)
from target_screen import filter_sites, prepare
from verify_inverse_recovery import inverse_candidates

ARMS = {'fixed': (False,False), 'target_screen': (True,False),
        'size_screened_inverse': (False,True), 'combined': (True,True)}
LIBRARY = empty_library()


def reverse(left, right, optimized, counts):
    counts['inverse_checks'] += 1
    try:
        return inverse_candidates(left, right, size_filter=optimized, stats=counts), None
    except (ValueError, RuntimeError) as error:
        return {}, type(error).__name__


def solve(parsed, arm):
    forward_filter, inverse_filter = ARMS[arm]
    counts, outputs = Counter(), []
    start = perf_counter()
    for row, left, right, target in parsed:
        if target is None:
            outputs.append((None,(),{},None))
            continue
        sites = collect(left, LIBRARY)
        if forward_filter:
            sites = filter_sites(left, right, sites, 'target_cut')
        counts['forward_replays'] += len(sites)
        for site in sites.values():
            site.product = prior.replay(left, site.atoms)
        exact = tuple(sorted(key for key, site in sites.items() if site.product == target))
        inverse, error = reverse(left, right, inverse_filter, counts) if len(exact)==1 else ({},None)
        admitted, _ = matched(sites, target, set(inverse))
        outputs.append((admitted,exact,inverse,error))
    return outputs, dict(counts), perf_counter()-start


def compare(name, rows, repeats, lost, ledger):
    parsed = [prepare(row) for row in rows]
    results, counts = {}, {}
    seconds = {arm: [] for arm in ARMS}
    # Check complete dictionaries even when forward verification would skip them.
    reverse_checked = 0
    for _,left,right,target in parsed:
        if target is not None:
            assert reverse(left,right,False,Counter()) == reverse(left,right,True,Counter())
            reverse_checked += 1
    for i in range(repeats):
        order = tuple(ARMS)
        rotation = i % len(order)
        for arm in order[rotation:]+order[:rotation]:
            output, work, elapsed = solve(parsed, arm)
            if arm in results:
                assert output == results[arm] and work == counts[arm]
            results[arm], counts[arm] = output, work
            seconds[arm].append(elapsed)
    summary = dict(n=len(rows), complete_inverse_dictionaries_checked=reverse_checked, arms={})
    for arm, output in results.items():
        assert output == results['fixed'], f'{name}/{arm}: resolver outputs differ'
        summary['arms'][arm] = dict(admitted=sum(x[0] is not None for x in output), **counts[arm],
                                    seconds=seconds[arm], median_seconds=median(seconds[arm]),
                                    old_losses_preserved=sum(row.index in lost and x[0] is not None for row,x in zip(rows,output)))
    if name=='scaffold_test':
        tasks = 0
        for (row,left,right,target), result in zip(parsed, results['combined']):
            a = result[0]
            ledger.append(dict(index=row.index, admitted=a is not None, exact_matches=len(result[1]),
                               old_exclusion_miss=row.index in lost, role_key=a or ''))
            if a:
                sites = collect(left, LIBRARY)
                tasks += len(audit_manifest(Evidence(row,left,right,target,sites,set()), sites[a]))
        summary['role_tasks_checked'] = tasks
    print(name, summary['n'], {k:(v['admitted'],v.get('exact_target_cuts',0),round(v['median_seconds'],3))
                               for k,v in summary['arms'].items()}, flush=True)
    return summary


def repair_cohorts():
    review = HERE.parent / '10_第二三章补证'
    with (recovery.HERE/'recovery_audit.csv').open(encoding='utf-8-sig') as stream:
        history = [dict(index=r['index'], reaction=r['explicit_reaction'], cohort=r['cohort'], reason=r['source_failure'])
                   for r in csv.DictReader(stream)]
    with (review/'controlled_recovery.csv').open(encoding='utf-8-sig') as stream:
        controls = [dict(index=r['case'], reaction=r['reaction'], cohort='controlled', reason='', expected=r['expected']=='True')
                    for r in csv.DictReader(stream)]
    data = HERE.parent/'11_Suzuki自检修复'/'DeepSeek_20261113_预设真值'
    prior_controls = json.loads((data/'inputs.json').read_text(encoding='utf-8'))
    return {'historical_failures': history, 'prior_positive_negative_controls': controls,
            'prior_source_and_repair_controls': prior_controls}


def repair_regression(groups):
    results, ledger = {}, []
    for name, rows in groups.items():
        hist = Counter()
        for row in rows:
            prepared = recovery.parse_reaction(row['reaction'])
            old = recovery.inspect(row, prepared)
            left,right,_ = prepared
            same = True
            admitted = False
            if left is not None and right is not None:
                base, ref_error = reverse(left,right,False,Counter())
                optimized, new_error = reverse(left,right,True,Counter())
                same = base == optimized and ref_error == new_error
                assert same, row['index']
                if old['status']=='verified_single' and not new_error:
                    keys = {recovery.assignment_key(left,tuple(map(tuple, sites)))
                            for sites in json.loads(old['center_sites_json'])}
                    admitted = len(keys)==len(optimized)==1 and keys==set(optimized)
            state = 'admit_single' if admitted else 'double' if old['status']=='verified_double' else 'review'
            hist[state] += 1
            if 'expected' in row:
                assert admitted == row['expected']
            ledger.append(dict(cohort=name, index=row['index'], inverse_equal=same, state=state))
        results[name] = dict(n=len(rows), states=dict(hist))
        print(name, results[name], flush=True)
    csv_save('inverse_repair_regression.csv',ledger)
    return results


def workbench_regression(groups):
    import sys
    from unittest.mock import patch

    sys.path.insert(0, str(recovery.ROOT/'02_代码'/'01_当前代码'/'章节工作台'))
    import chapter2
    import repair_tools
    from app import app
    from compare_repair import evaluate
    from validate_repair_effectiveness import source_gate
    from verify_inverse_recovery import audit

    def full_audit(row, prepared=None, **_):
        return audit(row, prepared, size_filter=False)

    def batch():
        with app.test_client() as client:
            response = client.post('/api/chapter2/run', json={'preset':'all'})
            assert response.status_code == 200
            events = [json.loads(line) for line in response.get_data(as_text=True).splitlines()]
            assert not any(e['type']=='error' for e in events)
            final = events[-1]
            assert final['type']=='result'
            return {key: final[key] for key in ('counts','records','artifacts')}

    with patch.object(chapter2,'audit',full_audit):
        original = batch()
    optimized = batch()
    assert optimized == original
    assert optimized['counts'] == {'admitted':79,'review':27,'double':2} and len(optimized['artifacts'])==158

    cases = groups['prior_source_and_repair_controls']
    truth_path = HERE.parent/'11_Suzuki自检修复'/'DeepSeek_20261113_预设真值'/'reference.json'
    truth = json.loads(truth_path.read_text(encoding='utf-8'))
    source_checks = []
    for row in cases:
        with patch.object(repair_tools,'audit',full_audit):
            before = evaluate(row,'fixed')
        after = evaluate(row,'fixed')
        for result in (before,after):
            result.pop('elapsed_ms')
        assert before == after, row['id']
        ref = truth[row['id']]
        if ref['kind']=='target_conflict':
            assert after['state']=='single'
            gate = source_gate(after,row['reaction'],ref['product'])
            assert gate=='target_source_conflict'
            source_checks.append(dict(id=row['id'], structural='single', simulated_trusted_source=gate))
    assert len(source_checks)==2
    return dict(batch_counts=optimized['counts'], role_tasks=len(optimized['artifacts']),
                fixed_repair_controls=len(cases), alternate_target_cases=source_checks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true', help='historical test only with single timing')
    ap.add_argument('--workbench', action='store_true', help='verify the real workbench endpoint and repair path')
    args = ap.parse_args()
    RDLogger.DisableLog('rdApp.*')
    if args.workbench:
        results = workbench_regression(repair_cohorts())
        save('inverse_workbench_regression.json', results)
        print(results, flush=True)
        return
    quick = args.quick
    rows = history_rows()
    old = json.loads((HERE/'fallback_diagnostic.json').read_text(encoding='utf-8'))
    lost = {r['index'] for r in old['lost_records']}
    ledger = []
    cohorts = {'scaffold_test': rows['test']}
    if not quick:
        dev_keys = {equation_key(*parse(row.reaction)) for row in rows['train']} - {None}
        cohorts.update({'historical_train':rows['train'], **external_rows(dev_keys)})
    output = {name: compare(name, cohort, 7 if name=='scaffold_test' and not quick else 1,
                            lost if name=='scaffold_test' else set(), ledger) for name,cohort in cohorts.items()}
    if not quick:
        save('inverse_optimization_summary.json', dict(cohorts=output, repair=repair_regression(repair_cohorts()),
             note='Retrospective. Prepared-input timings include forward candidate generation and exact inverse, excluding shared parsing and export. Rotated arms on the historical test.'))
        csv_save('inverse_optimization_predictions.csv',ledger)


if __name__=='__main__':
    main()
