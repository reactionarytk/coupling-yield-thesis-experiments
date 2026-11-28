"""Audit necessary target-graph filters without changing the Suzuki replay rules."""
import json
from collections import Counter
from statistics import median
from time import perf_counter

from rdkit import Chem, RDLogger

from induce import (HERE, Evidence, audit_manifest, collect, csv_save, empty_library, equation_key,
                    external_rows, history_rows, inverse_candidates, matched, parse, prior)

ARMS = ('fixed', 'composition', 'target_cut', 'inverse_first')
LIBRARY = empty_library()


class Graph:
    def __init__(self, molecule):
        self.labels = [(a.GetAtomicNum(), a.GetIsotope()) for a in molecule.GetAtoms()]
        self.adjacent = [tuple(n.GetIdx() for n in a.GetNeighbors()) for a in molecule.GetAtoms()]
        self.pieces = {}
        self.sides = {}

    def side(self, root, handle):
        key = root, handle
        if key in self.sides:
            return self.sides[key]
        seen, stack = {root}, [root]
        while stack:
            index = stack.pop()
            for neighbor in self.adjacent[index]:
                if neighbor not in seen and (index, neighbor) != key and (neighbor, index) != key:
                    seen.add(neighbor)
                    stack.append(neighbor)
        if handle in seen:
            value = None
        else:
            bag = Counter(self.labels[i] for i in seen if self.labels[i][0] != 1)
            first = [i for i in self.adjacent[root] if i in seen and self.labels[i][0] != 1]
            vicinity = tuple(sorted((self.labels[i], tuple(sorted(self.labels[j] for j in self.adjacent[i]
                                                                 if j in seen and j != root and self.labels[j][0] != 1)))
                                    for i in first))
            value = bag, (tuple(sorted(bag.items())), vicinity)
        self.sides[key] = value
        return value


def prepare(row):
    left, right = parse(row.reaction)
    if left is None or right is None:
        return row, None, None, None
    return row, left, right, prior.canonical(right)


def filter_sites(left, right, sites, mode):
    if len(sites) < 2:
        return sites
    graph = Graph(left)
    product_bag = Counter((a.GetAtomicNum(), a.GetIsotope()) for a in right.GetAtoms() if a.GetAtomicNum() != 1)
    compatible = {}
    side_signatures = {}
    for key, site in sites.items():
        a, b = graph.side(*site.atoms[:2]), graph.side(*site.atoms[2:])
        if a is not None and b is not None and a[0] + b[0] == product_bag:
            compatible[key] = site
            side_signatures[key] = tuple(sorted((a[1], b[1])))
    if mode == 'composition' or len(compatible) < 2:
        return compatible
    # The added bond joins distinct input components. In any replay matching
    # the target, this bond is a non-ring C-C bridge. Atom labels and the
    # retained heavy-atom adjacency on both sides survive the graph edit.
    target_graph = Graph(right)
    cuts = set()
    for bond in right.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if bond.IsInRing() or target_graph.labels[i][0] != 6 or target_graph.labels[j][0] != 6:
            continue
        a, b = target_graph.side(i,j), target_graph.side(j,i)
        if a is not None and b is not None and a[0] + b[0] == product_bag:
            cuts.add(tuple(sorted((a[1], b[1]))))
    return {key: site for key, site in compatible.items() if side_signatures[key] in cuts}


def inverse_keys(left, right):
    try:
        return set(inverse_candidates(left, right))
    except (ValueError, RuntimeError):
        return set()


def resolve(prepared, arm):
    _, left, right, target = prepared
    if target is None:
        return None, (), (), 0, 0
    sites = collect(left, LIBRARY)
    inverse = None
    inverse_calls = 0
    if arm == 'inverse_first':
        inverse = inverse_keys(left, right)
        inverse_calls += 1
        sites = {key: site for key, site in sites.items() if len(inverse) == 1 and key in inverse}
    elif arm != 'fixed':
        sites = filter_sites(left, right, sites, arm)
    for site in sites.values():
        site.product = prior.replay(left, site.atoms)
    if inverse is None:
        unique = sum(site.product == target for site in sites.values()) == 1
        inverse = inverse_keys(left, right) if unique else set()
        inverse_calls += int(unique)
    approved, _ = matched(sites, target, inverse)
    exact = tuple(sorted(key for key, site in sites.items() if site.product == target))
    return approved, exact, tuple(sites), len(sites), inverse_calls


def run_rows(rows, arm):
    start = perf_counter()
    result = [resolve(row, arm) for row in rows]
    return result, perf_counter() - start


def compare(name, rows, missed, ledger):
    parsed = [prepare(row) for row in rows]
    outputs = {}
    repeats = 5 if name == 'scaffold_test' else 1
    times = {arm: [] for arm in ARMS}
    for n in range(repeats):
        order = ARMS[n % len(ARMS):] + ARMS[:n % len(ARMS)]
        for arm in order:
            results, seconds = run_rows(parsed, arm)
            if arm in outputs:
                assert results == outputs[arm]
            outputs[arm] = results
            times[arm].append(seconds)
    baseline = outputs['fixed']
    summary = {}
    for arm, results in outputs.items():
        if arm in ('composition', 'target_cut'):
            assert all(old[1] == new[1] for old,new in zip(baseline, results)), 'Filter removed an exact forward match'
        pairs = list(zip(baseline, results))
        fields = dict(admitted=sum(new[0] is not None for _,new in pairs),
                      decision_or_role_differences=sum(old[0] != new[0] for old,new in pairs),
                      preserved_exact_candidate_sets=sum(old[1] == new[1] for old,new in pairs),
                      forward_replays=sum(x[3] for x in results), inverse_checks=sum(x[4] for x in results),
                      seconds=times[arm], median_seconds=median(times[arm]),
                      previously_lost_admitted=sum(row.index in missed and new[0] is not None
                                                   for row,new in zip(rows, results)))
        for row, (old, new) in zip(rows, pairs):
            ledger.append(dict(cohort=name, index=row.index, arm=arm, admitted=new[0] is not None,
                               equivalent_to_fixed=old[0] == new[0], exact_set_preserved=old[1] == new[1],
                               replays=new[3], inverse_checks=new[4], previously_lost=row.index in missed))
        summary[arm] = fields
        print(name, arm, {k:v for k,v in fields.items() if k!='seconds'}, flush=True)
    if name == 'scaffold_test':
        manifest_count = 0
        for current, new in zip(parsed, outputs['target_cut']):
            if new[0] is None:
                continue
            row, left, right, target = current
            sites = collect(left, LIBRARY)
            # Compare the selected role key and export the original indices.
            manifest_count += len(audit_manifest(Evidence(row,left,right,target,sites,set()), sites[new[0]]))
        summary['target_cut_role_tasks_checked'] = manifest_count
    return summary


def main():
    RDLogger.DisableLog('rdApp.*')
    rows = history_rows()
    dev_keys = {equation_key(*parse(r.reaction)) for r in rows['train']} - {None}
    fallback = json.loads((HERE/'fallback_diagnostic.json').read_text(encoding='utf-8'))
    missed = {r['index'] for r in fallback['lost_records']}
    ledger = []
    cohorts = {'scaffold_test': rows['test'], **external_rows(dev_keys)}
    summary = {key: compare(key, block, missed if key=='scaffold_test' else set(), ledger)
               for key,block in cohorts.items()}
    target = HERE / 'target_screen_summary.json'
    target.write_text(json.dumps(dict(cohorts=summary, note='Retrospective after holdout failure inspection; no trained exclusion. Times include candidate generation, forward replay and inverse check, excluding common parsing and role export. Five rotated repetitions on history.'), indent=2), encoding='utf-8')
    csv_save('target_screen_predictions.csv', ledger)


if __name__ == '__main__':
    main()
