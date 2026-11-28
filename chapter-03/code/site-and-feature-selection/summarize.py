"""Recompute paired effects and apply the frozen experiment gates."""
import json

import numpy as np
import pandas as pd

from evaluate import GROUP_NAMES, HERE

STRATA = ['dataset', 'scheme', 'model']
KEY = STRATA + ['fold', 'row_id', 'component']


def read(name):
    return pd.read_csv(HERE / name, dtype={'fold': str})


def paired(frame):
    if frame.duplicated(KEY + ['arm']).any():
        raise ValueError('Duplicate predictions')
    if not frame.groupby(KEY).y_true.nunique().eq(1).all():
        raise ValueError('Endpoint mismatch')
    frame['error'] = abs(frame.y_true - frame.y_pred)
    pivot = frame.pivot(index=KEY, columns='arm', values='error')
    if not np.isfinite(pivot.to_numpy()).all():
        raise ValueError('Incomplete paired arms')
    return pivot


def effect(left, right):
    a = left.groupby(level='component').mean()
    b = right.groupby(level='component').mean()
    delta = (a-b).to_numpy()
    rng = np.random.default_rng(61113)
    lower, upper = np.quantile(rng.choice(delta, size=(4000, len(delta)), replace=True).mean(axis=1), [.025, .975])
    return dict(rows=len(left), components=len(delta), mae=float(a.mean()), reference_mae=float(b.mean()),
                delta=float(delta.mean()), interval_lo=float(lower), interval_hi=float(upper),
                components_improved=int((delta < 0).sum()))


def compare(pivot, pairs):
    results = []
    for (dataset, scheme, model), subset in pivot.groupby(level=STRATA):
        for arm, reference in pairs:
            results.append(dict(dataset=dataset, scheme=scheme, model=model, arm=arm, reference=reference,
                                **effect(subset[arm], subset[reference])))
    return pd.DataFrame(results)


def permutation_signals(frame, pivot):
    records = []
    for arm in ['all', *GROUP_NAMES]:
        names = [f'perm{i}_{arm}' for i in range(3)]
        informative = frame[frame.arm.isin(names)].groupby(KEY).informative.any().reindex(pivot.index)
        if informative.isna().any():
            raise ValueError('Missing permutation audit')
        relevant = pivot.loc[informative].assign(perm_mean=pivot.loc[informative, names].mean(axis=1))
        records.append(compare(relevant, [(arm, 'cheap'), (arm, 'perm_mean')]))
    result = pd.concat(records, ignore_index=True)
    result['eligible'] = (result.components >= 3) & (result.delta <= -.2) & (result.interval_hi < 0)
    return result


def main():
    predictions = read('predictions.csv.gz')
    pivot = paired(predictions)
    location = paired(read('location_predictions.csv.gz'))
    selection = read('selection.csv')
    coverage = read('location_coverage.csv')
    if len(coverage) != 33 or not selection.groupby('selector').size().eq(33).all():
        raise ValueError('Unexpected number of completed role-held-out folds')
    matched = location.reset_index().query('model == "ridge"').groupby(['dataset','scheme','fold']).size()
    if not np.array_equal(matched.reindex(coverage.set_index(['dataset','scheme','fold']).index, fill_value=0),
                          coverage.matched_test.to_numpy()):
        raise ValueError('Matched prediction counts disagree with eligibility ledger')
    signal = permutation_signals(predictions, pivot)
    signal.to_csv(HERE / 'signal_effects.csv', index=False, encoding='utf-8-sig')
    stage1 = (signal[signal.arm.ne('all')].groupby(['dataset','scheme','arm']).eligible.all()
              .rename('passed').reset_index())
    stage1['role'] = stage1.scheme.str.rsplit('_', n=1).str[-1]
    signal_gates = (stage1[stage1.passed].groupby(['role','arm']).dataset.nunique().rename('datasets').reset_index())
    selection_effects = compare(pivot, [(arm, 'cheap') for arm in ('all','preset','scalar','grouped')]
                                + [('grouped', ref) for ref in ('all','preset','scalar')])
    selection_effects.to_csv(HERE / 'selection_effects.csv', index=False, encoding='utf-8-sig')
    grouping = selection_effects.query('arm == "grouped"').set_index(['dataset','scheme','reference'])
    accuracy = ((grouping.delta <= -.2) & (grouping.interval_hi < 0)).unstack('reference')[['cheap','scalar']].all(axis=1)
    noninferior = (grouping.interval_hi <= .2).unstack('reference')[['all','scalar','cheap']].all(axis=1)
    sizes = selection.query('selector == "grouped"').groupby(['dataset','scheme']).n_charge_columns.agg(['max','sum'])
    stage2 = (accuracy | (noninferior & (sizes['max'] <= 12) & (sizes['sum'] > 0))).rename('passed').reset_index()
    stage2['role'] = stage2.scheme.str.rsplit('_', n=1).str[-1]
    stage2_pass = bool((stage2[stage2.passed].groupby('role').dataset.nunique() >= 2).any())
    stage1_pass = bool((signal_gates.datasets >= 2).any())
    location_pairs = [('true_structure','morgan_conditions'), ('true_structure','shifted_structure'),
                      ('true_structure_true_charge','true_structure_shifted_charge'),
                      ('true_structure_true_charge','true_structure'),
                      ('true_structure_true_charge','shifted_structure_shifted_charge')]
    compare(location, location_pairs).to_csv(HERE / 'location_effects.csv', index=False, encoding='utf-8-sig')
    complete = coverage.query('n_train == matched_train and n_test == matched_test')
    complete_keys = pd.MultiIndex.from_frame(complete[['dataset','scheme','fold']])
    location_folds = location.index.droplevel(['model','row_id','component'])
    compare(location.loc[location_folds.isin(complete_keys)], location_pairs).to_csv(
        HERE / 'location_complete_cohort_effects.csv', index=False, encoding='utf-8-sig')
    hindsight = read('inner_hindsight.csv')
    hindsight['optimistic_gain'] = hindsight.cheap_mae - hindsight.hindsight_mae
    hindsight.groupby(['dataset','scheme']).optimistic_gain.agg(['size','mean','median']).to_csv(
        HERE / 'hindsight_summary.csv', encoding='utf-8-sig')
    jobs = read('acquisition_counts.csv')
    jobs.groupby(['dataset','scheme','arm','method'])[['cold_unique_substrates','training_cache_unique_substrates']].sum().to_csv(
        HERE / 'acquisition_summary.csv', encoding='utf-8-sig')
    decision = dict(stage_1_pass=stage1_pass, stage_2_pass=stage2_pass,
                    stage_3_status='requires heterogeneity check' if stage1_pass and stage2_pass else 'stop before dynamic acquisition',
                    fixed_signal_candidates=signal_gates.to_dict('records'),
                    stage_2_by_task=stage2.to_dict('records'), location_folds_with_predictions=len(matched),
                    location_folds_with_complete_coverage=len(complete), selection_folds=33,
                    added_nonempty_by_selector=selection.assign(nonempty=selection.n_charge_columns.gt(0)).groupby('selector').nonempty.sum().to_dict())
    (HERE / 'decision.json').write_text(json.dumps(decision, indent=2), encoding='utf-8')
    print(json.dumps(decision, indent=2))


if __name__ == '__main__':
    main()
