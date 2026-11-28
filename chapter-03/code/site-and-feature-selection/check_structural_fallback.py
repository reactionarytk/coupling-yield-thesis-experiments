"""Follow-up: compare a training-selected structural input to both fixed inputs."""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from evaluate import (DATASETS, HERE, ROLES, append_predictions, build_x, choose_one_se,
                      group_mean, make_features, predict, splits)
from summarize import compare, paired, read

ARMS = {'morgan': 'F0_morgan', 'local': 'F1_cheap'}


def evaluate(dataset):
    df, blocks, cond, numeric, _ = make_features(dataset)
    y = df.yield_pct.to_numpy(float)
    prediction_rows, selection_rows = [], []
    for scheme, fold, train, test in splits(dataset, df):
        role = next((r for r in ROLES if scheme.endswith('_' + r)), None)
        if role is None:
            continue
        labels = df[role + '_component_id'].to_numpy()
        scores = {arm: [] for arm in ARMS}
        for fit, val in GroupKFold(n_splits=3).split(train, groups=labels[train]):
            tr, te = train[fit], train[val]
            for arm, block in ARMS.items():
                a, b = build_x(blocks, cond, numeric, tr, te, block)
                scores[arm].append(group_mean(abs(y[te] - predict(a, b, y[tr])), labels[te]))
        choice = choose_one_se(scores, list(ARMS), {'morgan': 0, 'local': 1})
        selection_rows.append(dict(dataset=dataset, scheme=scheme, fold=fold, choice=choice,
                                   morgan_inner_mae=np.mean(scores['morgan']), local_inner_mae=np.mean(scores['local'])))
        for arm, block in ARMS.items():
            a, b = build_x(blocks, cond, numeric, train, test, block)
            p = predict(a, b, y[train])
            append_predictions(prediction_rows, dataset, scheme, fold, test, labels, y, arm, p)
            if choice == arm:
                append_predictions(prediction_rows, dataset, scheme, fold, test, labels, y, 'selected', p)
    return prediction_rows, selection_rows


def main():
    predictions, selection = [], []
    with threadpool_limits(limits=2):
        for dataset in DATASETS:
            p, s = evaluate(dataset)
            predictions.extend(p)
            selection.extend(s)
    prediction_frame = pd.DataFrame(predictions)
    pivot = paired(prediction_frame)
    original = read('predictions.csv.gz').query('arm == "cheap"')
    original = paired(original)['cheap']
    if not pivot.index.equals(original.index) or not np.allclose(pivot['local'], original, atol=1e-10, rtol=0):
        raise ValueError('Follow-up did not reproduce the original structural baseline')
    effects = compare(pivot, [('selected','local'), ('selected','morgan'), ('local','morgan')])
    effects.to_csv(HERE / 'structural_fallback_effects.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(selection).to_csv(HERE / 'structural_fallback_choices.csv', index=False, encoding='utf-8-sig')
    print(effects.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
