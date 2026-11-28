"""Compare atom alignment and training-only selection on archived Suzuki data."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import MinMaxScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
CH2 = HERE.parents[1] / '02_第二章_反应中心与模板'
sys.path.insert(0, str(CH2 / '09_Suzuki恢复与邻域验证'))
sys.path.insert(0, str(CH2 / '10_第二三章补证'))
from compare_atom_groups import model_set
from select_shells import DATASETS, dft_readout, prior
from feature_experiments import build_x, make_features, splits, tables
from nested_feature_selection import ARMS as PRESET_ARMS, COST as PRESET_COST

ROLES = ('boryl', 'leaving')
METHODS = ('xtb', 'dft')
REGIONS = ('center_handle', 'shell1', 'shell2')
GROUPS = [(role, region, method) for role in ROLES for region in REGIONS for method in METHODS]
GROUP_NAMES = ['_'.join(group) for group in GROUPS]
SEEDS = (61113, 61117, 61119)
FINGERPRINT = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=256, includeChirality=False)


def shells(mol, center, handle):
    return [[index for index in shell if index != handle] for shell in prior.neighbors(mol, center)[1:]]


def local_charges(charges, center, handle, neighborhoods):
    groups = [charges[[center, handle]].T]
    for indices in neighborhoods:
        values = charges[indices]
        groups.append(np.column_stack((values.mean(axis=0), values.std(axis=0))))
    return np.asarray(groups).reshape(-1)


def choose_shift(mol, center, handle, neighborhoods):
    ranks = Chem.CanonicalRankAtoms(mol, breakTies=False)
    atom = mol.GetAtomWithIdx(center)
    distances = Chem.GetDistanceMatrix(mol)
    choices = []
    for alt in mol.GetAtoms():
        idx = alt.GetIdx()
        if alt.GetAtomicNum() != 6 or idx == handle or ranks[idx] == ranks[center]:
            continue
        local = shells(mol, idx, handle)
        if all(local):
            key = (alt.GetIsAromatic() != atom.GetIsAromatic(), alt.IsInRing() != atom.IsInRing(),
                   abs(alt.GetDegree() - atom.GetDegree()),
                   sum(abs(len(a) - len(b)) for a, b in zip(local, neighborhoods)),
                   distances[center, idx], ranks[idx], idx)
            choices.append((key, idx, local))
    return min(choices)[1:] if choices else (None, None)


def read_atom_data(dataset):
    _, mapping, xtb, dft, _, _ = tables(dataset)
    directory = DATASETS[dataset]
    real, wrong, shuffled, local, structures, audit = {}, {}, {}, {}, {}, []
    rngs = [np.random.default_rng(seed) for seed in SEEDS]
    for row in mapping.sort_values('component_id').itertuples():
        cid = row.component_id
        conf = f"conf_{int(xtb.loc[cid, 'selected_conformer']):02d}"
        work = directory / 'xtb_unique_substrates' / cid / conf
        mol = Chem.MolFromSmiles(row.molecule_smiles)
        n = mol.GetNumAtoms()
        structures[cid] = Chem.MolToSmiles(mol)
        geometry = Chem.MolFromMolBlock((work / 'xtbopt.mol').read_text(encoding='utf-8'), removeHs=False, sanitize=False)
        initial = Chem.MolFromMolBlock((work / 'input.mol').read_text(encoding='utf-8'), removeHs=False, sanitize=False)
        x = np.asarray((work / 'charges').read_text().split(), dtype=float)
        if (geometry is None or initial is None or len(x) != geometry.GetNumAtoms()
                or prior.ordering_signature(geometry) != prior.ordering_signature(initial)
                or prior.ordering_signature(initial, n) != prior.ordering_signature(mol)):
            raise ValueError(f'{dataset}/{cid}: incompatible atom ordering')
        charges = np.column_stack((x, dft_readout(directory / 'dft_unique_substrates_fast' / cid, geometry)))[:n]
        center, handle = int(row.center_carbon_index_0b), int(row.handle_atom_index_0b)
        for idx, prefix in ((center, 'center_carbon'), (handle, 'handle_atom')):
            expected = [xtb.loc[cid, prefix + '_q'], dft.loc[cid, prefix + '_mulliken_q']]
            if not np.allclose(charges[idx], expected, atol=.001, rtol=0):
                raise ValueError(f'{dataset}/{cid}: anchor readout mismatch')
        neighborhoods = shells(mol, center, handle)
        real[cid] = local_charges(charges, center, handle, neighborhoods)
        elements = np.array([a.GetAtomicNum() for a in mol.GetAtoms()])
        shuffled[cid] = []
        for rng in rngs:
            lookup = np.arange(n)
            for element in np.unique(elements):
                order = rng.permutation(np.flatnonzero(elements == element))
                lookup[order] = np.roll(order, 1)
            shuffled[cid].append(local_charges(charges[lookup], center, handle, neighborhoods))
        alt, shifted_shells = choose_shift(mol, center, handle, neighborhoods)
        if alt is not None:
            wrong[cid] = local_charges(charges, alt, handle, shifted_shells)
            atom = mol.GetAtomWithIdx(alt)
            local[cid] = (FINGERPRINT.GetFingerprintAsNumPy(mol, fromAtoms=[alt]),
                          [atom.GetDegree(), atom.GetIsAromatic(), atom.IsInRing()])
        audit.append(dict(dataset=dataset, component=cid, role=row.handle_type, center=center, handle=handle,
                          shifted_center=alt, index_source=getattr(row, 'index_source', ''),
                          true_shell1=len(neighborhoods[0]), true_shell2=len(neighborhoods[1]),
                          shifted_shell1=len(shifted_shells[0]) if shifted_shells else None,
                          shifted_shell2=len(shifted_shells[1]) if shifted_shells else None))
    return real, wrong, shuffled, local, structures, audit


def group_mean(errors, groups):
    return float(pd.Series(errors).groupby(groups).mean().mean())


def residual_order(a, charges, y, labels):
    """Rank charge columns against the cheap model's training residuals."""
    residual = y - Ridge(alpha=10).fit(a, y).predict(a)
    _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[inverse]
    weights /= weights.sum()
    centered = charges - weights @ charges
    norm = np.sqrt(weights @ (centered ** 2))
    covariance = (residual * weights) @ centered
    scores = np.divide(abs(covariance), norm, out=np.zeros_like(norm), where=norm > 1e-12)
    scalar = np.argsort(-scores, kind='stable')
    grouped = np.argsort(-np.linalg.norm(scores.reshape(-1, 2), axis=1), kind='stable')
    return scalar, np.column_stack((2 * grouped, 2 * grouped + 1)).ravel()


def candidate_columns(scalar, grouped):
    candidates = {'cheap': [], 'all': list(range(len(scalar)))}
    candidates.update({name: [2*i, 2*i+1] for i, name in enumerate(GROUP_NAMES)})
    for size in (2, 4, 6):
        candidates[f'scalar_{size}'] = scalar[:size].tolist()
        candidates[f'grouped_{size}'] = grouped[:size].tolist()
    return candidates


def choose_one_se(scores, arms, costs):
    best = min(arms, key=lambda name: np.mean(scores[name]))
    limit = np.mean(scores[best]) + np.std(scores[best], ddof=1) / np.sqrt(len(scores[best]))
    return min((name for name in arms if np.mean(scores[name]) <= limit),
               key=lambda name: (costs[name], np.mean(scores[name]), name))


def predict(a, b, y, model=None):
    model = Ridge(alpha=10) if model is None else model
    return model.fit(a, y).predict(b).clip(0, 100)


def join(a, q, cols):
    return np.column_stack((a, q[:, cols])) if cols else a


def append_predictions(output, dataset, scheme, fold, test, labels, y, arm, prediction, model='ridge',
                       informative=None):
    for pos, idx in enumerate(test):
        output.append(dict(dataset=dataset, scheme=scheme, fold=fold, row_id=int(idx), component=labels[idx],
                           model=model, arm=arm, y_true=y[idx], y_pred=prediction[pos],
                           informative=True if informative is None else bool(informative[pos])))


def compare_locations(dataset, scheme, fold, train, test, role, roles, y, data, charges, wrong, local, output):
    blocks, cond, numeric = data
    role_index = ROLES.index(role)
    labels = roles[:, role_index]
    available = np.isin(labels, list(wrong))
    tr, te = train[available[train]], test[available[test]]
    counts = dict(dataset=dataset, scheme=scheme, fold=fold, n_train=len(train), n_test=len(test),
                  matched_train=len(tr), matched_test=len(te))
    if len(tr) == 0 or len(te) == 0:
        return counts
    cols = slice(12 * role_index, 12 * (role_index + 1))
    shifted = charges[:, cols].copy()
    shifted[available] = np.vstack([wrong[cid] for cid in labels[available]])
    cheap = blocks['cheap']
    altered = cheap.copy()
    width = cheap.shape[1] // 2
    start = width * role_index
    for idx in np.flatnonzero(available):
        fp, atom_properties = local[labels[idx]]
        altered[idx, start:start+256] = fp
        altered[idx, start+266:start+269] = atom_properties
    baseline_train, baseline_test = build_x(blocks, cond, numeric, tr, te, 'F0_morgan')
    keep = (np.ptp(cheap[tr], axis=0) > 0) | (np.ptp(altered[tr], axis=0) > 0)
    cheap_scale = MinMaxScaler().fit(cheap[tr][:, keep])
    shifted_scale = MinMaxScaler().fit(altered[tr][:, keep])
    a = np.column_stack((baseline_train, cheap_scale.transform(cheap[tr][:, keep])))
    b = np.column_stack((baseline_test, cheap_scale.transform(cheap[te][:, keep])))
    aa = np.column_stack((baseline_train, shifted_scale.transform(altered[tr][:, keep])))
    bb = np.column_stack((baseline_test, shifted_scale.transform(altered[te][:, keep])))
    for model_name, model in model_set().items():
        arms = {'morgan_conditions': (baseline_train, baseline_test),
                'true_structure': (a, b), 'shifted_structure': (aa, bb)}
        for name, qm, base_train, base_test in (
            ('true_structure_true_charge', charges[:, cols], a, b),
            ('true_structure_shifted_charge', shifted, a, b),
            ('shifted_structure_shifted_charge', shifted, aa, bb),
        ):
            scaler = MinMaxScaler().fit(qm[tr])
            arms[name] = (np.column_stack((base_train, scaler.transform(qm[tr]))),
                          np.column_stack((base_test, scaler.transform(qm[te]))))
        for name, (xtr, xte) in arms.items():
            p = predict(xtr, xte, y[tr], model)
            append_predictions(output, dataset, scheme, fold, te, labels, y, name, p, model_name)
    return counts


def evaluate(dataset):
    real, wrong, shuffled, local, structures, audit = read_atom_data(dataset)
    frame, blocks, cond, numeric, _ = make_features(dataset)
    y = frame.yield_pct.to_numpy(float)
    roles = frame[[r+'_component_id' for r in ROLES]].to_numpy()
    charges = np.hstack([np.vstack([real[cid] for cid in ids]) for ids in roles.T])
    permuted = [np.hstack([np.vstack([shuffled[cid][j] for cid in ids]) for ids in roles.T])
                for j in range(len(SEEDS))]
    outer, location, coverage, choices, diagnostics, jobs = [], [], [], [], [], []
    for scheme, fold, train, test in splits(dataset, frame):
        role = next((role for role in ROLES if scheme.endswith('_'+role)), None)
        if role is None:
            continue
        labels = roles[:, ROLES.index(role)]
        if set(labels[train]) & set(labels[test]) or ({structures[cid] for cid in labels[train]}
                                                     & {structures[cid] for cid in labels[test]}):
            raise ValueError(f'{dataset}/{scheme}/{fold}: held-out structures overlap')
        inner_rows = []
        for fit, val in GroupKFold(n_splits=3).split(train, groups=labels[train]):
            tr, te = train[fit], train[val]
            if set(labels[tr]) & set(labels[te]) or np.intersect1d(te, test).size:
                raise ValueError('Inner fold leakage')
            a, b = build_x(blocks, cond, numeric, tr, te, 'F1_cheap')
            scale = MinMaxScaler().fit(charges[tr])
            qtr, qte = scale.transform(charges[tr]), scale.transform(charges[te])
            candidates = candidate_columns(*residual_order(a, qtr, y[tr], labels[tr]))
            errors = {name: abs(y[te] - predict(join(a, qtr, cols), join(b, qte, cols), y[tr]))
                      for name, cols in candidates.items()}
            for name in PRESET_ARMS[1:]:
                xx, vv = build_x(blocks, cond, numeric, tr, te, name)
                errors[name] = abs(y[te] - predict(xx, vv, y[tr]))
            inner_rows.append((labels[te], errors))
        scores = {name: [group_mean(errors[name], ids) for ids, errors in inner_rows]
                  for name in inner_rows[0][1]}
        for ids, errors in inner_rows:
            fixed = ['cheap', 'all', *GROUP_NAMES, *PRESET_ARMS[1:]]
            for cid in np.unique(ids):
                subset = ids == cid
                name = min(fixed, key=lambda arm: errors[arm][subset].mean())
                diagnostics.append(dict(dataset=dataset, scheme=scheme, fold=fold, component=cid,
                                        cheap_mae=errors['cheap'][subset].mean(), hindsight_arm=name,
                                        hindsight_mae=errors[name][subset].mean()))
        chosen = {'preset': choose_one_se(scores, ['cheap', *PRESET_ARMS[1:]], {'cheap':0, **PRESET_COST})}
        for mode in ('scalar', 'grouped'):
            costs = {'cheap': 0, **{f'{mode}_{n}': n for n in (2, 4, 6)}}
            chosen[mode] = choose_one_se(scores, list(costs), costs)

        a, b = build_x(blocks, cond, numeric, train, test, 'F1_cheap')
        scale = MinMaxScaler().fit(charges[train])
        qtr, qte = scale.transform(charges[train]), scale.transform(charges[test])
        candidates = candidate_columns(*residual_order(a, qtr, y[train], labels[train]))
        fixed = ['cheap', 'all', *GROUP_NAMES]
        predictions = {name: predict(join(a, qtr, candidates[name]), join(b, qte, candidates[name]), y[train])
                       for name in dict.fromkeys([*fixed, chosen['scalar'], chosen['grouped']])}
        for name in fixed:
            append_predictions(outer, dataset, scheme, fold, test, labels, y, name, predictions[name])
        for j, pmat in enumerate(permuted):
            ps = MinMaxScaler().fit(pmat[train])
            pt, pv = ps.transform(pmat[train]), ps.transform(pmat[test])
            for name in ['all', *GROUP_NAMES]:
                cols = candidates[name]
                changed = np.any(abs(pmat[test][:, cols] - charges[test][:, cols]) > 1e-10, axis=1)
                p = predict(join(a, pt, cols), join(b, pv, cols), y[train])
                append_predictions(outer, dataset, scheme, fold, test, labels, y, f'perm{j}_{name}', p,
                                   informative=changed)
        for mode, name in chosen.items():
            if mode == 'preset' and name != 'cheap':
                xx, vv = build_x(blocks, cond, numeric, train, test, name)
                p = predict(xx, vv, y[train])
            else:
                p = predictions[name]
            append_predictions(outer, dataset, scheme, fold, test, labels, y, mode, p)
            cols = candidates.get(name, [])
            choices.append(dict(dataset=dataset, scheme=scheme, fold=fold, selector=mode, choice=name,
                                n_charge_columns=len(cols) if mode != 'preset' else (0 if name=='cheap' else 24 if name=='F4_joint' else 12),
                                selected_groups=';'.join(sorted({GROUP_NAMES[i//2] for i in cols})),
                                inner_mean_mae=np.mean(scores[name]), baseline_inner_mean_mae=np.mean(scores['cheap'])))
        for arm, cols in [('cheap', []), ('all', candidates['all']), ('grouped', candidates[chosen['grouped']])]:
            methods = {(ROLES.index(GROUPS[i//2][0]), GROUPS[i//2][2]) for i in cols}
            requirements = {m: {structures[cid] for r, method in methods if method == m for cid in roles[test, r]}
                            for m in METHODS}
            requirements['xtb'].update(requirements['dft'])
            warm = {structures[cid] for cid in roles[train].ravel()}
            for method, ids in requirements.items():
                jobs.append(dict(dataset=dataset, scheme=scheme, fold=fold, arm=arm, method=method,
                                 cold_unique_substrates=len(ids), training_cache_unique_substrates=len(ids-warm)))
        coverage.append(compare_locations(dataset, scheme, fold, train, test, role, roles, y,
                                          (blocks, cond, numeric), charges, wrong, local, location))
        print(dataset, scheme, fold, chosen, flush=True)
    return outer, location, coverage, choices, diagnostics, jobs, audit


def main():
    names = ('predictions', 'location_predictions', 'location_coverage', 'selection', 'inner_hindsight',
             'acquisition_counts', 'atom_audit')
    results = {name: [] for name in names}
    with threadpool_limits(limits=2):
        for dataset in DATASETS:
            for name, records in zip(names, evaluate(dataset)):
                results[name].extend(records)
            for name, records in results.items():
                suffix = '.csv.gz' if name.endswith('predictions') else '.csv'
                pd.DataFrame(records).to_csv(HERE / (name + suffix), index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
