"""Paired ablations for center, handle, and shell charge assignment."""
import sys
from collections import defaultdict

import numpy as np
from rdkit import Chem
from sklearn.linear_model import Ridge
from sklearn.preprocessing import MinMaxScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

from validate_recovery import rec, write_csv
from select_shells import DATASETS, dft_readout, prior
from feature_experiments import build_x, make_features, splits, tables


def compose(charges, center, handle, shells):
    output = [charges[center], charges[handle]]
    for shell in shells:
        values = charges[[i for i in shell if i != handle]]
        if not len(values):
            raise ValueError('Empty shell in complete cohort')
        output.extend((values.mean(axis=0), values.std(axis=0)))
    return np.concatenate(output)


def atom_features(dataset):
    _, mapping, xtb, dft, _, _ = tables(dataset)
    folder = DATASETS[dataset]
    descriptors = {}
    rng = np.random.default_rng(61107)
    for row in mapping.sort_values('component_id').itertuples():
        cid = row.component_id
        conf = f"conf_{int(xtb.loc[cid,'selected_conformer']):02d}"
        work = folder/'xtb_unique_substrates'/cid/conf
        mol = Chem.MolFromSmiles(row.molecule_smiles)
        n = mol.GetNumAtoms()
        geometry = Chem.MolFromMolBlock((work/'xtbopt.mol').read_text(encoding='utf-8'), removeHs=False, sanitize=False)
        initial = Chem.MolFromMolBlock((work/'input.mol').read_text(encoding='utf-8'), removeHs=False, sanitize=False)
        if geometry is None or initial is None or prior.ordering_signature(geometry)!=prior.ordering_signature(initial):
            raise ValueError(f'{cid}: mismatched xTB geometry')
        if prior.ordering_signature(initial,n)!=prior.ordering_signature(mol):
            raise ValueError(f'{cid}: molecular ordering mismatch')
        charges = np.column_stack((np.asarray((work/'charges').read_text().split(),dtype=float),
                                   dft_readout(folder/'dft_unique_substrates_fast'/cid,geometry)))[:n]
        center, handle = int(row.center_carbon_index_0b),int(row.handle_atom_index_0b)
        for atom, prefix in ((center,'center_carbon'),(handle,'handle_atom')):
            if not np.allclose(charges[atom], [xtb.loc[cid,prefix+'_q'], dft.loc[cid,prefix+'_mulliken_q']], atol=.001,rtol=0):
                raise ValueError(f'{cid}: cached anchor-charge mismatch')
        shells = prior.neighbors(mol,center)[1:]
        real = compose(charges,center,handle,shells)
        # The same within-molecule derangement moves both methods' charges together.
        perm = rng.permutation(n)
        lookup = np.empty(n,dtype=int)
        lookup[perm] = np.roll(perm,1)
        shuffled = compose(charges[lookup],center,handle,shells)
        descriptors[cid] = np.r_[real,shuffled]
    return descriptors


def model_set():
    return {'ridge':Ridge(alpha=10),
            'xgboost':XGBRegressor(n_estimators=120,max_depth=3,learning_rate=.05,tree_method='hist',
                                   min_child_weight=4,subsample=.85,colsample_bytree=.8,random_state=611,n_jobs=3)}


def evaluate(name):
    descriptors = atom_features(name)
    frame, blocks, cond, numeric, _ = make_features(name)
    matrices = [np.asarray([descriptors[cid] for cid in frame[f'{role}_component_id']]) for role in ('boryl','leaving')]
    info = {'structure':[], 'center':[0,1], 'handle':[2,3], 'center_handle':list(range(4)),
            'center_handle_shell1':list(range(8)), 'center_handle_shell2':[*range(4),*range(8,12)],
            'center_handle_all':list(range(12)), 'permuted_center_handle':list(range(12,16)),
            'permuted_all':list(range(12,24))}
    truth = frame.yield_pct.to_numpy()
    folds, heldout = [],[]
    with threadpool_limits(limits=3):
        for task,fold,train,test in splits(name,frame):
            xtr,xte = build_x(blocks,cond,numeric,train,test,'F1_cheap')
            parts = []
            for matrix in matrices:
                transform = MinMaxScaler().fit(matrix[train])
                parts.append((transform.transform(matrix[train]),transform.transform(matrix[test])))
            role = next((r for r in ('boryl','leaving') if task.endswith('_'+r)),None)
            for model_name,model in model_set().items():
                errors = {}
                for arm, indices in info.items():
                    tr = np.column_stack([xtr, *(a[:,indices] for a,_ in parts)])
                    te = np.column_stack([xte, *(b[:,indices] for _,b in parts)])
                    prediction = model.fit(tr,truth[train]).predict(te).clip(0,100)
                    errors[arm] = np.abs(prediction-truth[test])
                folds.append(dict(dataset=name,split=task,fold=fold,model=model_name,n=len(test),
                                  **{arm:float(np.mean(err)) for arm,err in errors.items()}))
                if role:
                    labels = frame[f'{role}_component_id'].iloc[test].to_numpy()
                    for cid in sorted(set(labels)):
                        heldout.append(dict(dataset=name,split=task,model=model_name,component=cid,n=int(np.sum(labels==cid)),
                                            **{arm:float(np.mean(err[labels==cid])) for arm,err in errors.items()}))
            print(name,task,fold,flush=True)
    return folds, heldout, tuple(info)


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    folds,heldout = [],[]
    for name in DATASETS:
        f,h,arms = evaluate(name)
        folds.extend(f); heldout.extend(h)
    write_csv('atom_ablation_folds.csv',folds)
    write_csv('atom_ablation_heldout_components.csv',heldout)
    summary = []
    for dataset,split,model in sorted({(r['dataset'],r['split'],r['model']) for r in folds}):
        rows = [r for r in folds if (r['dataset'],r['split'],r['model'])==(dataset,split,model)]
        summary.append(dict(dataset=dataset,split=split,model=model,folds=len(rows),
                            **{a:float(np.mean([r[a] for r in rows])) for a in arms}))
    write_csv('atom_ablation_summary.csv',summary)
    grouped = defaultdict(list)
    for r in heldout:
        grouped[r['dataset'],r['split'],r['model']].append(r)
    intervals = []
    for (dataset,split,model), rows in sorted(grouped.items()):
        for left,right in [('center_handle','structure'),('center_handle','permuted_center_handle'),
                           ('center_handle_all','center_handle'),('center_handle_all','permuted_all')]:
            delta = np.array([r[left]-r[right] for r in rows])
            draws = np.random.default_rng(61107).integers(0,len(delta),size=(2000,len(delta)))
            lo,hi = np.quantile(delta[draws].mean(1),[.025,.975])
            intervals.append(dict(dataset=dataset,split=split,model=model,comparison=f'{left} minus {right}',
                                  components=len(delta),delta=float(delta.mean()),interval_lo=lo,interval_hi=hi))
    write_csv('atom_ablation_group_intervals.csv',intervals)


if __name__=='__main__':
    main()
