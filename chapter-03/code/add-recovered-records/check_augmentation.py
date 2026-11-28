"""Check whether structurally restored records help on fixed same-source yield tests."""
import json
import math
import sys
from collections import defaultdict

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from validate_recovery import HERE, dump, rec, write_csv

FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512, includeChirality=True)
LOCAL = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=128, includeChirality=True)
COND = ('Reagent','CatalystSMILES','SolventSMILES')


def scaffold(mol):
    core = MurckoScaffold.GetScaffoldForMol(mol)
    return rec.prior.canonical(core) if core.GetNumAtoms() else 'acyclic:'+rec.prior.canonical(mol)


def role_feature(mol, center, handle):
    atom_map = []
    frags = Chem.GetMolFrags(mol, asMols=True, fragsMolAtomMapping=atom_map)
    index = next(i for i, indices in enumerate(atom_map) if center in indices and handle in indices)
    frag = frags[index]
    local = atom_map[index].index(center)
    handle_atom = mol.GetAtomWithIdx(handle)
    descriptor = np.concatenate((FP.GetFingerprintAsNumPy(frag), LOCAL.GetFingerprintAsNumPy(frag, fromAtoms=[local]),
                                 np.array([handle_atom.GetAtomicNum(),handle_atom.GetDegree(),handle_atom.GetFormalCharge()],dtype=float)))
    return descriptor, scaffold(frag), rec.prior.canonical(frag), handle_atom.GetDegree()==4


def feature_entry(entry, pool, known=None):
    source = entry['source_row']
    try:
        value = float(source['Yield (numerical)'])
    except (TypeError, ValueError, KeyError):
        return None
    if not 0<=value<=100:
        return None
    checked = known or rec.inspect({**entry,'cohort':'base'})
    if checked['status']!='verified_single':
        return None
    mol,_ = rec.parse_side(entry['reaction'].split('>')[0], 'reactant')
    site = json.loads(checked['center_sites_json'])[0][0]
    b, bg, bm, tetravalent = role_feature(mol,*site[:2])
    l, _, lm, _ = role_feature(mol,*site[2:])
    try:
        temp = float(source['Temperature'])
        if not math.isfinite(temp):
            temp = np.nan
    except (ValueError, TypeError, KeyError):
        temp = np.nan
    return dict(index=entry['index'], pool=pool, boryl_group=bg, reactant_pair=f'{bm}||{lm}',
                tetravalent=tetravalent, fp=np.concatenate((b,l)), temp=temp,
                conditions=[str(source.get(c) or '<missing>').strip() for c in COND], y=value)


def build_features(inverse_gate=False):
    source = json.loads(rec.SOURCE.read_text(encoding='utf-8'))
    old = {int(r['index']):r for r in rec.prior.read_csv(rec.BENCH/'split_assignments.csv')}
    old_pass = {int(r['index']) for r in rec.prior.read_csv(rec.BENCH/'parent_test_predictions.csv') if r['strict_success']=='True'}
    recovered = {int(r['index']):r for r in rec.prior.read_csv(rec.HERE/'recovery_audit.csv')
                 if r['status']=='verified_single' and r['cohort']=='upstream_73'}
    if inverse_gate:
        accepted = {int(r['index']) for r in rec.prior.read_csv(HERE/'inverse_recovery_ledger.csv') if r['gate']=='admit_single'}
        recovered = {index:row for index,row in recovered.items() if index in accepted}
    rows = []
    for entry in source['records']:
        split = old.get(entry['index'],{}).get('split')
        if split=='train' or (split=='test' and entry['index'] in old_pass):
            feature = feature_entry(entry, split)
            if feature:
                rows.append(feature)
    for entry in source['failures']:
        r = recovered.get(entry['index'])
        if r:
            feature = feature_entry(entry,'recovered',r)
            if feature:
                rows.append(feature)
    return rows


def encode(rows, train):
    cond = np.asarray([r['conditions'] for r in rows])
    enc = OneHotEncoder(handle_unknown='ignore',dtype=np.float32).fit(cond[train])
    temp = np.asarray([r['temp'] for r in rows])
    missing = ~np.isfinite(temp)
    temp = np.where(missing, np.nanmedian(temp[train]), temp)
    numeric = np.column_stack((temp,missing))
    numeric = (numeric-numeric[train].mean(0))/np.maximum(numeric[train].std(0),1e-3)
    fp = np.asarray([r['fp'] for r in rows],dtype=np.float32)
    # The full descriptor vocabulary is retained so restored molecules may introduce new bits.
    # Dense scalars at the end of each role use a fixed physical-scale normalization.
    fp[:,[640,643+640]] /= 53.
    return hstack((enc.transform(cond),csr_matrix(numeric,dtype=np.float32),csr_matrix(fp)),format='csr')


def models():
    return {'ridge':Ridge(alpha=10,solver='lsqr'),
            'xgboost':XGBRegressor(n_estimators=180,max_depth=4,learning_rate=.05,tree_method='hist',
                                   min_child_weight=4,subsample=.85,colsample_bytree=.75,random_state=611,n_jobs=3)}


def cross_groups(rows, train, test, recovered, strict):
    pairs = {rows[i]['reactant_pair'] for i in test}
    groups = {rows[i]['boryl_group'] for i in test}
    train = [i for i in train if rows[i]['reactant_pair'] not in pairs]
    ordinary_pairs = {rows[i]['reactant_pair'] for i in train}
    # Keep restored rows from historical held-out structures out of any training fold.
    recovered = [i for i in recovered if rows[i]['reactant_pair'] not in pairs | ordinary_pairs
                 and (not strict or rows[i]['boryl_group'] not in groups)]
    if strict:
        assert not (groups & {rows[i]['boryl_group'] for i in train})
    return np.asarray(train,dtype=int), np.asarray(recovered,dtype=int)


def summarize(predictions):
    output = []
    keys = sorted({(x['split'],x['model']) for x in predictions})
    for task, model in keys:
        for subset in ('all','four_coordinate_boryl'):
            part = [r for r in predictions if r['split']==task and r['model']==model and (subset=='all' or r['tetravalent'])]
            if not part:
                continue
            delta = np.asarray([r['e_full_plus_recovered']-r['e_full'] for r in part])
            grouped = defaultdict(list)
            for r,d in zip(part,delta):
                grouped[r['boryl_group']].append(d)
            sums = np.asarray([sum(a) for a in grouped.values()]); counts = np.asarray([len(a) for a in grouped.values()])
            sample = np.random.default_rng(611).integers(0,len(sums),size=(1500,len(sums)))
            ci = np.quantile(sums[sample].sum(1)/counts[sample].sum(1),[.025,.975])
            output.append(dict(split=task, model=model, subset=subset,n=len(part),boryl_groups=len(sums),
                               **{arm:float(np.mean([r[f'e_{arm}'] for r in part])) for arm in ('full','full_plus_recovered','core','core_plus_recovered')},
                               delta=float(delta.mean()),delta95lo=ci[0],delta95hi=ci[1]))
    return output


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    inverse_gate = '--inverse-gate' in sys.argv[1:]
    prefix = 'gated_' if inverse_gate else ''
    rows = build_features(inverse_gate)
    target = np.asarray([r['y'] for r in rows])
    train,test,recovered = [np.asarray([i for i,r in enumerate(rows) if r['pool']==k]) for k in ('train','test','recovered')]
    old_test_pairs = {rows[i]['reactant_pair'] for i in test}
    ordinary = np.concatenate((train,test))
    groups = [rows[i]['boryl_group'] for i in ordinary]
    folds = [('historical',0,train,test,False)]
    folds.extend(('group_boryl',i,ordinary[tr],ordinary[te],True)
                 for i,(tr,te) in enumerate(GroupKFold(5).split(ordinary,groups=groups)))
    output, split_info = [],[]
    for task,fold, tr, te, strict in folds:
        tr, restored = cross_groups(rows,tr,te,recovered,strict)
        assert len(tr)>0 and len(te)>0 and len(restored)>0
        core = np.random.default_rng(611+fold).permutation(tr)[len(restored):]
        assert len(core)+len(restored)==len(tr)
        x = encode(rows,tr)
        arms = {'full':tr,'full_plus_recovered':np.r_[tr,restored],'core':core,'core_plus_recovered':np.r_[core,restored]}
        split_info.append(dict(split=task,fold=fold,ordinary_train=len(tr),test=len(te),restored_train=len(restored),
                               test_boryl_groups=len({rows[i]['boryl_group'] for i in te}),
                               test_reactant_pair_overlap=0, restoration_ids=[rows[i]['index'] for i in restored]))
        print(task,fold,len(tr),len(te),len(restored),flush=True)
        for name,model in models().items():
            errors = {arm:np.abs(model.fit(x[ids],target[ids]).predict(x[te]).clip(0,100)-target[te]) for arm,ids in arms.items()}
            for j,i in enumerate(te):
                output.append(dict(split=task,fold=fold,model=name,index=rows[i]['index'],boryl_group=rows[i]['boryl_group'],
                                   tetravalent=bool(rows[i]['tetravalent']),target=target[i],**{f'e_{arm}':e[j] for arm,e in errors.items()}))
    result = summarize(output)
    write_csv(prefix+'augmentation_predictions.csv',output)
    write_csv(prefix+'augmentation_summary.csv',result)
    dump(prefix+'augmentation_splits.json',dict(raw_feature_ready=dict(train=len(train),test=len(test),recovered=len(recovered),
         recovered_pair_overlaps_historical_test=sum(rows[i]['reactant_pair'] in old_test_pairs for i in recovered)),folds=split_info))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
