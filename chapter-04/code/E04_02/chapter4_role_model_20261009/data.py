from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).absolute().parent
WORKSPACE = ROOT.parent
SOURCE = WORKSPACE / 'reaction-center-platform/experiments/suzuki_feature_validation'
GEOMETRY = WORKSPACE / 'suzuki_external_structure_validation_20261004/03_xtb_enrichment/xtb_3d_bond_invariant_features.csv'
GEOMETRY6 = ['geom_center_vbur_scaffold_3p5_pct', 'geom_center_handle_neighbor_angle_mean_deg',
             'geom_center_handle_neighbor_angle_std_deg', 'geom_center_pyramidalization_angstrom',
             'geom_axis_scaffold_radial_extent_vdw_angstrom', 'geom_global_asphericity_normalized']
GEOMETRY_ALL = [
    'geom_reactive_bond_length_angstrom','geom_center_handle_neighbor_angle_mean_deg',
    'geom_center_handle_neighbor_angle_std_deg','geom_center_handle_neighbor_angle_min_deg',
    'geom_center_handle_neighbor_angle_max_deg','geom_center_angle_mean_abs_deviation_from_120_deg',
    'geom_center_pyramidalization_angstrom','geom_center_vbur_scaffold_3p5_pct',
    'geom_axis_scaffold_radial_extent_vdw_angstrom','geom_axis_scaffold_radial_rms_angstrom',
    'geom_axis_scaffold_forward_extent_angstrom','geom_axis_scaffold_backward_extent_angstrom',
    'geom_global_radius_gyration_angstrom','geom_global_asphericity_normalized',
    'geom_global_max_heavy_atom_extent_angstrom']
XTB_ELECTRONIC = [
    'xtb_reactive_bond_wbo_reparsed','xtb_center_total_wbo','xtb_handle_total_wbo',
    'xtb_reactive_wbo_fraction_of_center','xtb_quadrupole_anisotropy',
    'center_fukui_plus','center_fukui_minus','center_fukui_zero','center_dual_descriptor',
    'handle_fukui_plus','handle_fukui_minus','handle_fukui_zero','handle_dual_descriptor']
CONDITIONS = ['Ligand_Short_Hand', 'Reagent_1_Short_Hand', 'Solvent_Normalized']

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_dataset():
    raw_path = SOURCE / 'results/categorical_baselines/suzuki_hte_5760_normalized.csv'
    mapping_path = SOURCE / 'results/substrate_component_mapping.csv'
    raw = pd.read_csv(raw_path).fillna('<BLANK>')
    mapping = pd.read_csv(mapping_path)
    ids = sorted(mapping.component_id.astype(str))
    id_index = {x: i for i, x in enumerate(ids)}
    lookup = {(r.category_column, str(r.category).strip()): r for r in mapping.itertuples()}
    b, l = [], []
    for row in raw.to_dict('records'):
        pieces = [lookup[(k, str(row[k]).strip())] for k in ['Reactant_1_Short_Hand', 'Reactant_2_Name']]
        b.append(id_index[next(x.component_id for x in pieces if x.handle_type == 'boryl')])
        l.append(id_index[next(x.component_id for x in pieces if x.handle_type == 'leaving_group')])
    pair_keys=sorted(set(zip(b,l)))
    pair_lookup={key:i for i,key in enumerate(pair_keys)}
    pair_id=np.array([pair_lookup[(bi,li)] for bi,li in zip(b,l)],dtype=np.int64)
    conditions = raw[CONDITIONS].astype(str).apply(lambda col: col.str.strip())
    keys = list(map(tuple, conditions.to_numpy()))
    cond_keys = sorted(set(keys))
    cond_lookup = {k:i for i,k in enumerate(cond_keys)}
    c = np.array([cond_lookup[k] for k in keys], dtype=np.int64)
    fp = np.zeros((len(ids), 2048), dtype=np.float32)
    center_fp = np.zeros_like(fp)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
    ligand_generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=False)
    for row in mapping.itertuples():
        mol = Chem.MolFromSmiles(row.molecule_smiles)
        if mol is None:
            raise ValueError(row.component_id)
        DataStructs.ConvertToNumpyArray(generator.GetFingerprint(mol), fp[id_index[row.component_id]])
        center_atom = int(row.center_carbon_index_0b)
        if center_atom < 0 or center_atom >= mol.GetNumAtoms() or mol.GetAtomWithIdx(center_atom).GetSymbol() != 'C':
            raise ValueError(f'Invalid reactive center for {row.component_id}: {center_atom}')
        DataStructs.ConvertToNumpyArray(generator.GetFingerprint(mol, fromAtoms=[center_atom]),
                                        center_fp[id_index[row.component_id]])
    # Recover ligand molecular structure from the benchmark's reaction SMILES.
    # Ligand categories in the normalized table are names; their graph is a
    # deterministic, label-free representation already present in the reactants.
    reaction_path = SOURCE / 'data/random_split_0.tsv'
    reaction_frame = pd.read_csv(reaction_path, sep='\t', index_col=0)
    reaction_by_index = reaction_frame['rxn'].to_dict()
    ligand_labels = sorted(set(str(x).strip() for x in raw['Ligand_Short_Hand']))
    ligand_fp_by_label = {label:np.zeros(1024,dtype=np.float32) for label in ligand_labels}
    seen_ligands = set()
    for row in raw.to_dict('records'):
        label = str(row['Ligand_Short_Hand']).strip()
        if label in seen_ligands:
            continue
        seen_ligands.add(label)
        if label == '<BLANK>':
            continue
        rxn = reaction_by_index[int(row['original_index'])]
        reactants = rxn.split('>>',1)[0].split('.')
        ligand_mols=[]
        for smiles in reactants:
            mol=Chem.MolFromSmiles(smiles)
            if mol is None or any(a.GetSymbol()=='Pd' for a in mol.GetAtoms()):
                continue
            if (any(a.GetSymbol()=='P' for a in mol.GetAtoms())
                    and any(a.GetSymbol()=='C' for a in mol.GetAtoms())):
                ligand_mols.append(mol)
        if not ligand_mols:
            raise ValueError(f'No phosphorus-containing ligand graph found for {label!r}')
        for mol in ligand_mols:
            bits=generator_ligand_bits(ligand_generator,mol)
            ligand_fp_by_label[label] = np.maximum(ligand_fp_by_label[label],bits)
    condition_ligand_fp = np.stack([ligand_fp_by_label[k[0]] for k in cond_keys])
    # Molecular fingerprint channel for the complete non-substrate reactant set
    # (ligand, base, solvent, catalyst/additives when present), grouped by the
    # measured ligand/base/solvent condition rather than by individual row.
    condition_reactant_fp=np.zeros((len(cond_keys),2048),dtype=np.float32)
    condition_reactant_counts=np.zeros(len(cond_keys),dtype=np.int64)
    substrate_smiles={}
    for component_id in ids:
        mol=Chem.MolFromSmiles(mapping.loc[mapping.component_id.astype(str)==component_id,
                                           'molecule_smiles'].iloc[0])
        substrate_smiles[component_id]=Chem.MolToSmiles(mol,isomericSmiles=True)
    reagent_fp_cache={}
    for i,rxn in enumerate(reaction_by_index[int(x)] for x in raw.original_index):
        reactant_smiles=[s for s in rxn.split('>>',1)[0].split('.') if s]
        substrate_pair={substrate_smiles[ids[b[i]]],substrate_smiles[ids[l[i]]]}
        bits=np.zeros(2048,dtype=np.float32)
        for smiles in reactant_smiles:
            mol=Chem.MolFromSmiles(smiles)
            if mol is None: raise ValueError(f'Invalid reagent graph in reaction: {smiles}')
            canonical=Chem.MolToSmiles(mol,isomericSmiles=True)
            if canonical in substrate_pair:continue
            if canonical not in reagent_fp_cache:
                DataStructs.ConvertToNumpyArray(generator.GetFingerprint(mol),bits_cache:=np.zeros(2048,dtype=np.float32))
                reagent_fp_cache[canonical]=bits_cache
            bits=np.maximum(bits,reagent_fp_cache[canonical])
        cond_id=c[i]
        condition_reactant_fp[cond_id]+=bits
        condition_reactant_counts[cond_id]+=1
    if not np.all(condition_reactant_counts==15):
        raise ValueError('Expected all 15 substrate-pair rows under each reaction condition')
    condition_reactant_fp=(condition_reactant_fp>=7.5).astype(np.float32)
    q = pd.read_csv(GEOMETRY).set_index('component_id').loc[ids, GEOMETRY6].to_numpy(dtype=np.float32)
    assert np.isfinite(q).all()
    geom_frame=pd.read_csv(GEOMETRY).set_index('component_id').loc[ids]
    fukui_path=WORKSPACE/'suzuki_external_structure_validation_20261004/03_xtb_enrichment/xtb_fukui_component_features.csv'
    fukui_frame=pd.read_csv(fukui_path).set_index('component_id').loc[ids]
    q_geometry_full=geom_frame[GEOMETRY_ALL].to_numpy(dtype=np.float32)
    q_xtb_full=np.concatenate([q_geometry_full,
        geom_frame[XTB_ELECTRONIC[:5]].to_numpy(dtype=np.float32),
        fukui_frame[XTB_ELECTRONIC[5:]].to_numpy(dtype=np.float32)],axis=1)
    assert np.isfinite(q_xtb_full).all() and q_xtb_full.shape==(11,28)
    y = raw.yield_pct.to_numpy(dtype=np.float32) / 100.
    data = dict(b=np.array(b), l=np.array(l), pair=pair_id, pair_keys=pair_keys,
                c=c, y=y, fp=fp, center_fp=center_fp,
                condition_ligand_fp=condition_ligand_fp,
                condition_reactant_fp=condition_reactant_fp,q=q,
                q_geometry_full=q_geometry_full,q_xtb_full=q_xtb_full,
                cond=np.array(cond_keys), ids=ids, original_index=raw.original_index.to_numpy())
    assert len(y)==5760 and len(cond_keys)==384
    assert len(set(zip(b,l)))==15 and len(set(zip(b,l,c)))==5760
    data['source_hashes'] = {str(p.relative_to(WORKSPACE)):sha256(p) for p in [raw_path,mapping_path,GEOMETRY,fukui_path,reaction_path]}
    return data

def official_split(data, number):
    path = SOURCE / f'data/random_split_{number}.tsv'
    frame = pd.read_csv(path, sep='\t', index_col=0)
    idx = frame.index.to_numpy(dtype=np.int64)
    assert len(set(idx))==5760
    assert np.allclose(data['y'][idx], frame.y.to_numpy(), atol=1e-7)
    return idx[:4032], idx[4032:]

def cold_splits(data, allowed=None, role=None):
    allowed = np.arange(len(data['y'])) if allowed is None else np.asarray(allowed)
    result = []
    for r,other in [('b','l'),('l','b')]:
        if role and r!=role: continue
        for held in sorted(set(data[r][allowed])):
            test = allowed[data[r][allowed]==held]
            train = allowed[data[r][allowed]!=held]
            if set(data[other][test]).issubset(set(data[other][train])):
                result.append((r, data['ids'][held], train, test))
    return result

def generator_ligand_bits(generator,mol):
    bits=np.zeros(generator.GetOptions().fpSize,dtype=np.float32)
    DataStructs.ConvertToNumpyArray(generator.GetFingerprint(mol),bits)
    return bits

def preprocessing(data, train, feature='geometry', pair_conditions=False, condition_fp=False):
    train = np.asarray(train)
    ub,ul = np.unique(data['b'][train]),np.unique(data['l'][train])
    masks = [(data['fp'][u].max(0)!=data['fp'][u].min(0)) for u in [ub,ul]]
    masks = [m if m.any() else (data['fp'][u].max(0)>0) for m,u in zip(masks,[ub,ul])]
    center_masks = [(data['center_fp'][u].max(0)!=data['center_fp'][u].min(0)) for u in [ub,ul]]
    center_masks = [m if m.any() else (data['center_fp'][u].max(0)>0) for m,u in zip(center_masks,[ub,ul])]
    if feature=='geometry_full': quantum=data['q_geometry_full'].copy()
    elif feature=='xtb_full': quantum=data['q_xtb_full'].copy()
    else: quantum = data['q'].copy()
    if feature=='none': quantum[:] = 0
    elif feature=='random': quantum=np.random.default_rng(1729).normal(size=quantum.shape).astype(np.float32)
    qs=[]
    stats=[]
    for u in [ub,ul]:
        mean,std = quantum[u].mean(0),quantum[u].std(0)
        std = np.where(std>1e-7,std,1.)
        qs.append(np.clip((quantum-mean)/std,-4,4).astype(np.float32))
        stats.append(dict(mean=mean.tolist(),std=std.tolist()))
    cats = data['cond']
    if pair_conditions:
        pairs = np.array([[f'{x[0]}|{x[1]}',f'{x[0]}|{x[2]}',f'{x[1]}|{x[2]}'] for x in cats])
        cats = np.concatenate([cats,pairs],axis=1)
    enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False,dtype=np.float32)
    enc.fit(cats[np.unique(data['c'][train])])
    condition_features=enc.transform(cats)
    condition_fp_mask=[]
    if condition_fp:
        observed=np.unique(data['c'][train])
        if condition_fp=='reactants':block=data['condition_reactant_fp']
        elif condition_fp=='both':block=np.concatenate([data['condition_ligand_fp'],
                                                         data['condition_reactant_fp']],axis=1)
        else:block=data['condition_ligand_fp']
        mask=(block[observed].max(0)!=block[observed].min(0))
        if not mask.any(): mask=block[observed].max(0)>0
        condition_fp_mask=np.flatnonzero(mask).tolist()
        condition_features=np.concatenate([condition_features,block[:,mask]],axis=1)
    return dict(fb=data['fp'][:,masks[0]],fl=data['fp'][:,masks[1]],
                fcb=data['center_fp'][:,center_masks[0]],fcl=data['center_fp'][:,center_masks[1]],
                qb=qs[0],ql=qs[1],n_q_features=qs[0].shape[1],
                cond=condition_features,stats=stats,categories=[x.tolist() for x in enc.categories_],
                fp_masks=[np.flatnonzero(m).tolist() for m in masks],
                center_fp_masks=[np.flatnonzero(m).tolist() for m in center_masks],
                condition_fp_mask=condition_fp_mask,n_pairs=len(data['pair_keys']),
                n_conditions=len(data['cond']),
                fit_rows=train.tolist())

def group_arrays(data, indices, role):
    # Compare variation in role, holding the other role and conditions fixed.
    other='l' if role=='b' else 'b'
    keys=list(zip(data[other][indices],data['c'][indices]))
    unique=sorted(set(keys)); mapping={x:i for i,x in enumerate(unique)}
    return np.array([mapping[x] for x in keys],dtype=np.int64)

def metrics(y,p):
    y=np.asarray(y)*100;p=np.clip(np.asarray(p)*100,0,100)
    e=y-p
    return dict(mae=float(np.abs(e).mean()),rmse=float(np.sqrt((e**2).mean())),
                r2=float(1-(e**2).sum()/((y-y.mean())**2).sum()))
