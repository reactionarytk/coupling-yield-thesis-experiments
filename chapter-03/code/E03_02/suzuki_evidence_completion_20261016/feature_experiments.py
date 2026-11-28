from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors, rdFingerprintGenerator
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
SOURCE=ROOT/'reaction-center-platform/experiments/suzuki_feature_validation'
ANGELLO=ROOT/'suzuki_template_aligned_validation_20261011/results/angello_external'
SEED=20261003
COMMON_X=['global_homo_energy_ev','global_lumo_energy_ev','global_hl_gap_ev','global_dipole_full_tot','center_carbon_q','handle_atom_q']
COMMON_D=['global_homo_energy_ev','global_lumo_energy_ev','global_hl_gap_ev','global_dipole_total_debye','center_carbon_mulliken_q','handle_atom_mulliken_q']
LOCAL_X=['center_carbon_q','handle_atom_q','center_carbon_alpha0','handle_atom_alpha0','local_reactive_bond_wbo','local_reactive_bond_length_angstrom']
LOCAL_D=['center_carbon_mulliken_q','handle_atom_mulliken_q','center_carbon_loewdin_q','handle_atom_loewdin_q','center_carbon_BVA','handle_atom_BVA']
ARMS=['F0_morgan','F1_cheap','F2_xTB','F3_DFT','F4_joint','S_xTB_local','S_DFT_local','F5_random11','F5_random23','F5_random37','F6_permuted_xTB','F6_permuted_DFT']
RDLogger.DisableLog('rdApp.warning')

def score(y,p):
    return dict(mae=float(mean_absolute_error(y,p)),rmse=float(np.sqrt(mean_squared_error(y,p))),r2=float(r2_score(y,p)))

def tables(name):
    if name=='perera':
        out=SOURCE/'results'; df=pd.read_csv(out/'categorical_baselines/suzuki_hte_5760_normalized.csv'); mapping=pd.read_csv(out/'substrate_component_mapping.csv')
        lookup={(r.category_column,str(r.category).strip()):r for r in mapping.itertuples()}
        for role,ht in [('boryl','boryl'),('leaving','leaving_group')]:
            df[f'{role}_component_id']=[next(lookup[(c,str(row[c]).strip())].component_id for c in ['Reactant_1_Short_Hand','Reactant_2_Name'] if lookup[(c,str(row[c]).strip())].handle_type==ht) for row in df.to_dict('records')]
        cat=['Ligand_Short_Hand','Reagent_1_Short_Hand','Solvent_Normalized']; numeric=[]
    elif name=='angello':
        out=ANGELLO; df=pd.read_csv(out/'dataset_with_pair_ids.csv'); mapping=pd.read_csv(out/'substrate_component_mapping.csv')
        for role in ('boryl','leaving'):
            idx=mapping[mapping.source_role==role].set_index('molecule_smiles').component_id
            df[f'{role}_component_id']=df[f'{role}_smiles_canonical'].map(idx)
        df['yield_pct']=df['yield'];cat=['solvent','base','ligand','palladium source'];numeric=['temperature']
    elif name=='aircp':
        out=HERE/'aircp'; df=pd.read_csv(out/'dataset.csv'); mapping=pd.read_csv(out/'substrate_component_mapping.csv')
        cat=['reagent_1_smiles','catalyst_smiles','solvent_1_smiles','solvent_2_smiles','additives_smiles_merged','contains_water']
        numeric=['temperature_deg_c','time_h','startingmat_1_eq','startingmat_2_eq','reagent_1_eq','catalyst_eq','solvent_1_fraction']
    else: raise ValueError(name)
    if any(df[f'{r}_component_id'].isna().any() for r in ('boryl','leaving')): raise ValueError('Missing role assignments')
    if name=='perera':
        crosswalk=pd.read_csv(ROOT/'suzuki_template_aligned_validation_20261011/results/template_derived_atom_indices.csv').set_index('component_id')
        for index,row in mapping.iterrows():
            source=crosswalk.loc[row.component_id]
            for oldcol,newcol in [('center_carbon_index_0b','template_center_index_0b'),('handle_atom_index_0b','template_handle_index_0b')]:
                if int(row[oldcol])!=int(source[newcol]):raise RuntimeError('Cached QM atom positions disagree with Chapter 2 template crosswalk')
                mapping.loc[index,oldcol]=int(source[newcol])
            mapping.loc[index,'index_source']=source.index_source
    df=df.reset_index(drop=True);df['row_id']=np.arange(len(df))
    if 'original_index' not in df:df['original_index']=df.row_id
    df['pair_key']=df.boryl_component_id.astype(str)+'||'+df.leaving_component_id.astype(str)
    return df,mapping,pd.read_csv(out/'xtb_unique_substrate_features.csv').set_index('component_id'),pd.read_csv(out/'dft_unique_substrate_features.csv').set_index('component_id'),cat,numeric

def make_features(name):
    df,mapping,xtb,dft,cat,num=tables(name)
    morgan=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
    localfp=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=256,includeChirality=False)
    fps={};cheap={};descriptor_names=['MolWt','MolLogP','TPSA','HBD','HBA','RotatableBonds','RingCount','FractionCSP3','FormalCharge','HeavyAtoms','center_degree','center_aromatic','center_ring','handle_Z']
    for r in mapping.itertuples():
        m=Chem.MolFromSmiles(r.molecule_smiles); ci=int(r.center_carbon_index_0b); hi=int(r.handle_atom_index_0b)
        if m.GetAtomWithIdx(ci).GetSymbol()!='C' or m.GetBondBetweenAtoms(ci,hi) is None:raise ValueError('Bad template atom interface')
        f=np.zeros(2048,dtype=np.float32);DataStructs.ConvertToNumpyArray(morgan.GetFingerprint(m),f);fps[r.component_id]=f
        lf=np.zeros(256,dtype=np.float32);DataStructs.ConvertToNumpyArray(localfp.GetFingerprint(m,fromAtoms=[ci]),lf)
        a=m.GetAtomWithIdx(ci)
        props=[Descriptors.MolWt(m),Descriptors.MolLogP(m),rdMolDescriptors.CalcTPSA(m),rdMolDescriptors.CalcNumHBD(m),rdMolDescriptors.CalcNumHBA(m),rdMolDescriptors.CalcNumRotatableBonds(m),rdMolDescriptors.CalcNumRings(m),rdMolDescriptors.CalcFractionCSP3(m),Chem.GetFormalCharge(m),m.GetNumHeavyAtoms(),a.GetDegree(),a.GetIsAromatic(),a.IsInRing(),m.GetAtomWithIdx(hi).GetAtomicNum()]
        cheap[r.component_id]=np.r_[lf,np.asarray(props,dtype=np.float32)]
    blocks={};blocks['fp']=np.hstack([np.vstack([fps[i] for i in df[f'{r}_component_id']]) for r in ('boryl','leaving')])
    blocks['cheap']=np.hstack([np.vstack([cheap[i] for i in df[f'{r}_component_id']]) for r in ('boryl','leaving')])
    for key,tab,cols in [('x',xtb,COMMON_X),('d',dft,COMMON_D),('xl',xtb,LOCAL_X),('dl',dft,LOCAL_D)]:
        blocks[key]=np.hstack([tab.loc[df[f'{r}_component_id'],cols].to_numpy(float) for r in ('boryl','leaving')]).astype(np.float32)
        if not np.isfinite(blocks[key]).all():raise ValueError(f'Non-finite quantum block {key}')
    for seed in (11,23,37):
        codes={}
        # Independent role RNGs avoid any accidental cross-role code alignment.
        for j,role in enumerate(('boryl','leaving')):
            ids=sorted(df[f'{role}_component_id'].unique());rng=np.random.default_rng(20261016+seed+j*1000)
            codes.update({i:v for i,v in zip(ids,rng.normal(size=(len(ids),6)))})
        blocks[f'r{seed}']=np.hstack([np.vstack([codes[i] for i in df[f'{r}_component_id']]) for r in ('boryl','leaving')]).astype(np.float32)
    for key,table,columns in [('px',xtb,COMMON_X),('pd',dft,COMMON_D)]:
        parts=[]
        for j,role in enumerate(('boryl','leaving')):
            ids=sorted(df[f'{role}_component_id'].unique())
            rng=np.random.default_rng(20261016+11+j*1000);order=rng.permutation(len(ids))
            # A cycle is a derangement: no molecule keeps its own entire vector.
            replacement={ids[order[k]]:ids[order[(k+1)%len(ids)]] for k in range(len(ids))}
            parts.append(table.loc[[replacement[i] for i in df[f'{role}_component_id']],columns].to_numpy(float))
        blocks[key]=np.hstack(parts).astype(np.float32)
    c=df[cat].fillna('<MISSING>').astype(str)
    z=df[num].apply(pd.to_numeric,errors='coerce').to_numpy(float) if num else np.zeros((len(df),0))
    audit=dict(dataset=name,n_rows=len(df),n_pairs=df.pair_key.nunique(),unique_role_counts={r:df[f'{r}_component_id'].nunique() for r in ('boryl','leaving')},condition_categories={col:int(c[col].nunique()) for col in cat},condition_numeric=num,cheap_per_role=dict(center_fingerprint=256,scalar_names=descriptor_names),quantum_definitions=dict(xTB=COMMON_X,DFT=COMMON_D,xTB_local=LOCAL_X,DFT_local=LOCAL_D),target_range=[float(df.yield_pct.min()),float(df.yield_pct.max())])
    if name=='perera':audit['atom_provenance']='Chapter-2-derived template crosswalk (including separately flagged manual OTf draft); all 11 center/handle positions equal the reused QM positions'
    return df,blocks,c,z,audit

def splits(name,df):
    if name=='perera':
        pos={int(v):i for i,v in enumerate(df.original_index)}
        for fid in range(10):
            official=pd.read_csv(SOURCE/f'data/random_split_{fid}.tsv',sep='\t',index_col=0)
            idx=np.asarray([pos[int(v)] for v in official.index]); yield 'official70_30',str(fid),idx[:4032],idx[4032:]
        # Same scientific novelty questions as existing role-held-out runs, now with stronger controls.
        for role in ('boryl','leaving'):
            ids=df[f'{role}_component_id'].astype(str).to_numpy()
            for cid in sorted(set(ids)):
                tr=np.flatnonzero(ids!=cid);te=np.flatnonzero(ids==cid)
                if len(tr)<100 or len(te)<10:continue
                yield f'leave_{role}',cid,tr,te
    elif name=='angello':
        for role in ('boryl','leaving'):
            for fid,(tr,te) in enumerate(GroupKFold(5).split(df,groups=df[f'{role}_component_id'])):
                yield f'group5_{role}',str(fid),tr,te
        # Historical holdout reused for diagnostics only, never called fresh confirmation.
        tr=np.flatnonzero(df.round_id.astype(str).to_numpy()!='Test set');te=np.flatnonzero(df.round_id.astype(str).to_numpy()=='Test set')
        yield 'historical_official', '0',tr,te
    else:
        for role in ('boryl','leaving'):
            ids=df[f'{role}_component_id'].astype(str).to_numpy()
            for cid in sorted(set(ids)):
                yield f'leave_{role}',cid,np.flatnonzero(ids!=cid),np.flatnonzero(ids==cid)
        # Recorded benchmark only; source plate duplicates are not claimed independent.
        tr,te=train_test_split(np.arange(len(df)),test_size=.3,random_state=20261016)
        yield 'random70_30','0',tr,te

def build_x(blocks,c,z,tr,te,arm):
    enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False,dtype=np.float32)
    a=[enc.fit_transform(c.iloc[tr]),blocks['fp'][tr]]; b=[enc.transform(c.iloc[te]),blocks['fp'][te]]
    numeric_train=[];numeric_test=[]
    if z.shape[1]:numeric_train.append(z[tr]);numeric_test.append(z[te])
    keys=[] if arm=='F0_morgan' else ['cheap']
    extra={'F2_xTB':['x'],'F3_DFT':['d'],'F4_joint':['x','d'],'S_xTB_local':['xl'],'S_DFT_local':['dl'],'F5_random11':['r11'],'F5_random23':['r23'],'F5_random37':['r37'],'F6_permuted_xTB':['px'],'F6_permuted_DFT':['pd']}.get(arm,[])
    for key in keys+extra:numeric_train.append(blocks[key][tr]);numeric_test.append(blocks[key][te])
    if numeric_train:
        imp=SimpleImputer(strategy='median');scaler=MinMaxScaler()
        a.append(scaler.fit_transform(imp.fit_transform(np.hstack(numeric_train))).astype(np.float32));b.append(scaler.transform(imp.transform(np.hstack(numeric_test))).astype(np.float32))
    aa,bb=np.hstack(a),np.hstack(b)
    # Training-only removal of constants makes the sparse molecular problem
    # practical on CPU. Apply identically to every arm, never inspect test values.
    keep=np.ptp(aa,axis=0)>0
    return aa[:,keep],bb[:,keep]

def estimator(name):
    if name=='xgboost':return XGBRegressor(objective='reg:squarederror',n_estimators=300,max_depth=6,learning_rate=.05,subsample=.8,colsample_bytree=.8,reg_lambda=1.,tree_method='hist',n_jobs=4,random_state=SEED)
    return RandomForestRegressor(n_estimators=200,max_features=.7,min_samples_leaf=2,random_state=SEED,n_jobs=4)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',required=True,choices=['perera','angello','aircp']);ap.add_argument('--models',default='xgboost,random_forest');args=ap.parse_args()
    out=HERE/'feature_results_v2'/args.dataset;out.mkdir(parents=True,exist_ok=True)
    df,blocks,c,z,audit=make_features(args.dataset);y=df.yield_pct.to_numpy(float)
    audit['preprocessing']='OneHot train-only, Morgan unchanged, numeric median+MinMax train-only, remove training-constant columns for every arm; column sampling therefore differs from historical full-column models'
    (out/'input_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    metrics=[];preds=[];start=time.time();all_splits=list(splits(args.dataset,df))
    manifest=[]
    for scheme,fid,tr,te in all_splits:
        manifest.append(dict(scheme=scheme,fold=fid,train_rows=df.iloc[tr].original_index.tolist(),test_rows=df.iloc[te].original_index.tolist(),role_overlap={r:len(set(df.iloc[tr][f'{r}_component_id'])&set(df.iloc[te][f'{r}_component_id'])) for r in ('boryl','leaving')}))
    (out/'split_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    for modelname in args.models.split(','):
        for scheme,fid,tr,te in all_splits:
            for arm in ARMS:
                if arm.startswith('F6_') and not all(set(df.iloc[te][f'{r}_component_id']).issubset(set(df.iloc[tr][f'{r}_component_id'])) for r in ('boryl','leaving')):
                    # One unseen test structure cannot be deranged without
                    # changing the chemical coverage or borrowing test vectors.
                    continue
                cache=out/f'cache_{modelname}_{scheme}_{fid}_{arm}.npz'
                if cache.exists():p=np.load(cache)['pred'];seconds=0.
                else:
                    tick=time.time();a,b=build_x(blocks,c,z,tr,te,arm);model=estimator(modelname);model.fit(a,y[tr]);p=np.clip(model.predict(b),0,100);seconds=time.time()-tick
                    np.savez_compressed(cache,pred=p,test_rows=te)
                metrics.append(dict(model=modelname,scheme=scheme,fold=fid,arm=arm,n_train=len(tr),n_test=len(te),fit_seconds=seconds,**score(y[te],p)))
                preds.extend(dict(model=modelname,scheme=scheme,fold=fid,arm=arm,row_id=int(row),original_index=int(df.iloc[row].original_index),pair_key=df.iloc[row].pair_key,boryl=df.iloc[row].boryl_component_id,leaving=df.iloc[row].leaving_component_id,y_true=float(y[row]),y_pred=float(val)) for row,val in zip(te,p))
            print(f'{args.dataset}/{modelname}/{scheme}/{fid} completed {time.time()-start:.1f}s',flush=True)
            pd.DataFrame(metrics).to_csv(out/'metrics_by_split.csv',index=False,encoding='utf-8-sig')
    m=pd.DataFrame(metrics);p=pd.DataFrame(preds)
    p.to_csv(out/'predictions.csv.gz',index=False,compression='gzip')
    summary=m.groupby(['model','scheme','arm']).agg(n_splits=('fold','size'),mae_mean=('mae','mean'),mae_sd=('mae','std'),rmse_mean=('rmse','mean'),r2_mean=('r2','mean'),fit_seconds=('fit_seconds','sum')).reset_index()
    pooled=[];effects=[]
    for (mn,sc),g in p.groupby(['model','scheme']):
        base=g[g.arm=='F1_cheap'].set_index(['fold','row_id'])
        for arm,cur in g.groupby('arm'):
            pooled.append(dict(model=mn,scheme=sc,arm=arm,**score(cur.y_true,cur.y_pred)))
            cc=cur.set_index(['fold','row_id']).loc[base.index]
            delta=np.abs(cc.y_true.to_numpy()-cc.y_pred.to_numpy())-np.abs(base.y_true.to_numpy()-base.y_pred.to_numpy())
            unit=base.index.get_level_values('fold') if ('leave_' in sc or 'group5_' in sc) else base.pair_key.to_numpy()
            clusters=pd.DataFrame(dict(unit=unit,delta=delta)).groupby('unit').delta.mean().to_numpy()
            rng=np.random.default_rng(20261016);boot=rng.choice(clusters,size=(10000,len(clusters)),replace=True).mean(axis=1)
            effects.append(dict(model=mn,scheme=sc,arm=arm,mae_delta_row=float(delta.mean()),mae_delta_macro=float(clusters.mean()),n_units=len(clusters),descriptive_95_low=float(np.quantile(boot,.025)),descriptive_95_high=float(np.quantile(boot,.975)),note='exploratory cluster interval; shared opposite-side structures and overlapping training sets remain dependent'))
    summary.to_csv(out/'metrics_summary.csv',index=False,encoding='utf-8-sig');pd.DataFrame(pooled).to_csv(out/'pooled_metrics.csv',index=False,encoding='utf-8-sig');pd.DataFrame(effects).to_csv(out/'paired_effects.csv',index=False,encoding='utf-8-sig')
    (out/'completion.json').write_text(json.dumps(dict(status='completed',elapsed_seconds=time.time()-start,n_fits=len(metrics),models=args.models),indent=2),encoding='utf-8')
    print(summary.to_string(index=False),flush=True)

if __name__=='__main__':main()
