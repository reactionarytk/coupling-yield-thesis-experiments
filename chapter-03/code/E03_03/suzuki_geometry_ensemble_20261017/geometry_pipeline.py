from __future__ import annotations
import argparse, concurrent.futures as cf, hashlib, importlib.util, json, os, sys, time
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolAlign, rdMolDescriptors
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path[:0]=[str(HERE/'vendor'),str(ROOT/'suzuki_evidence_completion_20261016'),str(ROOT/'reaction-center-platform/experiments/suzuki_feature_validation')]
import feature_experiments as fe
import compute_unique_substrate_xtb as qc
from morfeus import Sterimol, BuriedVolume
RDLogger.DisableLog('rdApp.warning')
spec=importlib.util.spec_from_file_location('historical_geometry',ROOT/'suzuki_external_structure_validation_20261004/03_xtb_enrichment/extract_local_3d_and_bond_invariants.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
OUT=HERE/'geometry'; OUT.mkdir(exist_ok=True)
SEEDS=[20261017,20261029]
FEATURES=['sterimol_L','sterimol_B1','sterimol_B5','morfeus_vbur3p5','occupancy2p5','forward_hemisphere3p5','forward_cone45_3p5','reactive_bond_length']
GEO6=['vbur3p5','angle_mean','angle_sd','pyramidalization','radial_extent','asphericity']

def dump(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def mkdir_retry(path):
    for attempt in range(8):
        try:path.mkdir(parents=True,exist_ok=True);return
        except PermissionError:
            if attempt==7:raise
            time.sleep(.15*(attempt+1))
def readmol(path):
    m=Chem.MolFromMolFile(str(path),removeHs=False,sanitize=True)
    if m is None or not m.GetNumConformers():raise ValueError(str(path))
    return m
def rms(a,b):
    return float(rdMolAlign.GetBestRMS(Chem.RemoveHs(Chem.Mol(a)),Chem.RemoveHs(Chem.Mol(b)),maxMatches=1000))
def molconf(m,cid):
    mm=Chem.Mol(m); c=Chem.Conformer(m.GetConformer(int(cid)));mm.RemoveAllConformers();mm.AddConformer(c,assignId=True);return mm
def fragment(m,ci,hi):
    edit=Chem.RWMol(m);edit.RemoveBond(ci,hi)
    frag=next(set(x) for x in Chem.GetMolFrags(edit.GetMol(),sanitizeFrags=False) if ci in x)
    if hi in frag:raise ValueError('Template bond is not a separating bond')
    return frag
def frame(m,ci,hi):
    xyz=np.asarray(m.GetConformer().GetPositions());v=xyz-xyz[ci];z=v[hi]/np.linalg.norm(v[hi])
    candidates=sorted(a.GetIdx() for a in m.GetAtomWithIdx(ci).GetNeighbors() if a.GetIdx()!=hi)
    x=None
    for j in candidates:
        q=v[j]-np.dot(v[j],z)*z
        if np.linalg.norm(q)>1e-8:x=q/np.linalg.norm(q);break
    if x is None:raise ValueError('No intrinsic transverse axis')
    y=np.cross(z,x)
    return v@np.column_stack([x,y,z])
def legacy_six(m,ci,hi,corrected=False):
    xyz=np.asarray(m.GetConformer().GetPositions());Z=np.asarray([a.GetAtomicNum() for a in m.GetAtoms()]);frag=fragment(m,ci,hi)
    keep=sorted(frag-{ci}) if corrected else [i for i in range(len(Z)) if i not in (ci,hi)]
    neigh=[a.GetIdx() for a in m.GetAtomWithIdx(ci).GetNeighbors()];ang=[old.angle_degrees(xyz[hi],xyz[ci],xyz[i]) for i in neigh if i!=hi]
    heavy=xyz[Z>1];centered=heavy-heavy.mean(0);ev=np.maximum(np.linalg.eigvalsh(centered.T@centered/len(heavy)),0);ss=ev.sum()
    asp=sum((ev[i]-ev[j])**2 for i,j in [(2,1),(1,0),(2,0)])/(2*ss**2) if ss else 0
    axis=xyz[ci]-xyz[hi];axis/=np.linalg.norm(axis);v=xyz[keep]-xyz[ci];proj=v@axis;rad=np.linalg.norm(v-proj[:,None]*axis,axis=1)
    radii=np.asarray([Chem.GetPeriodicTable().GetRvdw(int(Z[i])) for i in keep])
    excluded=set(range(len(Z)))-set(keep)
    occ=old.percent_buried_volume(xyz,Z,ci,excluded)
    return np.array([occ,np.mean(ang),np.std(ang),old.point_plane_distance(xyz[ci],xyz[neigh]),np.max(rad+radii),asp])

def directional(m,ci,hi):
    xyz=frame(m,ci,hi); Z=[a.GetAtomicNum() for a in m.GetAtoms()];frag=fragment(m,ci,hi)
    excluded=sorted(set(range(m.GetNumAtoms()))-frag)
    st=Sterimol(Z,xyz,hi+1,ci+1,excluded_atoms=[i+1 for i in excluded])
    bv=BuriedVolume(Z,xyz,ci+1,excluded_atoms=[i+1 for i in excluded],radius=3.5)
    keep=sorted(frag-{ci});radii=np.asarray([Chem.GetPeriodicTable().GetRvdw(Z[i]) for i in keep]);coords=xyz[keep]
    grid_axis=np.arange(-3.5,3.5+0.1,.2);grid=np.stack(np.meshgrid(grid_axis,grid_axis,grid_axis,indexing='ij'),axis=-1).reshape(-1,3)
    rr=np.linalg.norm(grid,axis=1);inside=rr<=3.5;grid=grid[inside];rr=rr[inside]
    occupied=np.zeros(len(grid),bool)
    for p,r in zip(coords,radii):occupied|=np.sum((grid-p)**2,axis=1)<=r*r
    masks=[rr<=2.5,grid[:,2]>0,(grid[:,2]>0)&(grid[:,2]>=rr*np.cos(np.pi/4))]
    occ=[100*occupied[k].mean() for k in masks]
    arr=np.asarray([st.L_value,st.B_1_value,st.B_5_value,100*bv.fraction_buried_volume,*occ,np.linalg.norm(xyz[hi])],float)
    if not np.isfinite(arr).all():raise ValueError('Nonfinite directional descriptor')
    return arr

def load_components():
    allrows=[]
    for name in ['perera','angello','aircp']:
        df,mp,xt,dt,cat,num=fe.tables(name)
        base=fe.SOURCE/'results' if name=='perera' else (fe.ANGELLO if name=='angello' else fe.HERE/'aircp')
        for row in mp.to_dict('records'):
            row.update(dataset=name,key=name+'__'+str(row['component_id']),source_base=str(base),selected_conformer=int(xt.loc[row['component_id'],'selected_conformer']))
            row['historical_geometry']=str(base/'xtb_unique_substrates'/str(row['component_id'])/f"conf_{row['selected_conformer']:02d}"/'xtbopt.mol')
            allrows.append(row)
    dump(OUT/'components.json',allrows);return allrows

def generate_one(row,seed,n_requested=30,max_inputs=6,reuse_completed_searches=False):
    dest=OUT/'conformers'/row['key']/str(seed);mkdir_retry(dest)
    manifest=dest/'manifest.json'
    if manifest.exists():return json.loads(manifest.read_text(encoding='utf-8'))
    m=Chem.AddHs(Chem.MolFromSmiles(row['molecule_smiles']));p=AllChem.ETKDGv3();p.randomSeed=seed;p.pruneRmsThresh=.25;p.numThreads=1
    ids=list(AllChem.EmbedMultipleConfs(m,numConfs=n_requested,params=p));rank=[];ffms=[]
    mmff=AllChem.MMFFHasAllMoleculeParams(m)
    for cid in ids:
        try:
            status=AllChem.MMFFOptimizeMolecule(m,confId=int(cid),maxIters=500) if mmff else AllChem.UFFOptimizeMolecule(m,confId=int(cid),maxIters=500)
            props=AllChem.MMFFGetMoleculeProperties(m) if mmff else None
            force=AllChem.MMFFGetMoleculeForceField(m,props,confId=int(cid)) if mmff else AllChem.UFFGetMoleculeForceField(m,confId=int(cid))
            e=float(force.CalcEnergy())
            if status==0 and np.isfinite(e):rank.append((int(cid),e))
        except Exception:pass
    rank.sort(key=lambda q:q[1])
    if not rank:raise RuntimeError('No converged force-field conformer '+row['key'])
    diverse=[]
    for cid,e in rank:
        if e-rank[0][1]>8:continue
        mm=molconf(m,cid)
        if not diverse or min(rms(mm,prev[2]) for prev in diverse)>=.35:diverse.append((cid,e,mm))
    # Select energy-minimum then farthest conformers among the low-energy pool.
    chosen=[diverse[0]];rest=diverse[1:]
    while rest and len(chosen)<max_inputs:
        j=max(range(len(rest)),key=lambda k:min(rms(rest[k][2],x[2]) for x in chosen));chosen.append(rest.pop(j))
    oldstatus=pd.read_csv(Path(row['source_base'])/'xtb_unique_substrates/conformer_run_status.csv')
    oldrecords=oldstatus[oldstatus.component_id==row['component_id']].to_dict('records');tasks=[]
    if reuse_completed_searches:
        for known in (OUT/'conformers'/row['key']).glob('*/manifest.json'):
            for rr in json.loads(known.read_text(encoding='utf-8'))['conformers']:
                if rr.get('status') in ('succeeded','reused_geometrically_equivalent_old_input'):
                    oldrecords.append(dict(mol_path=rr['mol_path'],optimized_mol=rr['optimized_mol'],status='succeeded',final_total_energy=rr['final_total_energy']))
    for j,(cid,e,mm) in enumerate(chosen):
        work=dest/f'conf_{j:02d}';work.mkdir(exist_ok=True);inputpath=work/'input.mol';inputpath.write_text(Chem.MolToMolBlock(mm),encoding='utf-8')
        rec=dict(component_key=row['key'],seed=seed,conformer_rank=j,uff_energy=e,mol_path=str(inputpath),force_field='MMFF94' if mmff else 'UFF')
        reused=None
        for oldrec in oldrecords:
            op=Path(oldrec['mol_path'])
            optimized=Path(oldrec.get('optimized_mol',str(op.parent/'xtbopt.mol')))
            if op.exists() and optimized.exists() and oldrec['status'] in ('succeeded','cached') and rms(mm,readmol(op))<.10:reused=oldrec;break
        if reused:
            rec.update(status='reused_geometrically_equivalent_old_input',final_total_energy=float(reused['final_total_energy']),optimized_mol=str(reused.get('optimized_mol',Path(reused['mol_path']).parent/'xtbopt.mol')),elapsed_seconds=0)
        else:
            result=qc.run_one_conformer(rec);rec.update(result);rec['optimized_mol']=str(work/'xtbopt.mol')
        tasks.append(rec)
    out=dict(key=row['key'],seed=seed,n_requested=n_requested,n_embedded=len(ids),n_ff_converged=len(rank),n_diverse=len(diverse),n_xtb_inputs=len(chosen),conformers=tasks)
    dump(manifest,out);return out

def retained(manifest):
    good=[r for r in manifest['conformers'] if r.get('status') in ('succeeded','cached','reused_geometrically_equivalent_old_input') and np.isfinite(r.get('final_total_energy',np.nan))]
    good.sort(key=lambda r:r['final_total_energy']);keep=[];mols=[]
    for r in good:
        if (r['final_total_energy']-good[0]['final_total_energy'])*627.509474>3:continue
        m=readmol(r['optimized_mol'])
        if not mols or min(rms(m,x) for x in mols)>=.25:keep.append(r);mols.append(m)
    if not keep:raise RuntimeError('No retained conformer '+manifest['key'])
    return keep,mols
def weighted(values,energies,temp=298.15,kcal=True):
    de=np.asarray(energies)-min(energies)
    if not kcal:de*=627.509474
    w=np.exp(-de/(.001987204258*temp));w/=w.sum();mean=w@values;sd=np.sqrt(w@((values-mean)**2))
    return mean,sd,w

def extract_one(row):
    cache=OUT/'features'/f"{row['key']}.json";cache.parent.mkdir(exist_ok=True)
    if cache.exists():return json.loads(cache.read_text(encoding='utf-8'))
    ci,hi=int(row['center_carbon_index_0b']),int(row['handle_atom_index_0b']);orig=readmol(row['historical_geometry'])
    # Canonical heavy-atom order and elements must match template indices.
    ref=Chem.MolFromSmiles(row['molecule_smiles'])
    if [a.GetAtomicNum() for a in ref.GetAtoms()]!=[a.GetAtomicNum() for a in orig.GetAtoms()][:ref.GetNumAtoms()]:raise ValueError('Atom ordering mismatch')
    gg0=legacy_six(orig,ci,hi);gg1=legacy_six(orig,ci,hi,True);d0=directional(orig,ci,hi)
    result=dict(key=row['key'],dataset=row['dataset'],component_id=row['component_id'],source_role=row['source_role'],features={},search_audit=[])
    result['features'].update(G0=gg0.tolist(),G1=gg1.tolist(),G2=d0[:4].tolist(),G3=d0.tolist())
    seed_values={}
    for seed in SEEDS:
        manifest=json.loads((OUT/'conformers'/row['key']/str(seed)/'manifest.json').read_text(encoding='utf-8'))
        keep,mols=retained(manifest);vals=np.vstack([directional(m,ci,hi) for m in mols]);energies=[r['final_total_energy'] for r in keep]
        avg,sd,w=weighted(vals,energies,kcal=False);warm,_,_=weighted(vals,energies,temp=353.15,kcal=False)
        ff=[r for r in manifest['conformers']];ffvals=np.vstack([directional(readmol(r['mol_path']),ci,hi) for r in ff]);ffavg,_,_=weighted(ffvals,[r['uff_energy'] for r in ff])
        seed_values[seed]=dict(avg=avg,sd=sd,uniform=vals.mean(0),ffavg=ffavg,warm=warm,min=vals[0])
        result['search_audit'].append(dict(seed=seed,n_embedded=manifest['n_embedded'],n_ff_converged=manifest['n_ff_converged'],n_xtb_inputs=manifest['n_xtb_inputs'],n_retained=len(keep),n_reused=sum(r.get('status')=='reused_geometrically_equivalent_old_input' for r in ff),n_failed=sum(r.get('status')=='failed' for r in ff),energy_span_kcal=(max(energies)-min(energies))*627.509474,effective_conformers=float(1/np.sum(w*w)),weight_max=float(w.max()),within_sd=sd.tolist(),retained_paths=[r['optimized_mol'] for r in keep]))
    a=seed_values[SEEDS[0]];b=seed_values[SEEDS[1]]
    result['features'].update(G4=a['avg'].tolist(),G5=np.r_[a['avg'],a['sd']].tolist(),G6=a['ffavg'].tolist(),G7=a['uniform'].tolist(),G4_seed2=b['avg'].tolist(),G4_warm=a['warm'].tolist(),G3_newmin=a['min'].tolist())
    frag=fragment(orig,ci,hi);result['fragment_audit']=dict(original_other_atoms=orig.GetNumAtoms()-2,center_side_atoms=len(frag)-1,removed_handle_side_atoms=orig.GetNumAtoms()-len(frag),rotatable_bonds=rdMolDescriptors.CalcNumRotatableBonds(ref),heavy_atoms=ref.GetNumHeavyAtoms())
    # A known rigid rotation and translation must preserve the intrinsic-frame block.
    rng=np.random.default_rng(170017);q,_=np.linalg.qr(rng.normal(size=(3,3)))
    if np.linalg.det(q)<0:q[:,0]*=-1
    mm=Chem.Mol(orig);xyz=np.asarray(orig.GetConformer().GetPositions())@q+np.array([7.,-3.,1.])
    for i,v in enumerate(xyz):mm.GetConformer().SetAtomPosition(i,v)
    result['rotation_translation_max_abs_error']=float(np.max(np.abs(directional(mm,ci,hi)-d0)))
    result['seed_mean_abs_difference']=np.abs(a['avg']-b['avg']).tolist();result['temperature_mean_abs_difference']=np.abs(a['avg']-a['warm']).tolist()
    dump(cache,result);return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['generate','extract']);ap.add_argument('--workers',type=int,default=4);args=ap.parse_args();rows=load_components();start=time.time()
    if args.phase=='generate':
        tasks=[(row,seed) for row in rows for seed in SEEDS];out=[]
        errors=[]
        with cf.ThreadPoolExecutor(args.workers) as pool:
            futures=[pool.submit(generate_one,r,s) for r,s in tasks]
            for f in cf.as_completed(futures):
                try:
                    rec=f.result();out.append(rec);print('conformers',len(out),'/',len(tasks),rec['key'],rec['seed'],rec['n_xtb_inputs'],flush=True)
                except Exception as e:errors.append(repr(e));print('ERROR',repr(e),flush=True)
        if errors:dump(OUT/'generation_errors.json',errors);raise RuntimeError(str(errors))
        dump(OUT/'generation_summary.json',dict(n_component_entries=len(rows),n_searches=len(out),n_xtb_inputs=sum(x['n_xtb_inputs'] for x in out),elapsed_seconds=time.time()-start))
    else:
        out=[]
        with cf.ThreadPoolExecutor(args.workers) as pool:
            for rec in pool.map(extract_one,rows):out.append(rec);print('features',len(out),'/',len(rows),rec['key'],flush=True)
        records=[];aud=[]
        for rec in out:
            vals={f'{k}_{i}':v for k,a in rec['features'].items() for i,v in enumerate(a)}
            records.append(dict(key=rec['key'],dataset=rec['dataset'],component_id=rec['component_id'],source_role=rec['source_role'],**vals))
            aud.extend(dict(key=rec['key'],dataset=rec['dataset'],**a,**rec['fragment_audit'],rotation_error=rec['rotation_translation_max_abs_error']) for a in rec['search_audit'])
        pd.DataFrame(records).to_csv(OUT/'component_features.csv',index=False,encoding='utf-8-sig');pd.DataFrame(aud).to_csv(OUT/'conformer_audit.csv',index=False,encoding='utf-8-sig')
        dump(OUT/'feature_definitions.json',dict(G0=GEO6,G1=GEO6,G2=FEATURES[:4],G3=FEATURES,G4=FEATURES,G5=FEATURES+[x+'_weighted_sd' for x in FEATURES],morfeus=dict(version='0.7.2',sterimol_radii='crc',buried_volume_radii='bondi',buried_volume_radii_scale=1.17,include_hs=False,density=.001),directional_grid=dict(spacing_angstrom=.2,vdw='RDKit',include_hs=True,intrinsic_frame=True),max_rotation_error=max(r['rotation_translation_max_abs_error'] for r in out)))
        dump(OUT/'extraction_complete.json',dict(status='completed',n_components=len(out),n_unique_smiles=len(set(r['molecule_smiles'] for r in rows)),elapsed_seconds=time.time()-start))
if __name__=='__main__':main()
