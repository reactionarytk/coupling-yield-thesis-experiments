from __future__ import annotations
import json, sys, hashlib, importlib.util
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PLATFORM=ROOT/'reaction-center-platform'
sys.path[:0]=[str(PLATFORM/'experiments/suzuki_parent_validation'),str(PLATFORM/'backend')]
# Load the exact Chapter-2 public engine by path; never bind the legacy
# Suzuki-specific module named `common` through Python's import cache.
ENGINE_PATH=PLATFORM/'experiments/family_conditioned_parent_validation/common.py'
engine_spec=importlib.util.spec_from_file_location('chapter2_family_common',ENGINE_PATH)
engine=importlib.util.module_from_spec(engine_spec)
sys.modules[engine_spec.name]=engine
engine_spec.loader.exec_module(engine)
from prepare_source_evidence import canonical_reaction, load_rdchiral_extractor, map_batch_resilient, response_record
from app.matchers.common import parse_mapped_reaction

OUT=HERE/'aircp'; OUT.mkdir(exist_ok=True)
RDLogger.DisableLog('rdApp.warning')
def canonical(s):
    m=Chem.MolFromSmiles(str(s));
    if m is None: raise ValueError(s)
    for a in m.GetAtoms(): a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m,canonical=True,isomericSmiles=True)

def connectivity(s):
    m=Chem.MolFromSmiles(s)
    for a in m.GetAtoms(): a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m,canonical=True,isomericSmiles=False)

def main():
    rawpath=HERE/'raw/sm_data_clean_all_whitelisted.csv'
    df=pd.read_csv(rawpath)
    # Author file uses fractional LC area. Retain exact observed zeros and all rows.
    values=pd.to_numeric(df['product_1_area%'],errors='raise')
    if not values.between(0,1).all(): raise ValueError('Unexpected area scale; manual source check required')
    df['yield_pct']=values*100
    role_values={}
    for j in (1,2):
        col=f'startingmat_{j}_smiles'
        for s in df[col].unique():
            cs=canonical(s); m=Chem.MolFromSmiles(cs)
            has_b=any(a.GetAtomicNum()==5 for a in m.GetAtoms())
            role_values[s]=('boryl' if has_b else 'leaving',cs)
    for role in ('boryl','leaving'):
        df[f'{role}_smiles']=[next(role_values[s][1] for s in (r.startingmat_1_smiles,r.startingmat_2_smiles) if role_values[s][0]==role) for r in df.itertuples()]
    df['product_smiles']=df.product_1_smiles.map(canonical)
    df['pair_key']=df.boryl_smiles+'||'+df.leaving_smiles
    pairs=df.drop_duplicates('pair_key').sort_values('pair_key').copy()
    pairs['pair_id']=[f'aircp_pair_{i:02d}' for i in range(len(pairs))]
    df=df.merge(pairs[['pair_key','pair_id']],on='pair_key',validate='many_to_one')
    pairs['reaction']=pairs.boryl_smiles+'.'+pairs.leaving_smiles+'>>'+pairs.product_smiles
    pairs.to_csv(OUT/'unique_pairs.csv',index=False,encoding='utf-8-sig')
    cache=OUT/'source_extraction_evidence.json'
    if cache.exists(): records=json.loads(cache.read_text(encoding='utf-8'))['records']
    else:
        import localmapper
        extractor,err=load_rdchiral_extractor()
        if extractor is None: raise RuntimeError(err)
        items=[dict(index=i+1,reaction=r.reaction,canonical_reaction=canonical_reaction(r.reaction),source_row=dict(pair_id=r.pair_id,boryl_smiles=r.boryl_smiles,leaving_smiles=r.leaving_smiles)) for i,r in enumerate(pairs.itertuples())]
        payloads=map_batch_resilient(localmapper.localmapper(),items)
        records=[response_record(i,p,extractor) for i,p in zip(items,payloads)]
        cache.write_text(json.dumps({'records':records},ensure_ascii=False,indent=2),encoding='utf-8')
    good=[r for r in records if r.get('status')=='succeeded']
    if len(good)!=len(pairs): raise RuntimeError('Some unique reactions failed mapping/extraction')
    # Only structural evidence enters induction. Role strings prepared above
    # organize downstream component tables; they neither gate the induction
    # cohort nor determine the generic learned endpoint order.
    induction_records=[{k:r[k] for k in ('index','mapped_reaction','diagnostics','status')} for r in good]
    induction=engine.induce(induction_records)
    # Balanced is frozen from the Chapter-2 protocol, not selected by AI_RCP
    # yield scores or by choosing the best replay result after inspection.
    candidate=induction['candidates']['balanced']
    parent=dict(**induction,candidate=candidate,selection='Chapter-2 balanced candidate fixed before migration; label-free all-equation adaptation')
    (OUT/'parent.json').write_text(json.dumps(parent,ensure_ascii=False,indent=2),encoding='utf-8')
    profiles={r['index']:engine.technical_profile(r) for r in induction_records}
    metrics,predictions=engine.evaluate_templates(induction_records,[candidate['smarts']],'AI_RCP',induction['role_model'],induction['main_signature'],profiles,'AI_RCP_public_engine_adaptation_replay')
    engine.write_csv(OUT/'public_engine_replay.csv',predictions)
    engine.dump_json(OUT/'public_engine_replay.json',metrics)
    if metrics['strict_success']!=len(good):raise RuntimeError('Public Chapter-2 engine failed strict adaptation replay')
    template=engine.core_template('AI_RCP_chapter2_parent','AI_RCP',[candidate['smarts']])
    evidence=defaultdict(list); traces=[]; manual=[]
    for rec in good:
        instance=engine.match_without_explicit_hydrogens(rec['mapped_reaction'],template)
        maps=dict(instance.roles) if instance.matched else {}
        if not instance.matched:
            raise RuntimeError('Public template mismatch; no chemistry-rule fallback is allowed')
        center_maps={int(maps[k]) for k in ('Core_A_1','Core_B_1')}
        _reactants,_product,product_map=parse_mapped_reaction(rec['mapped_reaction'])
        for role in ('boryl','leaving'):
            target=rec['source_row'][f'{role}_smiles']; located=None
            for part in rec['mapped_reaction'].split('>>')[0].split('.'):
                mm=Chem.MolFromSmiles(part)
                if mm is None or connectivity(part)!=connectivity(target): continue
                stereo_match=canonical(part)==target
                if not stereo_match:
                    manual.append(dict(pair_id=rec['source_row']['pair_id'],role=role,status='assistant_draft_pending_review',reason='mapper changes stereochemical string; retain original structure for QM and transfer only center indices by connectivity',original_smiles=target,mapped_smiles=canonical(part)))
                centers=[a for a in mm.GetAtoms() if a.GetAtomMapNum() in center_maps]
                if len(centers)!=1:raise RuntimeError('Generic core does not identify exactly one atom per component')
                atom=centers[0]
                # Lost heavy neighbors come from graph edits, not a B/halogen
                # accept list. The chemistry names are only output semantics.
                handles=[a for a in atom.GetNeighbors() if a.GetAtomicNum()!=1 and (a.GetAtomMapNum()<=0 or a.GetAtomMapNum() not in product_map)]
                if len(handles)!=1: raise RuntimeError(f'Ambiguous handle {target}')
                query=Chem.Mol(mm)
                for a in query.GetAtoms(): a.SetAtomMapNum(0)
                cm=Chem.MolFromSmiles(target)
                hits=cm.GetSubstructMatches(query,uniquify=False,useChirality=stereo_match)
                candidates=sorted({(h[atom.GetIdx()],h[handles[0].GetIdx()]) for h in hits})
                if not candidates: raise RuntimeError('No canonical atom correspondence')
                ci,hi=candidates[0]; located=(ci,hi,handles[0].GetSymbol());break
            if located is None: raise RuntimeError('Missing role atom')
            evidence[(role,target)].append(located)
            traces.append(dict(pair_id=rec['source_row']['pair_id'],role=role,smiles=target,center_index=located[0],handle_index=located[1],template_match=bool(instance.matched),parent_smarts=candidate['smarts'],engine='family_conditioned_rdchiral_parent_v2',family_chemistry_rules_used=False))
    mapping=[]
    for i,((role,s),locs) in enumerate(sorted(evidence.items())):
        if len(set(locs))!=1: raise RuntimeError('Inconsistent positions between reactions')
        ci,hi,el=locs[0]
        pending=any(r.get('original_smiles')==s for r in manual)
        mapping.append(dict(component_id=f'aircp_{i:02d}',source_role=role,category='AI_RCP',category_column='starting_material',molecule_smiles=s,handle_type='boryl' if role=='boryl' else 'leaving_group',handle_element=el,center_carbon_index_0b=ci,handle_atom_index_0b=hi,index_source='chapter2_public_engine_connectivity_transfer_pending_stereo_review' if pending else 'chapter2_public_engine'))
    mapping=pd.DataFrame(mapping)
    for role in ('boryl','leaving'):
        lookup=mapping[mapping.source_role==role].set_index('molecule_smiles').component_id
        df[f'{role}_component_id']=df[f'{role}_smiles'].map(lookup)
    mapping.to_csv(OUT/'substrate_component_mapping.csv',index=False,encoding='utf-8-sig')
    df.to_csv(OUT/'dataset.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(traces).to_csv(OUT/'template_atom_provenance.csv',index=False,encoding='utf-8-sig')
    (OUT/'manual_exceptions.json').write_text(json.dumps(manual,ensure_ascii=False,indent=2),encoding='utf-8')
    historical=set()
    for path in [ROOT/'reaction-center-platform/experiments/suzuki_feature_validation/results/substrate_component_mapping.csv',ROOT/'suzuki_template_aligned_validation_20261011/results/angello_external/substrate_component_mapping.csv']:
        historical.update(pd.read_csv(path).molecule_smiles.map(canonical))
    audit=dict(rows=len(df),unique_pairs=len(pairs),unique_components=len(mapping),unique_per_role=mapping.groupby('source_role').size().to_dict(),new_components_vs_existing=int((~mapping.molecule_smiles.isin(historical)).sum()),scaffolds_per_role={r:len({MurckoScaffold.MurckoScaffoldSmiles(smiles=s) for s in mapping[mapping.source_role==r].molecule_smiles}) for r in ('boryl','leaving')},target='LC product area fraction converted to percentage points; not isolated yield',raw_target_range=[float(values.min()),float(values.max())],zero_rows=int((values==0).sum()),template_automatic_pairs=sum(bool(t['template_match']) for t in traces)//2,manual_exception_pairs=len(manual),sha256=hashlib.sha256(rawpath.read_bytes()).hexdigest(),limitations=['only six substrate structures per role before canonicalization','distinct analytical endpoint from isolated yield','label-free all-equation template induction used only for extraction; not a template generalization experiment'])
    audit.update(template_engine=str(ENGINE_PATH.relative_to(ROOT)),template_engine_sha256=hashlib.sha256(ENGINE_PATH.read_bytes()).hexdigest(),family_chemistry_rules_used=False,induction_input_fields=['index','mapped_reaction','diagnostics','status'],role_names_scope='boryl/leaving identify output semantics only; absent from public induction input',candidate='balanced',strict_adaptation_replay=metrics['strict_success'],template_generalization_claim=False)
    (OUT/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(audit,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__': main()
