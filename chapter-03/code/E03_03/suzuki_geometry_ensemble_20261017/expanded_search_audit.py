"""Structure-only targeted budget audit; never feeds features back into yield fits."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
import geometry_pipeline as gp
H=gp.HERE
def run(row):
    ma=gp.generate_one(row,20261103,n_requested=80,max_inputs=12,reuse_completed_searches=True)
    keep,mols=gp.retained(ma);ci,hi=int(row['center_carbon_index_0b']),int(row['handle_atom_index_0b']);vals=np.vstack([gp.directional(m,ci,hi) for m in mols]);avg,sd,w=gp.weighted(vals,[r['final_total_energy'] for r in keep],kcal=False)
    old=json.loads((gp.OUT/'features'/f"{row['key']}.json").read_text(encoding='utf-8'));base=np.asarray(old['features']['G4']);seed2=np.asarray(old['features']['G4_seed2'])
    return dict(key=row['key'],n_requested=80,n_embedded=ma['n_embedded'],n_xtb_inputs=ma['n_xtb_inputs'],n_retained=len(keep),n_new=sum(r['status']=='succeeded' for r in ma['conformers']),n_reused=sum(r['status']=='reused_geometrically_equivalent_old_input' for r in ma['conformers']),primary=base.tolist(),second_seed=seed2.tolist(),expanded_mean=avg.tolist(),absolute_change_from_primary=np.abs(avg-base).tolist(),note='Exploratory structure-only sensitivity audit; not used to select or retrain a yield candidate')
def main():
    rows=json.loads((gp.OUT/'components.json').read_text(encoding='utf-8'));index={r['key']:r for r in rows};scored=[]
    for p in (gp.OUT/'features').glob('*.json'):
        r=json.loads(p.read_text(encoding='utf-8'));d=np.asarray(r['seed_mean_abs_difference']);score=float(max(d[0]/1.,d[1]/.2,d[2]/.5,d[3]/1.));scored.append((score,r['key']))
    scored.sort(reverse=True);selected=scored[:5]
    gp.dump(H/'expanded_audit_selection.json',dict(rule='Five largest structure-only seed disagreements scaled by L 1A, B1 .2A, B5 .5A, VBur 1 percentage point; no labels or yield predictions used',selected=[dict(key=k,score=s) for s,k in selected],implementation='80 requested ETKDG conformers, at most 12 diverse xTB inputs, seed 20261103; same energy window and pruning; never changes the frozen primary blocks'))
    with ThreadPoolExecutor(2) as pool:out=list(pool.map(run,[index[k] for _,k in selected]))
    gp.dump(H/'expanded_search_audit.json',out)
    print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
