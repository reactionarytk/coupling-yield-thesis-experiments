"""Shared contracts. Paths in RSAY are private; public exports must be aggregates."""
import os,sys,json,pickle,hashlib,time
from pathlib import Path
from functools import lru_cache
from collections import Counter
import numpy as np
import pandas as pd
from scipy import sparse as sp
from sklearn.model_selection import GroupKFold
from rdkit import Chem,RDLogger,DataStructs
from rdkit.Chem import rdFingerprintGenerator as FG
from multiprocessing import get_context
RDLogger.DisableLog('rdApp.*')
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/d) for d in ('code','role_site_feature_selection')]
from chemistry import Chemistry, sha
from cohort import role_output,fit
from phase2_inputs import inputs,structure_matrix,condition_matrices,PROTOCOLS
from test_role_site_yield import canonical,prepare
from fusion_splits import fold_plan
from phase2_calibration import ranks,candidate_mask
P=Path(os.environ['RSAY']).resolve()
CFG=json.loads((HERE/'protocol.json').read_text())
SIG=sha(CFG)
MAN=json.loads((HERE.parent/'role_site_feature_selection_v11/chapter4_feature_manifest.json').read_text())
def put(name,obj):
    f=P/name
    f.parent.mkdir(parents=True,exist_ok=True)
    tmp=f.with_suffix('.pending')
    with tmp.open('wb') as out: pickle.dump((SIG,obj),out,protocol=5)
    tmp.replace(f)
def get(name):
    with (P/name).open('rb') as inp: sig,obj=pickle.load(inp)
    assert sig==SIG
    return obj
def public(name,info):
    (HERE/name).write_text(json.dumps(info,ensure_ascii=False,indent=2,default=lambda v:v.item(),allow_nan=False)+'\n')
def parallel(fn,jobs):
    with get_context("fork").Pool(int(os.environ.get("WORKERS","6"))) as pool:
        return list(pool.imap_unordered(fn,jobs))
def prep():
    root=Path(os.environ['SUZUKI1_INPUT_DIR']).resolve().parent
    d=Chemistry(HERE.parents[2],root)
    ref=json.loads((HERE.parent/'role_site_feature_selection_v11/audit.json').read_text())['data']
    for k in d.audit: assert ref[k]==d.audit[k],k
    print('cache, input, cohort hashes match',flush=True)
    plans={}
    for p in PROTOCOLS:
        for k,t,c,v,g,bank in fold_plan(d.rows,p):
            m=next(x for x in MAN if x['protocol']==p and x['fold']==k)
            for tag,idx in zip(('development','calibration','test'),(t,c,v)):
                assert sha(d.ids[idx].tolist())==m[tag+'_sha256']
            for (_,a,b),bm in zip(bank,m['inner']):
                assert sha(d.ids[a].tolist())==bm['fit_sha256'] and sha(d.ids[b].tolist())==bm['validate_sha256']
            plans[f'{p}_{k}']=(t,c,v,np.unique(g,return_inverse=True)[1],[(a,b) for _,a,b in bank])
    assert len(plans)==15
    cache={r['index']:r.get('mapped_reaction') for r in map(json.loads,open(root/'input/source_cache.jsonl'))}
    counts=Counter()
    for r in d.rows:
        mapped=cache.get(r['index'])
        reason='unmapped'
        if mapped:
            l,m,z=mapped.split('>')
            # Check atom map independently of any reported yield; keep disconnected components.
            ok=canonical(l)==canonical('.'.join(r['pair'])) and canonical(z)==r['product'] and not m
            reason='round_trip' if ok else 'different_species'
            if ok: r['prepared']=prepare(mapped)
        if reason!='round_trip': r['prepared']={'status':'review'}
        counts[reason]+=1
    checks=dict(protocol_sha256=SIG,reference=CFG['base'],verified_manifest_sha256=sha(MAN),outer_hashes=45,bank_hashes=120,**d.audit,archive=dict(counts))
    public('data_audit.json',checks)
    print(counts,flush=True)
    put('p0/input.pkl',(d.rows,d.structure,d.ids,d.y,plans))
def drfp():
    from tabular import prep_drfp
    rows=get('p0/input.pkl')[0]
    put('p1/drfp.pkl',sp.csr_matrix(prep_drfp(rows),dtype=np.float32))
def tasks(plans,nest=False,outer=True):
    for key,(tr,cal,te,g,bank) in plans.items():
        for i,(a,b) in enumerate(bank,1):
            yield key,i,a,b
            if nest:
                for j,(u,v) in enumerate(GroupKFold(2).split(a,groups=g[a]),1):
                    assert set(g[a[u]]).isdisjoint(g[a[v]]) and not set(g[b])&set(g[a])
                    yield key,i+10*j,a[u],a[v]
        if outer: yield key,0,tr,te
def top(pred,ids):
    return candidate_mask(ranks(np.asarray(pred),ids)[0],.10)
if __name__=='__main__':
    if not (P/'p0/input.pkl').exists():prep()
    if not (P/'p1/drfp.pkl').exists():drfp()
