"""Pinned Reaxtica feature function with cached molecular inference. No online name resolver."""
from pathlib import Path
import os,sys,hashlib,json,ast,argparse,io,contextlib,time
import numpy as np,pandas as pd
from rdkit import Chem
from functools import lru_cache
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
H=Path(os.environ['BENCH']);R=H.parent/'refs';D=Path(__file__).parent
def pinned(f,sha):
    b=(R/f).read_bytes()
    assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==sha
    return b
def engine():
    import qmdesc,torch
    torch.set_num_threads(1)
    with torch.serialization.safe_globals([argparse.Namespace]):
        handler=qmdesc.ReactivityDescriptorHandler()
    @lru_cache(None)
    def pred(s):
        with torch.no_grad():return handler.predict(s)
    class Cache:
        def predict(self,s):return pred(s).copy()
    source=pinned('TSEI.py','e3f7f4d6006ce77e2be751b6204ba8224f991f8c')
    t={};exec(compile(source,'pinned_TSEI','exec'),t)
    # TSEI uses only atom order, connectivity and elements. Cache identical order only.
    tsei={}
    def calc(mol,subs,i):
        if not hasattr(mol,'cachekey'):
            mol.cachekey=Chem.MolToSmiles(mol,canonical=False),tuple((a.GetSymbol(),tuple(x.GetIdx() for x in a.GetNeighbors())) for a in mol.GetAtoms())
        key=mol.cachekey,i
        if key not in tsei:tsei[key]=t['calc_TSEI'](mol,subs,i)
        return tsei[key]
    tree=ast.parse(pinned('predict_SMC_Reaxys.py','270d7dd69e12e95fdcd0ed89027d21c07b70f19b'))
    tree.body=[n for n in tree.body if (isinstance(n,ast.FunctionDef) and n.name=='get_qmdesc_SMC') or (isinstance(n,ast.Assign) and getattr(n.targets[0],'id','') in ('dielectrics','dipoles'))]
    namespace=dict(Chem=Chem,ReactivityDescriptorHandler=Cache,np=np,calc_TSEI=calc,print=lambda *a:None)
    exec(compile(tree,'pinned_Reaxys','exec'),namespace)
    return namespace['get_qmdesc_SMC'],namespace['dipoles']
# Only map unambiguous chemical entities, no latent free ligand imputation from an unknown complex.
salts={}
for cat,ion in [('potassium','[K+]'),('sodium','[Na+]'),('caesium','[Cs+]'),('cesium','[Cs+]'),('lithium','[Li+]')]:
    for an,n,s in [('carbonate',2,'O=C([O-])[O-]'),('hydroxide',1,'[OH-]'),('fluoride',1,'[F-]'),('phosphate',3,'O=P([O-])([O-])[O-]'),('acetate',1,'CC(=O)[O-]'),('hydrogencarbonate',1,'O=C(O)[O-]')]:
        salts[cat+' '+an]=s+('.'+ion)*n
alias={'cs2co3':'caesium carbonate','k2co3':'potassium carbonate','na2co3':'sodium carbonate','k3po4':'potassium phosphate','tripotassium phosphate':'potassium phosphate','trisodium phosphate':'sodium phosphate'}
sa={'water monomer':'water','methanol':'MeOH','ethyl acetate':'EAC','isopropanol':'isopropyl alcohol','dichloromethane':'DCM','ethylene glycol dimethyl ether':'1,2-dimethoxyethane'}
def one(row,supported):
    h,b,p,so,reag,lig,ct=row
    if lig=='PPh3' and any(s in ct for s in ['triphenylphosphine','triphenylphosphane','pph3']):
        sm='P(c1ccccc1)(c1ccccc1)c1ccccc1'
    elif lig=='P(cychex)3' and 'tricyclohexylphosphine' in ct:sm='P(C1CCCCC1)(C1CCCCC1)C1CCCCC1'
    else:return 'ligand'
    if 'pallad' not in ct and 'pd(' not in ct:return 'palladium'
    solvents=[sa.get(s,s) for s in so.split('; ')]
    if not set(solvents)<=supported:return 'solvent'
    bases=[]
    for token in reag.lower().split(';'):
        token=token.strip().replace('anhydrous ','').replace(' tribasic','')
        if alias.get(token,token) in salts:bases.append(salts[alias.get(token,token)])
    if not bases:return 'base'
    m=Chem.MolFromSmiles(h);q=Chem.MolFromSmiles(b)
    # Explicitly reject missing aryl reaction handles, including accidental -1 indexing.
    ac=lambda a:a.GetIsAromatic() and a.IsInRing() and a.GetAtomicNum()==6
    bor=[a for a in q.GetAtoms() if a.GetAtomicNum()==5]
    if not bor or not any(ac(v) for v in bor[-1].GetNeighbors()):return 'boron'
    if not any((a.GetAtomicNum() in [9,17,35,53] or (a.GetAtomicNum()==8 and any(v.GetAtomicNum()==16 for v in a.GetNeighbors()))) and any(ac(v) for v in a.GetNeighbors()) for a in m.GetAtoms()):return 'halide'
    return dict(h_mol=h,b_mol=b,ligand=sm,reagent=','.join(sorted(set(bases))),solvent='; '.join(solvents))
def features():
    f=H/'rea43.npy'
    if f.exists():return np.load(f)
    calc,sup=engine()
    raw=pd.read_csv(H/'private.csv',keep_default_na=False)
    z=np.load(H/'data.npz')
    x=np.full((len(raw),43),np.nan);reasons=Counter();jobs=[]
    for i in np.where(z['keep'])[0]:
        d=one(raw.iloc[i].tolist(),set(sup))
        if isinstance(d,str):reasons[d]+=1
        else:jobs.append((i,d))
    print('applicable',len(jobs),reasons,flush=True)
    ix=0
    if (H/'qm_progress.npz').exists():
        zz=np.load(H/'qm_progress.npz');x=zz['x'];ix=int(zz['ix']);reasons.update(dict(json.loads(str(zz['errors']))))
    errors=Counter()
    for j,(i,d) in enumerate(jobs):
        if j<ix:continue
        try:
            q=calc(d)
            if not np.isfinite(q).all() or q.shape!=(43,):raise ValueError()
            x[i]=q
        except Exception as er:
            errors[type(er).__name__]+=1
            if sum(errors.values())>10:raise
        if not (j+1)%200:
            print('qm',j+1,flush=True)
            np.savez(H/'qm_progress.npz',x=x,ix=j+1,errors=json.dumps(errors))
    reasons.update(errors)
    cols=np.argsort(pd.read_excel(io.BytesIO(pinned('analyzed_descriptor.xlsx','677eb2b38c23ebed1edc95f916307aa3298d637a'))).SMC_R2_Reaxys.values)[:9]
    assert cols.tolist()==[42,5,41,30,36,38,10,32,9]
    ok=np.isfinite(x).all(1)
    assert ok.sum()+sum(reasons.values())==4613
    (D/'rea_coverage.json').write_text(json.dumps(dict(n=int(sum(ok)),initial=43,selected_zero_based=cols.tolist(),first_exclusion=reasons),indent=2)+'\n')
    np.save(f,x)
    return x
def run():
    x=features();ok=np.isfinite(x).all(1)
    z=np.load(H/'data.npz');y=z['y'];ids=z['ids']
    ix=np.flatnonzero(ok);ix=ix[np.argsort(ids[ix])]
    cols=json.loads((D/'rea_coverage.json').read_text())['selected_zero_based']
    keys=json.loads((D/'splits.json').read_text())
    for k in keys:
        if k.startswith('B80'):continue
        path=H/('Rea_'+k+'.npz')
        if path.exists():continue
        if k.startswith('R90'):
            j=int(k[-1])-1
            u,v=train_test_split(ix,test_size=.2,random_state=2022+j)
            c,b=train_test_split(v,test_size=.5,random_state=2202+j)
            a=np.r_[u,c]
        else:
            part=np.load(H/('part_'+k+'.npz'))
            a,b=[p[ok[p]] for p in [part['a'],part['b']]]
        assert not set(a)&set(b)
        out={}
        for name,xx in [('Rea',x[:,cols]),('Rea43',x)]:
            model=RandomForestRegressor(oob_score=True,n_estimators=500,random_state=42,n_jobs=3)
            model.fit(xx[a],y[a]);assert len(model.estimators_)==500
            out[name]=model.predict(xx[b])
        with path.with_suffix('.part').open('wb') as h:np.savez_compressed(h,a=a,b=b,**out)
        path.with_suffix('.part').replace(path)
        print(k,len(a),len(b),flush=True)
if __name__=='__main__':run()
