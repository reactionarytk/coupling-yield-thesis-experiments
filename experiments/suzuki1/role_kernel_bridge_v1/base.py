import sys,os,time,hashlib,json,csv
from collections import Counter
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
O=Path(os.environ['BRIDGE_ROOT']).resolve()
assert D.parents[2] not in O.parents and O!=D.parents[2]
sys.path[:0]=[str(D.parent/'transfer_decision_v2'),str(D.parent/'identity_audit_v1'),str(D.parents[2]/'chapter-02'/'code'/'role-alignment')]
import fit_td as td
from fit_td import st,gm,ids,read,digest,checks
import identity as geo
from rdkit import Chem,RDLogger
RDLogger.DisableLog('rdApp.*')
import role_alignment as ra
from functools import lru_cache
from semantic_adapter import reference_roles
from parent_induction import training_rows,discover,derive_parent,make_package
from semantic_adapter import freeze_adapter
from prototype_alignment import assign_endpoint_pair
from rdkit import rdBase
from scipy import sparse
splits=['recipe','product_scaffold','boryl_unseen','leaving_unseen','block','random']
keys=[f'{p}_{i}' for p in splits for i in range(1,6)]
assert set(keys)==set(td.spl) and td.sign==read(td.D/'lock.json')['signature']
assert digest(gm.root/'suzuki1/input/suzuki1.csv')==gm.audit['input_sha256']['suzuki1.csv']
def sha(*args):return hashlib.sha256(''.join(args).encode('utf8')).hexdigest()
def save(f,x):
    tmp=f.with_suffix('.part')
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=1,allow_nan=False,default=lambda a:a.item()),'utf8')
    tmp.replace(f)
def npz(f,**data):
    tmp=f.with_suffix('.part')
    with tmp.open('wb') as h:np.savez_compressed(h,**data)
    tmp.replace(f)
def table(f,data):
    with f.open('w',encoding='utf8',newline='') as h:
        w=csv.DictWriter(h,list(data[0]),lineterminator='\n')
        w.writeheader();w.writerows(data)
def orient(row,pair):
    slots=tuple(row['role_pair'])
    if len(set(slots))<2:return 0
    if tuple(pair)==slots:return 1
    if tuple(pair)==slots[::-1]:return -1
    return 0
def ordered(row):
    return tuple(row['role_pair'])
def mark(m,b):
    f=Chem.FragmentOnBonds(m,[b.GetIdx()],dummyLabels=[(0,0)])
    return tuple(Chem.MolFragmentToSmiles(f,list(s),isomericSmiles=True) for s in Chem.GetMolFrags(f) if max(s)>=m.GetNumAtoms())
@lru_cache(None)
def source(s):
    m=Chem.MolFromSmiles(s)
    ranks=Chem.CanonicalRankAtoms(m,breakTies=False)
    opts=[]
    for h in geo.handles(m):
        if h[2] not in ('B','Cl','Br','I'):continue
        bond=m.GetBondBetweenAtoms(h[0],h[1])
        f=Chem.FragmentOnBonds(m,[bond.GetIdx()],dummyLabels=[(0,0)])
        kept=next(t for t in Chem.GetMolFrags(f) if h[0] in t)
        opts.append((h,ranks[h[0]],Chem.MolFragmentToSmiles(f,list(kept),isomericSmiles=True)))
    return m,ranks,opts
def replay(row):
    a,b=ordered(row)
    p=geo.organic(geo.parse(row['product'])[0])
    target=geo.sig(p)
    hypotheses=set()
    candidates=[]
    for j,(s,t) in enumerate(((a,b),(b,a))):
        m,_,left=source(s);n,_,right=source(t)
        for i,ci,si in left:
            if i[2]!='B':continue
            for l,cl,sl in right:
                if l[2]=='B':continue
                generated,valid=geo.join(m,n,i,l)
                if valid and geo.sig(generated)==target:
                    candidates.append(((1,ci,cl) if j==0 else (-1,cl,ci),tuple(sorted((si,sl)))))
    if candidates:
        for bond in p.GetBonds():
            if bond.IsInRing() or bond.GetBondType()!=Chem.BondType.SINGLE:continue
            if any(x.GetAtomicNum()!=6 for x in (bond.GetBeginAtom(),bond.GetEndAtom())):continue
            fragments=tuple(sorted(mark(p,bond)))
            for hyp,parts in candidates:
                if fragments==parts:hypotheses.add(hyp)
    if len(hypotheses)!=1:return (0,-1,-1,len(candidates),len(hypotheses))
    return (*next(iter(hypotheses)),len(candidates),1)
def audit():
    import platform
    n=len(ids); keep=td.co.keep
    assert len(set(ids))==n==4627 and keep.sum()==4613
    details=[];review=Counter();tic=time.perf_counter()
    for i,row in enumerate(gm.rows):
        if not keep[i]:details.append([0,-1,-1,0,0,0,0,0]);continue
        side,u,v,nf,nr=replay(row)
        prep=row['prepared']
        valid=prep['status']=='prepared'
        if valid:
            valid=bool(orient(row,[z['canonical_smiles'] for z in prep['endpoints']]) and
                     ra.structure_key(Chem.MolFromSmiles(prep['source_product']))==row['product'])
        equal=bool(valid and side and min(gm.ce[i,:,0])>=0 and
                   tuple(source(s)[1][int(j)] for s,j in zip(ordered(row),gm.ce[i,:,0]))==(u,v))
        inp=orient(row,row['input_pair'])
        assert inp
        details.append([side,u,v,nf,nr,int(valid),int(equal),inp])
        if i%1000==0:print('graph replay',i,flush=True)
    a=np.array(details,dtype=np.int32)
    npz(O/'adapter.npz',idx=ids,flags=a)
    rows=[]
    for key in keys:
        u,c,b,g,cv=checks(key)
        assert all(keep[np.r_[u,c,b]]) and len(set(np.r_[u,c,b]))==len(u)+len(c)+len(b)
        rows.append(dict(split=key[:-2],fold=key[-1],fit=len(u),reserved=len(c),test=len(b),test_groups=len(set(g[b])),inner=len(cv),
                         novel_scaffold=sum(~np.isin(st.scf[b],st.scf[u])),novel_condition=sum(~np.isin(st.recipe[b],st.recipe[u])),
                         both_unseen=sum(~np.isin(st.scf[b],st.scf[u])&~np.isin(st.recipe[b],st.recipe[u]))))
    table(D/'partitions.csv',rows)
    for p in splits:
        bb=np.concatenate([checks(k)[2] for k in keys if k[:-2]==p])
        assert len(bb)==len(set(bb))==(4609 if 'unseen' in p else 4613)
    pairs=Counter(st.paircode[keep])
    assert list(ids)==[r['index'] for r in gm.rows]
    code=Path(ra.__file__).parent
    obj=dict(n=n,clean=int(keep.sum()),single=int(td.co.single.sum()),ambiguous=sum(not row['unambiguous_boron'] for i,row in enumerate(gm.rows) if keep[i]),
        pairs=len(pairs),singletons=sum(v==1 for v in pairs.values()),recipes=len(set(st.recipe[keep])),pair_recipe=len(set(zip(st.paircode[keep],st.recipe[keep]))),
        prepared=sum(a[:,5]),forward=sum(a[:,3]>0),unique_bidirectional=sum(a[:,4]==1),both=sum((a[:,4]==1)&(a[:,5]>0)),site_agrees=sum(a[:,6]),
        lock=digest(O/'adapter.npz'),ids=gm.sha(ids),splits=digest(td.src/'splits.json'),cohort=td.sign,
        overlap=0,inner=120,outer=30,src=digest(Path(__file__)),versions=[platform.python_version(),np.__version__,rdBase.rdkitVersion],
        role_code={f.name:digest(f) for f in sorted(code.glob('*.py'))},replay_sec=round(time.perf_counter()-tic,2))
    save(D/'audit.json',obj)
    print({k:v for k,v in obj.items() if type(v)!=str and k!='role_code'})
def load():
    j=read(D/'audit.json')
    assert j['src']==digest(Path(__file__)) and j['lock']==digest(O/'adapter.npz') and j['splits']==digest(td.src/'splits.json')
    assert all(digest(Path(ra.__file__).parent/n)==h for n,h in j['role_code'].items())
    with np.load(O/'adapter.npz') as f:
        assert np.array_equal(f['idx'],ids)
        return f['flags']
if __name__=='__main__':audit()
