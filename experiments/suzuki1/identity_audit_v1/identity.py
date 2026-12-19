"""Local Suzuki1 identity audit. No outcome-dependent identity decisions. Run on trusted 524 inputs."""
import os,csv,json,sys,hashlib,re,itertools
from pathlib import Path
from collections import Counter,defaultdict
from functools import lru_cache
from rdkit import Chem, RDLogger,rdBase
import numpy as np
D=Path(__file__).resolve().parent
W=Path(os.environ['IDENTITY_PRIVATE']).resolve()
assert D.parents[2] not in W.parents and D.parents[2]!=W
W.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(D.parent/'paired_geometry_v1'))
import geometry as gm
RDLogger.DisableLog('rdApp.*')
P=gm.root/'suzuki1/input'
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
def sig(m,stereo=True):
    n=Chem.Mol(m)
    if not stereo:Chem.RemoveStereochemistry(n)
    n.UpdatePropertyCache(strict=False)
    return Chem.MolToSmiles(n,isomericSmiles=True)
@lru_cache(None)
def parse(s):
    m=Chem.MolFromSmiles(s)
    ok=m is not None
    if not ok:
        m=Chem.MolFromSmiles(s,sanitize=False)
        if m is None: raise ValueError('Unreadable connectivity')
        m.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(m,sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES,catchErrors=True)
        m=Chem.RemoveHs(m,sanitize=False)
        m.UpdatePropertyCache(strict=False)
    for a in m.GetAtoms():a.SetAtomMapNum(0)
    return m,ok
def pieces(m):
    return Chem.GetMolFrags(m,asMols=True,sanitizeFrags=False)
def organic(m):
    return max(pieces(m),key=lambda f:(sum(a.GetAtomicNum()==6 for a in f.GetAtoms()),f.GetNumHeavyAtoms(),sig(f)))
def same_field(lhs,rhs):
    a,b=parse(lhs)[0],parse(rhs)[0]
    if sig(a)==sig(b):return 'same'
    if sig(a,False)==sig(b,False):return 'stereo'
    return 'different'
def handles(m):
    for b in m.GetBonds():
        if b.IsInRing() or b.GetBondType()!=Chem.BondType.SINGLE:continue
        for a,u in [(b.GetBeginAtom(),b.GetEndAtom()),(b.GetEndAtom(),b.GetBeginAtom())]:
            if a.GetAtomicNum()!=6:continue
            z=u.GetAtomicNum()
            tag=u.GetSymbol()
            if z==8 and any(v.GetAtomicNum()==16 and sum(w.GetAtomicNum()==8 for w in v.GetNeighbors())>=3 for v in u.GetNeighbors()):
                tag='OSO2'
            if z in (5,9,17,35,53) or tag=='OSO2':
                yield (a.GetIdx(),u.GetIdx(),tag,'ar' if a.GetIsAromatic() else str(a.GetHybridization()))
def join(m,n,i,j):
    mol=Chem.RWMol(Chem.CombineMols(m,n))
    offset=m.GetNumAtoms()
    mol.RemoveBond(i[0],i[1]);mol.RemoveBond(offset+j[0],offset+j[1])
    mol.AddBond(i[0],offset+j[0],Chem.BondType.SINGLE)
    mapping=[]
    fragments=Chem.GetMolFrags(mol,asMols=True,sanitizeFrags=False,fragsMolAtomMapping=mapping)
    keep=next(f for f,inds in zip(fragments,mapping) if i[0] in inds)
    keep.UpdatePropertyCache(strict=False)
    ok=Chem.SanitizeMol(keep,catchErrors=True)==Chem.SanitizeFlags.SANITIZE_NONE
    if ok:Chem.AssignStereochemistry(keep,cleanIt=True,force=True)
    return keep,ok
def cb_count(m):return sum(h[2]=='B' for h in handles(m))
def classify(s,t,u):
    (a,oa),(b,ob),(p,op)=map(parse,(s,t,u))
    q=organic(p)
    stereo,top=sig(q),sig(q,False)
    best=0;hits=[];possible=set();modes=set()
    for side,(m,n) in enumerate(((a,b),(b,a))):
        for i,j in itertools.product(handles(m),handles(n)):
            if i[2]!='B' or j[2]=='B':continue
            possible.add(j[2])
            gen,ok=join(m,n,i,j)
            val=2 if sig(gen)==stereo else 1 if sig(gen,False)==top else 0
            if val>best:best=val;hits=[];modes=set()
            if val and val==best:
                hits.append((side,i[0],j[0],j[2],i[3]+'-'+j[3],ok))
                modes.add(j[2])
    main=bool(modes&{'Cl','Br','I'})
    if not best:grade='no_match' if possible else 'no_pair'
    elif not main:grade='alternate'
    elif not (oa and ob and op and any(v[5] for v in hits)):grade='relaxed'
    elif best==1:grade='stereo_check'
    else:grade='exact'
    return dict(grade=grade,match=best,parse_ok=int(oa and ob and op),parse_fail='/'.join(k for k,v in zip(['R1','R2','P'],[oa,ob,op]) if not v),
        possible='/'.join(sorted(possible)),handle='/'.join(sorted(modes)),centres='/'.join(sorted({x[4] for x in hits})),
        n_solutions=len(hits),both_boron=int(cb_count(a)>0 and cb_count(b)>0),multifragment=int(any(len(pieces(x))>1 for x in (a,b,p))),
        product_multifragment=int(len(pieces(p))>1))
def mapped(s):
    if not s:return 'no_mapping'
    try:
        rs,_,ps=s.split('>')
        rm,pm=[Chem.MolFromSmiles(x,sanitize=False) for x in [rs,ps]]
        src={};idx={}
        for k,inds in enumerate(Chem.GetMolFrags(rm)):
            for j in inds:
                a=rm.GetAtomWithIdx(j);i=a.GetAtomMapNum()
                if i>0:
                    if i in src:return 'non_unique'
                    src[i]=a;idx[i]=k
        retained={a.GetAtomMapNum() for a in pm.GetAtoms() if a.GetAtomMapNum()}
        cross=good=0
        for b in pm.GetBonds():
            a,c=b.GetBeginAtom(),b.GetEndAtom()
            x,z=a.GetAtomMapNum(),c.GetAtomMapNum()
            if x not in src or z not in src or idx[x]==idx[z]:continue
            cross+=1
            if any(v.GetAtomicNum()!=6 for v in [a,c,src[x],src[z]]) or b.GetBondType()!=Chem.BondType.SINGLE:continue
            def lost(k):return {v.GetAtomicNum() for v in src[k].GetNeighbors() if v.GetAtomMapNum() not in retained}
            u,v=lost(x),lost(z)
            if (5 in u and v&{9,17,35,53}) or (5 in v and u&{9,17,35,53}):good+=1
        return 'one_CB_CX' if good==cross==1 else 'complex_CB_CX' if good else 'other_cross' if cross else 'no_cross'
    except (ValueError,AttributeError,RuntimeError,TypeError):return 'unreadable'
def audit():
    for name,h in gm.audit['input_sha256'].items():assert digest(P/name)==h
    raw=list(csv.DictReader((P/'suzuki1.csv').open(encoding='utf-8-sig',newline='')))
    history=defaultdict(list)
    for line in (P/'source_cache.jsonl').open(encoding='utf-8-sig'):
        s=json.loads(line);history[s['index']].append(s)
        assert raw[s['index']-1]==s['source_row']
    lookup={int(i):j for j,i in enumerate(gm.ids)}
    assert len(raw)==4684 and len(lookup)==4627
    tab=[]
    for i,r in enumerate(raw,1):
        s,t,u=[r[k] for k in ('Reactant1','Reactant2','Product1')]
        a,_,c=r['Reaction'].split('>')
        j=lookup.get(i)
        rec=next((q for q in history[i] if q['status']=='succeeded'),history[i][-1] if history[i] else {})
        row=dict(record=i,csv_line=i+1,in_model=int(j is not None),technical=rec.get('status','missing'),mapping=mapped(rec.get('mapped_reaction')),
            reactant_agreement=same_field(a,s+'.'+t),product_agreement=same_field(c,u),**classify(s,t,u))
        row['model_input']='-';row['model_grade']='-'
        if j is not None:
            z=gm.rows[j];sa,sb=z['role_pair'];sp=z['product']
            assert i==z['index'] and abs(float(r['Yield (numerical)'])-gm.y[j])<1e-7
            eq=[same_field(s+'.'+t,sa+'.'+sb),same_field(u,sp)]
            row['model_input']='different' if 'different' in eq else 'stereo' if 'stereo' in eq else 'same'
            row['model_grade']=row['grade'] if row['model_input']=='same' else classify(sa,sb,sp)['grade']
        tab.append(row)
    assert sum(x['technical']=='succeeded' for x in tab)==4610
    write(W/'audit.csv',tab)
    for k in tab[0]:
        if k not in ('record','csv_line'):print(k,Counter(x[k] for x in tab).most_common(13))
if __name__=='__main__': audit()
