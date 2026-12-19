"""Second independent check with rooted fragment pairs, recoupling and alternate encodings."""
from identity import *
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem import rdMolDescriptors
from rdkit import Chem
def cut(m,i,j):
    b=m.GetBondBetweenAtoms(i,j)
    f=Chem.FragmentOnBonds(m,[b.GetIdx()],dummyLabels=[(0,0)])
    mp=[]
    chunks=Chem.GetMolFrags(f,asMols=True,sanitizeFrags=False,fragsMolAtomMapping=mp)
    return tuple(sig(next(g for g,ix in zip(chunks,mp) if k in ix)) for k in [i,j])
def reverse(s,t,u):
    # Clip reactant C-B and C-X bonds independently. An exact candidate must also have
    # a product C-C cut with the same two rooted fragments, in either order.
    a,b,z=[parse(x)[0] for x in (s,t,u)]
    z=organic(z)
    left=set()
    for m,n in [(a,b),(b,a)]:
        for i,j in itertools.product(handles(m),handles(n)):
            if i[2]=='B' and j[2] in ('Cl','Br','I'):
                left.add(tuple(sorted([cut(m,*i[:2])[0],cut(n,*j[:2])[0]])))
    for bond in z.GetBonds():
        if bond.IsInRing() or bond.GetBondType()!=Chem.BondType.SINGLE:continue
        if all(x.GetAtomicNum()==6 for x in [bond.GetBeginAtom(),bond.GetEndAtom()]):
            if tuple(sorted(cut(z,bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()))) in left:return True
    return False
def variants(m,n):
    for a,b in [(m,n),(n,m)]:
        for i,j in itertools.product(handles(a),handles(b)):
            if i[2]=='B' and j[2] in ('Cl','Br','I'):
                g,ok=join(a,b,i,j)
                if ok:yield g
def archived(j):
    a,b=gm.rows[j]['role_pair']
    i,k=map(int,gm.ce[j,:,0])
    if min(i,k)<0:return 'unavailable'
    m,n=parse(a)[0],parse(b)[0]
    q=sig(organic(parse(gm.rows[j]['product'])[0]),False)
    c=0
    for x,y in itertools.product(handles(m),handles(n)):
        if x[0]==i and y[0]==k and x[2]=='B' and y[2] in ('Cl','Br','I'):
            c+=1
            if sig(join(m,n,x,y)[0],False)==q:return 'reproduced'
    return 'wrong_product' if c else 'no_CB_CX_at_pair'
def radical(m):
    # Hypothetical repair only. No replacement of original inputs.
    for b in m.GetBonds():
        if b.GetBondType()==Chem.BondType.SINGLE and all(a.GetNumRadicalElectrons()==1 and a.GetAtomicNum()==6 for a in (b.GetBeginAtom(),b.GetEndAtom())):
            t=Chem.RWMol(m);d=t.GetBondWithIdx(b.GetIdx());d.SetBondType(Chem.BondType.DOUBLE)
            for a in (d.GetBeginAtom(),d.GetEndAtom()):a.SetNumRadicalElectrons(0)
            if not Chem.SanitizeMol(t,catchErrors=True):yield t
def taut(m):
    t=Chem.Mol(m)
    Chem.RemoveStereochemistry(t)
    return sig(rdMolStandardize.TautomerEnumerator().Canonicalize(t),False)
def composition(m):
    return Counter(a.GetAtomicNum() for a in m.GetAtoms() if a.GetAtomicNum()>1)
def extra(a,b,q,ok):
    target=sig(q,False)
    forms=list(variants(a,b))
    if not ok:return 'valence_and_connectivity_review'
    if not forms:return 'no_transferable_CB'
    for m in forms:
        for n in (a,b):
            for v in variants(m,n):
                if sig(v,False)==target:return 'double'
    for m in forms:
        if any(sig(t,False)==target for t in radical(m)):return 'radical_bond'
        if composition(m)==composition(q):
            if taut(m)==taut(q):return 'tautomer'
            if sig(m,False)==target:return 'single'
    if any(composition(m)==composition(q) for m in forms):return 'isomer'
    return 'atom_difference'
def counts(m):
    return str(sum(b.GetStereo()!=Chem.BondStereo.STEREONONE for b in m.GetBonds()))+'/'+str(sum(a.GetChiralTag()!=Chem.ChiralType.CHI_UNSPECIFIED for a in m.GetAtoms()))
def run():
    raw=list(csv.DictReader((P/'suzuki1.csv').open(encoding='utf-8-sig',newline='')))
    tab=list(csv.DictReader((W/'audit.csv').open(encoding='utf-8-sig')))
    lookup={int(i):j for j,i in enumerate(gm.ids)}
    qs=defaultdict(list)
    for i,r in enumerate(raw,1):qs[sig(organic(parse(r['Product1'])[0]),False)].append(i)
    for i,(t,r) in enumerate(zip(tab,raw),1):
        assert int(t['record'])==i
        a,b,q=[parse(r[k])[0] for k in ('Reactant1','Reactant2','Product1')]
        t['site_replay']=archived(lookup[i]) if i in lookup else '-'
        t['other_candidate']=''
        g=t['grade']
        if g=='stereo_check':
            if reverse(*(r[k] for k in ('Reactant1','Reactant2','Product1'))):g='stereo_recovered'
            else:t['stereo_counts']=counts(a)+'+'+counts(b)+'->'+counts(q)
        elif t['match']=='0':
            g=extra(a,b,organic(q),t['parse_ok']=='1')
            if g=='isomer':
                t['other_candidate']='/'.join(map(str,sorted({j for m in variants(a,b) for j in qs[sig(m,False)]})))
        t.setdefault('stereo_counts','')
        t['finding']=g
        t['reaction_multi_product']=int('.' in r['Reaction'].split('>')[-1])
        t['reaction_multi_input']=int(r['Reaction'].split('>')[0].count('.')>1)
        t['radical_input']=int(any(x.GetNumRadicalElectrons() for m in (a,b,q) for x in m.GetAtoms()))
    assert len(tab)==len(raw)==4684
    write(W/'refined.csv',tab)
    print(Counter((t['finding'],t['in_model']) for t in tab))
    print(Counter((t['finding'],t['site_replay']) for t in tab))
    print(Counter(t['stereo_counts'] for t in tab))
    print(Counter(t['radical_input'] for t in tab))
    print([(t['record'],t['finding'],t['other_candidate']) for t in tab if t['match']=='0' and t['finding']!='double'])
if __name__=='__main__':run()
