"""Outcome-free feasibility check for the specified target scenario. No effect on selection."""
from rsay import *
import audit as db

@lru_cache(None)
def cuts(smiles):
    m=Chem.MolFromSmiles(smiles)
    symmetry=Chem.CanonicalRankAtoms(m,breakTies=False)
    result=[]
    for bond in m.GetBonds():
        if bond.IsInRing() or bond.GetBondType()!=Chem.BondType.SINGLE:continue
        i,j=bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()
        frag=Chem.FragmentOnBonds(m,[bond.GetIdx()],dummyLabels=[(0,0)])
        parts=Chem.GetMolFrags(frag)
        if len(parts)!=2:continue
        left,right=sorted(parts,key=lambda p:i not in p)
        if j not in right:continue
        l,r=[Chem.MolFragmentToSmiles(frag,list(p),isomericSmiles=True) for p in [left,right]]
        result.append((l,r,i,j))
    return result,list(symmetry)

def infer(pair,target):
    # Consider both orientations of every non-ring single-bond cut.
    lookup=[]
    for s in pair:
        choices={}
        for x,y,i,j in cuts(s)[0]:
            choices.setdefault(x,set()).add(i)
            choices.setdefault(y,set()).add(j)
        lookup.append(choices)
    hypotheses=set()
    for x,y,_,_ in cuts(target)[0]:
        for l,r in [(x,y),(y,x)]:
            for u in lookup[0].get(l,()):
                for v in lookup[1].get(r,()):
                    hypotheses.add((cuts(pair[0])[1][u],cuts(pair[1])[1][v]))
    return hypotheses

def main():
    db.setup()
    kinds=[]
    for i,row in enumerate(db.rows):
        pair=row['role_pair']
        h=infer(pair,row['product'])
        if min(db.centers[i,:,0])<0:
            kinds.append('archive_no_pair')
            continue
        c=tuple(cuts(s)[1][j] for s,j in zip(pair,db.centers[i,:,0]))
        kinds.append('unique' if c in h and len(h)==1 else 'ambiguous' if c in h else 'not_recovered')
    rows=[]
    for k,(a,cal,b,g,bank) in db.plans.items():
        flags=db.info((k,0,a,b))[b]
        match=np.asarray(kinds)[b][flags[:,2]]
        cnt=Counter(match)
        d,z,ker,k0=get('p2/library/'+k+'-0.pkl')['main']
        rows.append(dict(key=k,n=len(b),learned=flags[:,0].sum(),swapped=flags[:,1].sum(),
                   valid=flags[:,2].sum(),fallback=(~flags[:,2]).sum(),unique=cnt['unique'],
                   ambiguous=cnt['ambiguous'],not_recovered=len(match)-cnt['unique']-cnt['ambiguous'],
                   direction=d,local=z,kernel=ker,R0kernel=k0))
    f=pd.DataFrame(rows)
    f.to_csv('input_check.csv',index=False)
    print(f.groupby(f.key.str[:-2]).sum(numeric_only=True).to_string())
if __name__=='__main__':main()
