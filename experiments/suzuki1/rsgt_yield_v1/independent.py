"""Separate target-only site inference and recomputation of the atom correspondence."""
import input_audit as blind
import audit as db
from prepare_graphs import *
import pandas as pd
def deploy(pair,target):
    matches=blind.infer(pair,target)
    if len(matches)!=1:return None
    ranks=next(iter(matches))
    centers=[blind.cuts(s)[1].index(r) for s,r in zip(pair,ranks)]
    return mapping(pair,target,centers)
if __name__=='__main__':
    db.setup()
    mols,rows=read('data.pkl')
    kinds=[];ratios=[]
    for (tri,z,_),row in zip(rows,db.rows):
        result=deploy(tri[:2],tri[2]) if z is not None else None
        if z is None:kinds.append('disabled')
        elif result is None:kinds.append('no_unique_replay')
        elif result==z:kinds.append('exact')
        elif all(blind.cuts(s)[1][a]==blind.cuts(s)[1][b] for s,a,b in zip(tri,z[0],result[0])):
            kinds.append('symmetry')
        else:kinds.append('different')
        ratios.append([len(z[3]) if z else 0,len(mols[tri[-1]][0])])
    records=[]
    for k,(a,c,b,g,bank) in db.plans.items():
        flags=db.info((k,0,a,b))[b]
        valid=flags[:,2]&(np.array(kinds)[b]!='disabled')
        cnt=Counter(np.array(kinds)[b][valid])
        records.append(dict(key=k,n=len(b),learned=flags[:,0].sum(),swapped=flags[:,1].sum(),
            both_template=flags[:,2].sum(),both_verified=valid.sum(),fallback=(~valid).sum(),
            atoms_used=np.array(ratios)[b][valid,0].sum(),atoms_total=np.array(ratios)[b,1].sum(),
            **{name:cnt[name] for name in ['exact','symmetry','no_unique_replay','different']}))
    z=pd.DataFrame(records);z.to_csv('target_replay.csv',index=False)
    print(z.groupby(z.key.str[:-2]).sum(numeric_only=True).to_string())
