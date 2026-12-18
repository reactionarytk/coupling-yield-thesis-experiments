"""Independent synthetic perturbations; no held-out outcomes. No writes to molecules."""
from geometry import *
from itertools import combinations
def audit_faults():
    counts=Counter()
    for s in sorted(set(t for pair in p for t in pair)):
        state,r,m,key=data(s)
        if state<0:continue
        counts['success']+=1
        # Check every heavy-atom bond length against a broad deterministic covalent-radii band.
        bonds=np.array([(b.GetBeginAtomIdx(),b.GetEndAtomIdx()) for b in m.GetBonds()],int)
        if not bonds.size:continue
        i,j=bonds.T
        rad=np.array([periodic.GetRcovalent(a.GetAtomicNum()) for a in m.GetAtoms()])
        def plausible(xyz):
            ratio=np.linalg.norm(xyz[i]-xyz[j],axis=1)/(rad[i]+rad[j])
            return bool(((ratio>=.70)&(ratio<=1.35)).all())
        xyz=np.asarray(r['xyz']).copy()
        if not plausible(xyz):
            counts['source_flagged']+=1
            continue
        ranks=Chem.CanonicalRankAtoms(m,breakTies=False)
        carbon=[a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum()==6]
        cand=[(i0,j0) for i0,j0 in combinations(carbon,2) if ranks[i0]!=ranks[j0]]
        if not cand:continue
        a,b=cand[int(key[:12],16)%len(cand)]
        band='adjacent' if m.GetBondBetweenAtoms(a,b) else 'other'
        counts[band+'_n']+=1
        # Only the coordinate rows change; elemental inventory and the electronic fields stay intact.
        xyz[[a,b]]=xyz[[b,a]]
        counts[band+'_detected']+=int(not plausible(xyz))
        assert r['symbols'][a]==r['symbols'][b]
        if r['q'][a]!=r['q'][b]:
            counts['charge_only_swaps']+=1
            # Negative control: this geometric rule has no access to charge-row identity.
            counts['charge_only_detected']+=int(not plausible(np.asarray(r['xyz'])))
    export(HERE/'faults.json',dict(description='Exploratory artificial row swaps, one per eligible original molecule. No verified natural labels. Baseline checks of array sizes and symbols cannot distinguish these swaps. No changes applied to predictors.',band=[.70,1.35],counts=counts))
    print(counts)
if __name__=='__main__':audit_faults()
