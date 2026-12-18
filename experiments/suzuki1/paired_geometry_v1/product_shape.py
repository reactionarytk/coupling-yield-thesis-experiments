"""Product-only reference: one reproducible hydrogen-suppressed ETKDGv3 geometry; no yield."""
import numpy as np
from geometry import rows, out, Chem, AllChem, ids, save, digest, HERE, export
from rdkit.Chem import rdMolDescriptors as desc
from concurrent.futures import ThreadPoolExecutor
def shape(s):
    m=Chem.MolFromSmiles(s)
    ps=AllChem.ETKDGv3()
    ps.randomSeed=524
    ps.numThreads=1
    ps.maxIterations=10
    try:
        if AllChem.EmbedMolecule(m,ps)<0:return None
        xyz=m.GetConformer().GetPositions()
        vd=Chem.GetPeriodicTable()
        radii=np.array([vd.GetRvdw(a.GetAtomicNum()) for a in m.GetAtoms()])
        contacts=[]
        for b in m.GetBonds():
            i,j=b.GetBeginAtomIdx(),b.GetEndAtomIdx()
            if b.IsInRing() or b.GetBondType()!=Chem.BondType.SINGLE or not all(m.GetAtomWithIdx(k).GetIsAromatic() for k in [i,j]):continue
            pair=[]
            for a,k in ((i,j),(j,i)):
                shell={a}; done={a,k}
                for r in range(3):
                    shell={u.GetIdx() for t in shell for u in m.GetAtomWithIdx(t).GetNeighbors()}-done
                    done.update(shell)
                pair.append(sorted(done-{a,k}))
            l,r=pair
            sep=np.linalg.norm(xyz[l,None,:]-xyz[r],axis=2)
            contacts.append(float(np.maximum(0,1-sep/(radii[l,None]+radii[r])).sum()))
        a=np.array([desc.CalcNPR1(m),desc.CalcNPR2(m),desc.CalcRadiusOfGyration(m),
                    desc.CalcAsphericity(m),len(contacts),np.mean(contacts or [0]),max(contacts or [0])])
        return a if np.isfinite(a).all() else None
    except (ValueError,RuntimeError):return None
if __name__=='__main__':
    with np.load(out/'features.npz') as z: idx=np.flatnonzero(z['common'])
    vals=np.full((len(ids),7),np.nan)
    batches=np.array_split(idx,32)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for number,j in enumerate(batches):
            path='target_batch_%02d.npz'%number
            if not (out/path).exists():
                for k,val in zip(j,pool.map(shape,[rows[k]['product'] for k in j])):
                    if val is not None:vals[k]=val
                save(path,idx=j,values=vals[j])
            else:
                with np.load(out/path) as ar:
                    assert np.array_equal(j,ar['idx'])
                    vals[j]=ar['values']
            print(number,'/32',np.isfinite(vals[:,0]).sum(),flush=True)
    save('target.npz',idx=ids,values=vals)
    export(HERE/'product_quality.json',dict(attempts=len(idx),available=int(np.isfinite(vals[:,0]).sum()),sha256=digest(out/'target.npz')))
