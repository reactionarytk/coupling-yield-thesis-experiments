"""Yield-blind fixed-partner conformer sensitivity, independent of model selection."""
from geometry import *
from rdkit.Chem import rdMolDescriptors as desc
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import csv
def batch(x):
    j,k=x
    s=p[j][k];c=int(ce[j,k,0])
    _,r,m,_=data(s)
    a=m.GetAtomWithIdx(c)
    ring=[b.GetOtherAtomIdx(c) for b in a.GetBonds() if b.GetIsAromatic() and b.IsInRing()]
    h=next(n.GetIdx() for n in a.GetNeighbors() if n.GetAtomicNum() in ((5,) if k==0 else (17,35,53)))
    rw=Chem.RWMol(m);rw.RemoveBond(c,h)
    d=Chem.GetDistanceMatrix(m)[c]
    keep=[i for i in next(g for g in Chem.GetMolFrags(rw) if c in g) if 1<=d[i]<=3 and m.GetAtomWithIdx(i).GetAtomicNum()>1]
    radii=np.array([periodic.GetRvdw(m.GetAtomWithIdx(i).GetAtomicNum()) for i in keep])
    other=parts(j)[1-k]
    outrow=[]
    for seed in (524,1524):
        t=Chem.AddHs(m)
        cfg=AllChem.ETKDGv3()
        cfg.randomSeed=seed;cfg.numThreads=1;cfg.pruneRmsThresh=.3;cfg.maxIterations=35
        vals=[];confs=[]
        try:
            for q in AllChem.EmbedMultipleConfs(t,numConfs=5,params=cfg):
                if r['force_field']=='MMFF94s':
                    status=AllChem.MMFFOptimizeMolecule(t,confId=q,maxIters=1000,mmffVariant='MMFF94s')
                else:status=AllChem.UFFOptimizeMolecule(t,confId=q,maxIters=1000)
                if status:continue
                xyz=t.GetConformer(q).GetPositions()
                # Proper Kabsch alignment, same heavy atom order.
                Y=xyz[:m.GetNumAtoms()];Y=Y-Y.mean(0)
                if any(rms(Y,Z)<.3 for Z in confs):continue
                confs.append(Y)
                pts=project(xyz,c,h,ring,keep),radii
                vals.append(md([pts,other]))
        except (RuntimeError,ValueError):pass
        outrow.extend([len(vals),*(np.median(vals,axis=0) if vals else [np.nan]*2)])
    return outrow
def rms(Y,Z):
    U,_,V=np.linalg.svd(Y.T@Z)
    U[:,-1]*=np.linalg.det(U@V)
    return np.sqrt(np.mean(np.sum((Y@U@V-Z)**2,axis=1)))
if __name__=='__main__':
    read_xyz()
    with np.load(out/'features.npz') as file: idx=np.where(file['common'])[0]
    strata=defaultdict(dict)
    for j in idx:
        for k,s in enumerate(p[j]):
            state,r,m,key=data(s)
            label=(['B','L'][k],r['force_field'],['0-2','3+'][int(desc.CalcNumRotatableBonds(m)>2)])
            strata[label].setdefault(key,(j,k))
    all_rows=[];summary=[]
    for lab,group in sorted(strata.items()):
        sample=[group[h] for h in sorted(group)[:12]]
        with ThreadPoolExecutor(max_workers=2) as pool:
            arr=np.array(list(pool.map(batch,sample)))
        all_rows.extend([[*x,*v] for x,v in zip(sample,arr)])
        for name,col in [('M',1),('D',2)]:
            good=(arr[:,0]>0)&(arr[:,3]>0)
            diff=abs(arr[good,col]-arr[good,col+3])
            summary.append([*lab,name,len(group),len(sample),int(good.sum()),int(arr[:,0].sum()+arr[:,3].sum()),*(np.quantile(diff,[.5,.9,1]) if diff.size else [None]*3)])
        print(lab,len(group),int(good.sum()),flush=True)
    save('sensitivity.npz',arr=all_rows)
    with (HERE/'sensitivity.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['role','forcefield','rotors','stat','pool','sample','paired','total_conformers','delta50','delta90','delta_max']);w.writerows(summary)
