from rsay import *
from rdkit.Chem import AllChem
from quantum_descriptors import molecule,symbols
ROOT=Path(os.environ["RSG"])
def path(s):
    return ROOT/'xyz'/(sha(s)+'.pkl')
def create(s):
    p=path(s)
    if p.exists(): return
    t=time.time()
    m=Chem.AddHs(molecule(s))
    d=dict(status='failed')
    if len(Chem.GetMolFrags(m))==1:
        try:
            param=AllChem.ETKDGv3()
            param.randomSeed=524
            param.numThreads=1
            if AllChem.EmbedMolecule(m,param)<0:
                param.useRandomCoords=True
                AllChem.EmbedMolecule(m,param)
            if m.GetNumConformers():
                if AllChem.MMFFHasAllMoleculeParams(m):
                    status='MMFF94s'
                    code=AllChem.MMFFOptimizeMolecule(m,mmffVariant=status,maxIters=180)
                elif AllChem.UFFHasAllMoleculeParams(m):
                    status='UFF'
                    code=AllChem.UFFOptimizeMolecule(m,maxIters=180)
                else: status,code='ETKDG',None
                d=dict(xyz=m.GetConformer().GetPositions(),symbols=symbols(m),status=status,code=code)
        except (RuntimeError,ValueError):pass
    d['sec']=time.time()-t
    temp=p.with_suffix('.tmp')
    temp.write_bytes(pickle.dumps(d))
    temp.replace(p)
if __name__=='__main__':
    rows=get('p0/input.pkl')[0]
    (ROOT/'xyz').mkdir(parents=True,exist_ok=True)
    products=sorted({r['product'] for r in rows}-{s for r in rows for s in r['pair']})
    print('new targets',len(products),flush=True)
    parallel(create,products)
