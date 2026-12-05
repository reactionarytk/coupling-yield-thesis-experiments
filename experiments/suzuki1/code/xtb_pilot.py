"""Check GFN2-xTB single-point descriptors against site and permutation controls."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from cohort import RESULTS, load_rows, splits
from tabular import fixed_features, physicochem, predict_fit
from test_role_site_yield import fingerprint, vector

from shutil import which

BIN = Path(os.environ.get("SUZUKI1_XTB_BIN") or which("xtb") or "xtb").resolve()
WORK = RESULTS / "xtb_work"

ELEMENTS = frozenset((1,5,6,7,8,9,14,15,16,17,35,53))


def eligible(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return mol.GetNumHeavyAtoms()<=28 and Chem.GetFormalCharge(mol)==0 and all(
        a.GetAtomicNum() in ELEMENTS and a.GetNumRadicalElectrons()==0 for a in mol.GetAtoms())


def compute(smiles):
    cache = WORK/(sha256(smiles.encode()).hexdigest()[:24]+".json")
    if cache.exists():
        return smiles,json.loads(cache.read_text(encoding="utf-8"))
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    pars = AllChem.ETKDGv3()
    pars.randomSeed = 524
    pars.numThreads = 1
    if AllChem.EmbedMolecule(m,pars)<0:
        return smiles,{"status":"embed_failed"}
    if AllChem.UFFHasAllMoleculeParams(m):
        AllChem.UFFOptimizeMolecule(m,maxIters=250)
    env = dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    env["Path"] = str(BIN.parent)+os.pathsep+env.get("Path","")
    result = {"status":"failed"}
    with TemporaryDirectory(dir=WORK.resolve()) as tmp:
        root = Path(tmp)
        (root/"molecule.xyz").write_text(Chem.MolToXYZBlock(m),encoding="ascii")
        try:
            proc = subprocess.run([str(BIN),"molecule.xyz","--gfn","2","--sp","--wbo","--parallel","1"],
                                  cwd=tmp,env=env,capture_output=True,timeout=40)
            charge_path,bond_path = root/"charges",root/"wbo"
            if proc.returncode==0 and charge_path.is_file() and bond_path.is_file():
                q = [float(x) for x in charge_path.read_text().split()]
                bonds = [(int(i)-1,int(j)-1,float(v)) for i,j,v in
                         (line.split() for line in bond_path.read_text().splitlines() if line.strip())]
                if len(q)==m.GetNumAtoms() and np.isfinite(q).all():
                    result = {"status":"ok","q":q,"bonds":bonds,
                              "xyz":m.GetConformer().GetPositions().tolist()}
            else:
                result["returncode"] = proc.returncode
        except subprocess.TimeoutExpired:
            result["status"] = "timeout"
    cache.write_text(json.dumps(result),encoding="utf-8")
    return smiles,result


def local(cache,smiles,center):
    m = Chem.MolFromSmiles(smiles)
    d = cache[smiles]
    direction = {i if j==center else j:v for i,j,v in d["bonds"] if i==center or j==center}
    ns = [a.GetIdx() for a in m.GetAtomWithIdx(center).GetNeighbors()]
    q = np.asarray(d["q"])
    geometry = np.linalg.norm(np.asarray(d["xyz"])[ns]-np.asarray(d["xyz"])[center],axis=1)
    return [q[center],np.mean(q[ns]),np.std(q[ns]),sum(direction.get(i,0) for i in ns),
            max((direction.get(i,0) for i in ns),default=0),geometry.mean(),geometry.std()]


def main():
    if not BIN.is_file():
        raise FileNotFoundError("Set SUZUKI1_XTB_BIN or put xtb on PATH")
    WORK.mkdir(parents=True, exist_ok=True)
    RDLogger.DisableLog("rdApp.*")
    rows = load_rows()
    y = np.array([r["y"] for r in rows])
    folds = list(splits(rows,"product_scaffold"))
    roles = {f:json.loads((RESULTS/f"roles_product_scaffold_{f}.json").read_text(encoding="utf-8"))
             for f,_,_,_ in folds}
    rng = np.random.default_rng(524)
    chosen = {}
    for f,_,test,_ in folds:
        items = [i for i in test if all(roles[k][str(i)]["site_status"]=="matched_control" for k in roles)
                 and all(eligible(sm) for sm in rows[i]["pair"])]
        for high in (False,True):
            sample = [i for i in items if bool(y[i]>=80)==high]
            selection = rng.choice(sample, size=min(len(sample),12), replace=False)
            chosen.update({int(i):f for i in selection})
    entries = sorted({sm for i in chosen for sm in rows[i]["pair"]})
    with ThreadPoolExecutor(max_workers=4) as pool:
        cache = dict(pool.map(compute, entries))
    keep = {i:f for i,f in chosen.items() if all(cache[s]["status"]=="ok" for s in rows[i]["pair"])}
    fixed = np.stack([np.concatenate([vector(fingerprint(s)) for s in (*r["role_pair"],r["product"])]) for r in rows])
    details = []
    for f,_,_,_ in folds:
        train = np.array([i for i,v in keep.items() if v!=f])
        test = np.array([i for i,v in keep.items() if v==f])
        indices = np.r_[train,test]
        a,b = np.arange(len(train)),np.arange(len(train),len(indices))
        inputs = fixed_features(rows,train,test,fixed)
        phys = np.asarray([np.concatenate([physicochem(s) for s in (*rows[i]["role_pair"],rows[i]["product"])])
                           for i in indices])
        def numeric(block):
            return csr_matrix(StandardScaler().fit(block[a]).transform(block))
        base = hstack([inputs,numeric(phys)],format="csr")
        attrs = {}
        for col in ("correct","wrong"):
            props = []
            for i in indices:
                r = roles[f][str(i)]
                props.append([val for s in rows[i]["role_pair"]
                              for val in local(cache,s,r[col][r["pair"].index(s)])])
            attrs[col] = np.asarray(props)
        permuted = attrs["correct"].copy()
        permuted[a],permuted[b] = rng.permutation(permuted[a]), rng.permutation(permuted[b])
        outputs = {"rdkit":base,**{key:hstack([base,numeric(value)],format="csr")
                                  for key,value in {**attrs,"permuted":permuted}.items()}}
        details.append(pd.DataFrame(dict(fold=f,group=[rows[i]["scaffold"] for i in test],
                                         reaction_id=[rows[i]["reaction_id"] for i in test],y=y[test],
                                         **{name:predict_fit(Ridge(alpha=20,solver="lsqr"),x,y[indices],a,b)
                                            for name,x in outputs.items()})))
    out = pd.concat(details,ignore_index=True)
    out.to_csv(RESULTS/"xtb_matched_pilot.csv",index=False)
    audit = dict(n_requested=len(chosen),n_molecules=len(entries),n_molecular_success=sum(v["status"]=="ok" for v in cache.values()),
                 n_matched_test=len(keep),n_high=sum(int(y[i]>=80) for i in keep),
                 metrics={n:float(np.abs(out[n]-out.y).mean()) for n in ("rdkit","correct","wrong","permuted")})
    (RESULTS/"xtb_pilot_summary.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    print(audit)


if __name__=="__main__":
    main()
