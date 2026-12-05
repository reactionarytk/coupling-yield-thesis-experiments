"""Compute reusable per-molecule GFN2-xTB and conformer descriptors for Suzuki1."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
from shutil import which
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import AllChem

from config import WORK
from phase2_inputs import inputs

OUTPUT = WORK / "quantum_fusion"
CACHE = OUTPUT / "molecules"
METHOD = "ETKDGv3-seed524-MMFF94s-or-UFF-GFN2-singlepoint-v2"
ELECTRONIC = ("center_charge", "near_charge_mean", "near_charge_sd", "bond_order_sum",
              "bond_order_max", "handle_charge", "handle_order")
GEOMETRY = ("near_length_mean", "near_length_sd", "angle_mean", "angle_sd",
            "handle_length", "handle_angle_mean")
GLOBAL = ("homo_ev", "lumo_ev", "gap_ev", "dipole_debye")


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


@lru_cache(None)
def molecule(smiles):
    return Chem.RemoveHs(Chem.MolFromSmiles(smiles))


def executable():
    return Path(os.environ.get("SUZUKI1_XTB_BIN") or which("xtb") or "xtb").resolve()


@lru_cache(None)
def settings():
    binary = executable()
    stamp = sha256(binary.read_bytes()).hexdigest()
    return json.dumps([METHOD, rdBase.rdkitVersion, stamp], separators=(",", ":"))


def state(smiles):
    mol = molecule(smiles)
    return Chem.GetFormalCharge(mol), sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())


def cache_path(smiles):
    signature = json.dumps([settings(), smiles, *state(smiles)], separators=(",", ":"))
    return CACHE / (sha256(signature.encode()).hexdigest() + ".json")


def symbols(mol):
    return [a.GetSymbol() for a in mol.GetAtoms()]


def parse_output(path, mol, formal_charge):
    text = (path / "xtbout.json").read_text(encoding="utf-8")
    # xTB 6.7.1pre for Windows writes a command string with unescaped quotes and backslashes.
    # The command is recorded in the calculation protocol and is not a descriptor.
    parsed = json.loads("\n".join(line for line in text.splitlines()
                                 if not line.lstrip().startswith('"program call":')))
    q = np.asarray(parsed["partial charges"], dtype=float)
    edges = []
    for line in (path / "wbo").read_text(encoding="ascii").splitlines():
        a, b, value = line.split()
        edges.append([int(a) - 1, int(b) - 1, float(value)])
    if q.shape != (mol.GetNumAtoms(),) or not np.isfinite(q).all() or abs(q.sum() - formal_charge) > 0.02:
        raise ValueError("charge_or_atom_count")
    if any(min(a, b) < 0 or max(a, b) >= len(q) or not np.isfinite(v) for a, b, v in edges):
        raise ValueError("bond_order_indices")
    energies = np.asarray(parsed["orbital energies / eV"])
    occupied = np.asarray(parsed["fractional occupation"]) > 1
    homo, lumo = energies[occupied].max(), energies[~occupied].min()
    gap = float(parsed["HOMO-LUMO gap / eV"])
    dipole = float(np.linalg.norm(parsed["dipole / a.u."]) * 2.541746)
    global_values = [float(homo), float(lumo), gap, dipole]
    if not np.isfinite(global_values).all() or gap < 0 or abs((lumo - homo) - gap) > 0.05:
        raise ValueError("frontier_orbitals")
    return dict(q=q.tolist(), bond_orders=edges, global_values=global_values,
                xtb_version=parsed["xtb version"])


def compute(smiles):
    path = cache_path(smiles)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    base = molecule(smiles)
    charge, unpaired = state(smiles)
    if unpaired or len(Chem.GetMolFrags(base)) != 1:
        result = {"status": "radical_or_disconnected"}
    else:
        mol = Chem.AddHs(base)
        params = AllChem.ETKDGv3()
        params.randomSeed = 524
        params.numThreads = 1
        if AllChem.EmbedMolecule(mol, params) < 0:
            params.useRandomCoords = True
            AllChem.EmbedMolecule(mol, params)
        if not mol.GetNumConformers():
            result = {"status": "embedding_failed"}
        else:
            result = single_point(mol, charge)
    write_json(path, result)
    return result


def single_point(mol, charge):
    try:
        if AllChem.MMFFHasAllMoleculeParams(mol):
            force_field = "MMFF94s"
            quality = AllChem.MMFFOptimizeMolecule(mol, mmffVariant=force_field, maxIters=180)
        elif AllChem.UFFHasAllMoleculeParams(mol):
            force_field = "UFF"
            quality = AllChem.UFFOptimizeMolecule(mol, maxIters=180)
        else:
            force_field, quality = "ETKDG", None
    except (RuntimeError, ValueError):
        return {"status": "force_field_failed"}
    xyz = mol.GetConformer().GetPositions()
    binary = executable()
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    env["Path"] = str(binary.parent) + os.pathsep + env.get("Path", "")
    with TemporaryDirectory(dir=CACHE, prefix="job_") as temp:
        work = Path(temp)
        (work / "m.xyz").write_text(Chem.MolToXYZBlock(mol), encoding="ascii")
        try:
            result = subprocess.run([str(binary), "m.xyz", "--gfn", "2", "--sp", "--wbo", "--json",
                                     "--chrg", str(charge), "--uhf", "0", "--parallel", "1"],
                                    cwd=work, env=env, capture_output=True, timeout=50)
        except subprocess.TimeoutExpired:
            return {"status": "xtb_timeout"}
        record = dict(status="geometry_only", force_field=force_field, optimizer_status=quality,
                      symbols=symbols(mol), xyz=xyz.tolist())
        if result.returncode:
            return {**record, "reason": "xtb_returncode"}
        try:
            return {**record, **parse_output(work, mol, charge), "status": "ok"}
        except (OSError, KeyError, ValueError, TypeError):
            return {**record, "reason": "xtb_output_failed_validation"}


def read_cache(smiles):
    path = cache_path(smiles)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"status": "not_computed"}


def angles(vectors):
    return np.asarray([np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)),
                                                   -1, 1))) for a, b in combinations(vectors, 2)])


def local(record, smiles, center, handle):
    electronic = np.full(len(ELECTRONIC), np.nan)
    geometry = np.full(len(GEOMETRY), np.nan)
    if center is None or "xyz" not in record:
        return electronic, geometry
    mol = molecule(smiles)
    assert record["symbols"][:mol.GetNumAtoms()] == symbols(mol)
    near = [a.GetIdx() for a in mol.GetAtomWithIdx(center).GetNeighbors()]
    if not near:
        return electronic, geometry
    assert handle is None or handle in near
    xyz = np.asarray(record["xyz"])
    directions = xyz[near] - xyz[center]
    lengths = np.linalg.norm(directions, axis=1)
    local_angles = angles(directions)
    geometry[:2] = lengths.mean(), lengths.std()
    if len(local_angles):
        geometry[2:4] = local_angles.mean(), local_angles.std()
    if handle is not None:
        at_handle = near.index(handle)
        geometry[4] = lengths[at_handle]
        hand_angles = [angles([directions[at_handle], directions[j]])[0]
                       for j in range(len(near)) if j != at_handle]
        if hand_angles:
            geometry[5] = np.mean(hand_angles)
    if record["status"] == "ok":
        q = np.asarray(record["q"])
        wbo = {tuple(sorted((a, b))): v for a, b, v in record["bond_orders"]}
        orders = [wbo.get(tuple(sorted((center, j))), 0.0) for j in near]
        electronic[:5] = q[center], q[near].mean(), q[near].std(), sum(orders), max(orders)
        if handle is not None:
            electronic[5:] = q[handle], orders[near.index(handle)]
    return electronic, geometry


def run(workers, limit):
    RDLogger.DisableLog("rdApp.*")
    CACHE.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    version = settings()
    rows = inputs()
    molecules = sorted({s for r in rows for s in r["pair"]},
                       key=lambda s: (molecule(s).GetNumHeavyAtoms(), s))
    items = molecules[:limit] if limit else molecules
    counts, states, fields, versions, reasons = (Counter() for _ in range(5))
    succeeded = set()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(compute, s): s for s in items}
        for i, future in enumerate(as_completed(pending), 1):
            sm = pending[future]
            result = future.result()
            counts[result["status"]] += 1
            fields.update([result["force_field"]] if "force_field" in result else [])
            versions.update([result["xtb_version"]] if "xtb_version" in result else [])
            reasons.update([result["reason"]] if "reason" in result else [])
            if result["status"] == "ok":
                succeeded.add(sm)
                states[state(sm)[0]] += 1
            if i % 250 == 0 or i == len(items):
                print(i, len(items), dict(counts), round(time.perf_counter() - start, 1), "s", flush=True)
    audit = dict(method=METHOD, cache_signature=json.loads(version), candidate_molecules=len(molecules),
                 requested=len(items), molecule_status=dict(counts), successful_by_charge=dict(states),
                 conformer_method=dict(fields), xtb_version=dict(versions), output_failure=dict(reasons),
                 reaction_count=len(rows), both_substrates_xtb=sum(set(r["pair"]) <= succeeded for r in rows))
    if not limit:
        write_json(OUTPUT / "quantum_coverage.json", audit)
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    run(args.workers, args.limit)
