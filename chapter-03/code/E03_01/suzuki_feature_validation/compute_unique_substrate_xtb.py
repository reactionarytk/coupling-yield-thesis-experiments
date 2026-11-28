from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors


HERE = Path(__file__).resolve().parent
BACKEND = HERE.parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from app.services.feature_extractor import (  # noqa: E402
    extract_atom_parameters,
    extract_final_energies,
    extract_geometry_summary,
    extract_homo_lumo,
    extract_multipoles,
    extract_summary,
    extract_wiberg_values_selective,
)


RESULTS_DIR = HERE / "results"
MAPPING_CSV = RESULTS_DIR / "substrate_component_mapping.csv"
WORK_ROOT = RESULTS_DIR / "xtb_unique_substrates"
XTB_EXE = Path(r"D:\xtb-6.7.1\bin\xtb.exe")


def generate_conformers(smiles: str, n_conformers: int, seed: int) -> tuple[Chem.Mol, list[tuple[int, float]]]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit failed to parse {smiles}")
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.pruneRmsThresh = 0.25
    params.numThreads = 0
    conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_conformers, params=params))
    if not conf_ids:
        raise RuntimeError(f"No conformer generated for {smiles}")

    energies: list[tuple[int, float]] = []
    use_mmff = AllChem.MMFFHasAllMoleculeParams(mol)
    for conf_id in conf_ids:
        cid = int(conf_id)
        try:
            if use_mmff:
                AllChem.MMFFOptimizeMolecule(mol, confId=cid, maxIters=500)
                props = AllChem.MMFFGetMoleculeProperties(mol)
                force_field = AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid)
            else:
                AllChem.UFFOptimizeMolecule(mol, confId=cid, maxIters=500)
                force_field = AllChem.UFFGetMoleculeForceField(mol, confId=cid)
            energy = float(force_field.CalcEnergy())
        except Exception:
            energy = float("inf")
        energies.append((cid, energy))
    energies.sort(key=lambda item: item[1])
    return mol, energies


def write_conformer(mol: Chem.Mol, conf_id: int, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(Chem.MolToMolBlock(mol, confId=conf_id), encoding="utf-8")


def formal_charge_and_uhf(mol: Chem.Mol) -> tuple[int, int]:
    charge = int(Chem.GetFormalCharge(mol))
    electrons = int(sum(atom.GetAtomicNum() for atom in mol.GetAtoms()) - charge)
    radicals = int(sum(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms()))
    return charge, radicals if radicals else electrons % 2


def run_one_conformer(task: dict[str, object]) -> dict[str, object]:
    mol_path = Path(str(task["mol_path"]))
    work_dir = mol_path.parent
    log_path = work_dir / "xtb.log"
    mol = Chem.MolFromMolFile(str(mol_path), removeHs=False, sanitize=False)
    if mol is None:
        return {**task, "status": "failed", "error": "Cannot read conformer molfile"}
    charge, uhf = formal_charge_and_uhf(mol)
    env = os.environ.copy()
    env["PATH"] = f"{XTB_EXE.parent}{os.pathsep}{env.get('PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    command = [
        str(XTB_EXE),
        mol_path.name,
        "--gfn",
        "2",
        "-c",
        str(charge),
        "-u",
        str(uhf),
        "--opt",
        "normal",
        "--gbsa",
        "water",
        "--json",
    ]
    started = time.time()
    try:
        with log_path.open("w", encoding="utf-8", errors="ignore") as handle:
            subprocess.run(
                command,
                cwd=work_dir,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=True,
                env=env,
            )
        lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        final = extract_final_energies(lines)
        return {
            **task,
            "status": "succeeded",
            "charge": charge,
            "uhf": uhf,
            "final_total_energy": final.get("final_total_energy", np.nan),
            "elapsed_seconds": time.time() - started,
            "error": "",
        }
    except Exception as exc:
        return {
            **task,
            "status": "failed",
            "charge": charge,
            "uhf": uhf,
            "final_total_energy": np.nan,
            "elapsed_seconds": time.time() - started,
            "error": str(exc),
        }


def read_wbo(path: Path, atom_a_1b: int, atom_b_1b: int) -> float:
    if not path.exists():
        return float("nan")
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            i, j, value = int(parts[0]), int(parts[1]), float(parts[2])
        except ValueError:
            continue
        if {i, j} == {atom_a_1b, atom_b_1b}:
            return value
    return float("nan")


def optimized_bond_length(path: Path, atom_a_0b: int, atom_b_0b: int) -> float:
    mol = Chem.MolFromMolFile(str(path), removeHs=False, sanitize=False)
    if mol is None or mol.GetNumConformers() == 0:
        return float("nan")
    conf = mol.GetConformer()
    a = conf.GetAtomPosition(atom_a_0b)
    b = conf.GetAtomPosition(atom_b_0b)
    return float(np.linalg.norm(np.array([a.x - b.x, a.y - b.y, a.z - b.z])))


def extract_best_features(mapping_row: pd.Series, result: dict[str, object]) -> dict[str, object]:
    work_dir = Path(str(result["mol_path"])).parent
    log_path = work_dir / "xtb.log"
    lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    center_0b = int(mapping_row["center_carbon_index_0b"])
    handle_0b = int(mapping_row["handle_atom_index_0b"])
    center_1b = center_0b + 1
    handle_1b = handle_0b + 1

    row: dict[str, object] = {
        "component_id": mapping_row["component_id"],
        "source_role": mapping_row["source_role"],
        "category": mapping_row["category"],
        "molecule_smiles": mapping_row["molecule_smiles"],
        "handle_type": mapping_row["handle_type"],
        "handle_element": mapping_row["handle_element"],
        "selected_conformer": int(result["conformer_rank"]),
        "uff_energy": float(result["uff_energy"]),
        "xtb_charge": int(result["charge"]),
        "xtb_uhf": int(result["uhf"]),
    }
    for key, value in extract_summary(lines).items():
        row[f"global_summary_{key}"] = value
    for key, value in extract_homo_lumo(lines).items():
        row[f"global_{key}"] = value
    for key, value in extract_multipoles(lines).items():
        row[f"global_{key}"] = value
    for key, value in extract_geometry_summary(lines).items():
        row[f"global_{key}"] = value
    for key, value in extract_final_energies(lines).items():
        row[f"global_{key}"] = value

    atom_data, molecular_data = extract_atom_parameters(lines)
    for key, value in molecular_data.items():
        row[f"global_{key}"] = value
    for prefix, atom_index in [("center_carbon", center_1b), ("handle_atom", handle_1b)]:
        for key, value in atom_data.get(atom_index, {}).items():
            row[f"{prefix}_{key}"] = value

    pair = {"reactive_bond": f"{center_1b}-{handle_1b}"}
    wbo_from_log = extract_wiberg_values_selective(lines, pair).get("reactive_bond", np.nan)
    wbo_from_file = read_wbo(work_dir / "wbo", center_1b, handle_1b)
    row["local_reactive_bond_wbo"] = (
        float(wbo_from_file) if np.isfinite(wbo_from_file) else float(wbo_from_log)
    )
    row["local_reactive_bond_length_angstrom"] = optimized_bond_length(
        work_dir / "xtbopt.mol", center_0b, handle_0b
    )
    base_mol = Chem.MolFromSmiles(str(mapping_row["molecule_smiles"]))
    row["global_rdkit_mol_wt"] = float(Descriptors.MolWt(base_mol))
    row["global_rdkit_heavy_atoms"] = int(base_mol.GetNumHeavyAtoms())
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-conformers", type=int, default=10)
    parser.add_argument("--xtb-candidates", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if not XTB_EXE.exists():
        raise FileNotFoundError(XTB_EXE)
    mapping = pd.read_csv(MAPPING_CSV)
    WORK_ROOT.mkdir(parents=True, exist_ok=True)

    tasks: list[dict[str, object]] = []
    for _, row in mapping.iterrows():
        component_dir = WORK_ROOT / str(row["component_id"])
        component_dir.mkdir(parents=True, exist_ok=True)
        mol, ranked = generate_conformers(
            str(row["molecule_smiles"]), args.n_conformers, 20260926 + int(str(row["component_id"]).split("_")[-1])
        )
        for conformer_rank, (conf_id, uff_energy) in enumerate(ranked[: args.xtb_candidates]):
            conformer_dir = component_dir / f"conf_{conformer_rank:02d}"
            mol_path = conformer_dir / "input.mol"
            write_conformer(mol, conf_id, mol_path)
            if (
                not args.force
                and (conformer_dir / "xtb.log").exists()
                and (conformer_dir / "xtbopt.mol").exists()
            ):
                lines = (conformer_dir / "xtb.log").read_text(encoding="utf-8", errors="ignore").splitlines()
                tasks.append(
                    {
                        "component_id": row["component_id"],
                        "conformer_rank": conformer_rank,
                        "uff_energy": uff_energy,
                        "mol_path": str(mol_path),
                        "status": "cached",
                        "charge": formal_charge_and_uhf(mol)[0],
                        "uhf": formal_charge_and_uhf(mol)[1],
                        "final_total_energy": extract_final_energies(lines).get("final_total_energy", np.nan),
                        "elapsed_seconds": 0.0,
                        "error": "",
                    }
                )
            else:
                tasks.append(
                    {
                        "component_id": row["component_id"],
                        "conformer_rank": conformer_rank,
                        "uff_energy": uff_energy,
                        "mol_path": str(mol_path),
                    }
                )

    pending = [task for task in tasks if "status" not in task]
    completed = [task for task in tasks if "status" in task]
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(run_one_conformer, task): task for task in pending}
        for future in as_completed(futures):
            result = future.result()
            completed.append(result)
            print(result["component_id"], result["conformer_rank"], result["status"], flush=True)

    run_table = pd.DataFrame(completed).sort_values(["component_id", "conformer_rank"])
    run_table.to_csv(WORK_ROOT / "conformer_run_status.csv", index=False, encoding="utf-8-sig")
    successful = run_table[run_table["status"].isin(["succeeded", "cached"])].copy()
    successful = successful[np.isfinite(pd.to_numeric(successful["final_total_energy"], errors="coerce"))]
    if successful["component_id"].nunique() != len(mapping):
        missing = sorted(set(mapping["component_id"]) - set(successful["component_id"]))
        raise RuntimeError(f"No successful xTB conformer for {missing}")
    best = successful.loc[successful.groupby("component_id")["final_total_energy"].idxmin()]

    features: list[dict[str, object]] = []
    for _, result in best.iterrows():
        mapping_row = mapping[mapping["component_id"] == result["component_id"]].iloc[0]
        features.append(extract_best_features(mapping_row, result.to_dict()))
    feature_table = pd.DataFrame(features).sort_values("component_id")
    feature_table.to_csv(RESULTS_DIR / "xtb_unique_substrate_features.csv", index=False, encoding="utf-8-sig")
    report = {
        "n_unique_substrates": len(mapping),
        "n_conformers_generated_per_substrate": args.n_conformers,
        "n_lowest_uff_conformers_sent_to_xtb": args.xtb_candidates,
        "xtb_method": "GFN2-xTB",
        "implicit_solvent": "GBSA water",
        "optimization": "normal",
        "successful_components": int(feature_table["component_id"].nunique()),
        "feature_columns": list(feature_table.columns),
        "evidence_status": "computed",
    }
    (RESULTS_DIR / "xtb_unique_substrate_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(feature_table.to_string(index=False))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
