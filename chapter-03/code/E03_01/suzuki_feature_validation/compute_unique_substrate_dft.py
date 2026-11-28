from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
BACKEND = HERE.parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from app.services.dft_feature_extractor import (  # noqa: E402
    extract_orca_atom_parameters,
    extract_orca_coordinates,
    extract_orca_final_energies,
    extract_orca_homo_lumo,
    extract_orca_multipoles,
)
from app.services.dft_service import write_orca_input  # noqa: E402


RESULTS_DIR = HERE / "results"
MAPPING_CSV = RESULTS_DIR / "substrate_component_mapping.csv"
XTB_FEATURE_CSV = RESULTS_DIR / "xtb_unique_substrate_features.csv"
XTB_WORK_ROOT = RESULTS_DIR / "xtb_unique_substrates"
DFT_WORK_ROOT = RESULTS_DIR / "dft_unique_substrates_fast"
ORCA_EXE = Path(r"C:\ORCA_6.0.1\orca.exe")


def run_one(record: dict[str, object], force: bool) -> dict[str, object]:
    component_id = str(record["component_id"])
    conformer_rank = int(record["selected_conformer"])
    source_dir = XTB_WORK_ROOT / component_id / f"conf_{conformer_rank:02d}"
    source_mol = source_dir / "xtbopt.mol"
    charge_reference = source_dir / "input.mol"
    work_dir = DFT_WORK_ROOT / component_id
    work_dir.mkdir(parents=True, exist_ok=True)
    output = work_dir / "dft.out"
    input_path = work_dir / "dft.inp"
    if not source_mol.exists():
        return {"component_id": component_id, "status": "failed", "error": f"Missing {source_mol}"}

    if not force and output.exists() and "ORCA TERMINATED NORMALLY" in output.read_text(
        encoding="utf-8", errors="ignore"
    ):
        return {
            "component_id": component_id,
            "status": "cached",
            "input_path": str(input_path),
            "output_path": str(output),
            "elapsed_seconds": 0.0,
            "error": "",
        }

    started = time.time()
    try:
        input_path, meta = write_orca_input(
            source_mol,
            work_dir,
            output_stem="dft",
            source_kind="xtb_optimized",
            dft_mode="fast",
            charge_mol_path=charge_reference,
        )
        env = os.environ.copy()
        env["PATH"] = f"{ORCA_EXE.parent}{os.pathsep}{env.get('PATH', '')}"
        with output.open("w", encoding="utf-8", errors="ignore") as handle:
            subprocess.run(
                [str(ORCA_EXE), input_path.name],
                cwd=work_dir,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=True,
                env=env,
            )
        text = output.read_text(encoding="utf-8", errors="ignore")
        if "ORCA TERMINATED NORMALLY" not in text:
            return {
                "component_id": component_id,
                "status": "failed",
                "input_path": str(input_path),
                "output_path": str(output),
                "elapsed_seconds": time.time() - started,
                "error": "ORCA output did not terminate normally",
                **meta,
            }
        return {
            "component_id": component_id,
            "status": "succeeded",
            "input_path": str(input_path),
            "output_path": str(output),
            "elapsed_seconds": time.time() - started,
            "error": "",
            **meta,
        }
    except Exception as exc:
        return {
            "component_id": component_id,
            "status": "failed",
            "input_path": str(input_path),
            "output_path": str(output),
            "elapsed_seconds": time.time() - started,
            "error": str(exc),
        }


def distance(coords: list[dict[str, object]], atom_a: int, atom_b: int) -> float:
    if atom_a >= len(coords) or atom_b >= len(coords):
        return float("nan")
    a = coords[atom_a]
    b = coords[atom_b]
    return float(
        np.linalg.norm(
            np.array(
                [
                    float(a["x"]) - float(b["x"]),
                    float(a["y"]) - float(b["y"]),
                    float(a["z"]) - float(b["z"]),
                ]
            )
        )
    )


def extract_features(mapping: pd.Series, status: dict[str, object]) -> dict[str, object]:
    output = Path(str(status["output_path"]))
    lines = output.read_text(encoding="utf-8", errors="ignore").splitlines()
    center_0b = int(mapping["center_carbon_index_0b"])
    handle_0b = int(mapping["handle_atom_index_0b"])
    center_1b = center_0b + 1
    handle_1b = handle_0b + 1
    row: dict[str, object] = {
        "component_id": mapping["component_id"],
        "source_role": mapping["source_role"],
        "category": mapping["category"],
        "molecule_smiles": mapping["molecule_smiles"],
        "handle_type": mapping["handle_type"],
        "handle_element": mapping["handle_element"],
    }
    for key, value in extract_orca_final_energies(lines).items():
        row[f"global_{key}"] = value
    for key, value in extract_orca_homo_lumo(lines).items():
        row[f"global_{key}"] = value
    for key, value in extract_orca_multipoles(lines).items():
        row[f"global_{key}"] = value

    atom_data, _ = extract_orca_atom_parameters(lines)
    for prefix, atom_index in [("center_carbon", center_1b), ("handle_atom", handle_1b)]:
        for key, value in atom_data.get(atom_index, {}).items():
            row[f"{prefix}_{key}"] = value
    # The current common/local descriptor contracts do not use a bond-level
    # Mayer column. Export only supported candidates; retain atomic BVA above.
    coords = extract_orca_coordinates(lines)
    row["local_reactive_bond_length_angstrom"] = distance(coords, center_0b, handle_0b)
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-components", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not ORCA_EXE.exists():
        raise FileNotFoundError(ORCA_EXE)

    mapping = pd.read_csv(MAPPING_CSV)
    xtb = pd.read_csv(XTB_FEATURE_CSV)[["component_id", "selected_conformer"]]
    records = mapping.merge(xtb, on="component_id", how="inner", validate="one_to_one")
    if args.max_components > 0:
        records = records.head(args.max_components)
    DFT_WORK_ROOT.mkdir(parents=True, exist_ok=True)

    statuses: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {
            pool.submit(run_one, record, args.force): record
            for record in records.to_dict(orient="records")
        }
        for future in as_completed(futures):
            result = future.result()
            statuses.append(result)
            print(result["component_id"], result["status"], result.get("elapsed_seconds", ""), flush=True)
    status_table = pd.DataFrame(statuses).sort_values("component_id")
    status_table.to_csv(DFT_WORK_ROOT / "run_status.csv", index=False, encoding="utf-8-sig")

    features: list[dict[str, object]] = []
    for _, status in status_table[status_table["status"].isin(["succeeded", "cached"])].iterrows():
        mapping_row = mapping[mapping["component_id"] == status["component_id"]].iloc[0]
        features.append(extract_features(mapping_row, status.to_dict()))
    feature_table = pd.DataFrame(features).sort_values("component_id") if features else pd.DataFrame()
    output_name = "dft_unique_substrate_features.csv" if len(records) == len(mapping) else "dft_smoke_features.csv"
    feature_table.to_csv(RESULTS_DIR / output_name, index=False, encoding="utf-8-sig")
    report = {
        "requested_components": len(records),
        "successful_components": len(feature_table),
        "method": "B3LYP D3BJ def2-SVP TightSCF DEFGRID3 single point on GFN2-xTB geometry",
        "purpose": "Preliminary matched DFT feasibility; not the final optimized/frequency protocol from Raghavan et al.",
        "evidence_status": "computed" if len(feature_table) == len(records) else "partial",
        "feature_columns": list(feature_table.columns),
    }
    report_name = "dft_unique_substrate_report.json" if len(records) == len(mapping) else "dft_smoke_report.json"
    (RESULTS_DIR / report_name).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
