# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd


HERE = Path(__file__).resolve().parent
PLATFORM_ROOT = HERE.parents[1]
BACKEND_ROOT = PLATFORM_ROOT / "backend"
for path in (HERE, BACKEND_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

os.environ.setdefault("DEFAULT_NUM_CONFS", "1")
os.environ.setdefault("DEFAULT_UFF_MAX_ITERS", "100")

from app.domain.template_registry import registry  # noqa: E402
from app.services.conformer_service import (  # noqa: E402
    get_lowest_energy_conformer,
    sanitize_filename,
    strip_atom_mapping,
    write_molfile_safe,
)
from app.services.feature_extractor import extract_template_features  # noqa: E402
from app.services.reaction_analysis import flatten_instance  # noqa: E402
from app.services.xtb_service import run_xtb_for_project  # noqa: E402
from common import RESULTS, core_template, match_without_explicit_hydrogens  # noqa: E402


SELECTED_GROUPS = {"FragmentA_ReactionCenter", "FragmentB_ReactionCenter"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the learned generic Core_A/Core_B parent interface with GFN2-xTB."
    )
    parser.add_argument("--family", choices=["Heck", "Suzuki"], required=True)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--max-reactions", type=int, default=30)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--reuse-conformers", action="store_true")
    return parser.parse_args()


def build_indices(sample: pd.DataFrame, smarts: str, family: str) -> tuple[pd.DataFrame, Any]:
    template = core_template(
        f"{family}_Family_Conditioned_RDChiral_Parent_v2", family, [smarts]
    )
    try:
        registry.add_template(template, persist=False)
    except ValueError:
        pass
    rows: list[dict[str, Any]] = []
    for _, source in sample.reset_index(drop=True).iterrows():
        mapped = str(source["mapped_reaction"])
        instance = match_without_explicit_hydrogens(mapped, template)
        flat = flatten_instance(instance)
        flat["source_index"] = int(source["index"])
        flat["Mapped_Reaction"] = mapped
        flat["Reaction"] = source.get("reaction")
        flat["role_groups_json"] = json.dumps(instance.role_groups, ensure_ascii=False)
        flat["group_mol_index_json"] = json.dumps(instance.group_mol_index, ensure_ascii=False)
        flat["automatic_center_correct"] = bool(
            int(instance.roles.get("Core_A_1") or -1) == int(source["Core_A_1_map"])
            and int(instance.roles.get("Core_B_1") or -1) == int(source["Core_B_1_map"])
        )
        for role, local_idx in instance.role_local_idx.items():
            flat[f"{role}_idx"] = local_idx
        rows.append(flat)
    return pd.DataFrame(rows), template


def generate_conformers(indices: pd.DataFrame, output_dir: Path) -> Path:
    mol_dir = output_dir / "mol_files"
    mol_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for row_index, row in indices.iterrows():
        reaction_id = f"rxn_{row_index:04d}"
        mapped = str(row.get("Mapped_Reaction") or "")
        reactants = [part for part in mapped.split(">>", 1)[0].split(".") if part]
        group_map = json.loads(str(row.get("group_mol_index_json") or "{}"))
        for group in sorted(SELECTED_GROUPS):
            mol_idx = group_map.get(group)
            if mol_idx is None or int(mol_idx) >= len(reactants):
                rows.append(
                    {
                        "reaction_id": reaction_id,
                        "template_name": row.get("template_name"),
                        "group": group,
                        "filename": "",
                        "status": "failed",
                        "source_smiles": "",
                        "error": "Role group has no reactant molecule index.",
                    }
                )
                continue
            smiles = strip_atom_mapping(reactants[int(mol_idx)])
            mol = get_lowest_energy_conformer(smiles)
            if mol is None:
                rows.append(
                    {
                        "reaction_id": reaction_id,
                        "template_name": row.get("template_name"),
                        "group": group,
                        "filename": "",
                        "status": "failed",
                        "source_smiles": smiles,
                        "error": "RDKit conformer generation failed.",
                    }
                )
                continue
            filename = sanitize_filename(f"{group}_{reaction_id}.mol")
            write_molfile_safe(mol, mol_dir / filename)
            rows.append(
                {
                    "reaction_id": reaction_id,
                    "template_name": row.get("template_name"),
                    "group": group,
                    "filename": filename,
                    "status": "ready",
                    "source_smiles": smiles,
                    "error": "",
                }
            )
    path = mol_dir / "mol_mapping.csv"
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")
    return path


def group_status(mapping: pd.DataFrame, xtb_runs: pd.DataFrame) -> pd.DataFrame:
    selected = mapping[mapping["group"].isin(SELECTED_GROUPS)].copy()
    if xtb_runs.empty:
        selected["xtb_status"] = "not_run"
        selected["xtb_error"] = ""
        return selected
    return selected.merge(
        xtb_runs[["filename", "status", "error"]].rename(
            columns={"status": "xtb_status", "error": "xtb_error"}
        ),
        on="filename",
        how="left",
    )


def main() -> None:
    args = parse_args()
    family_dir = args.results_dir.resolve() / args.family.lower()
    sample_path = family_dir / "feature_interface_30.csv"
    parent_path = family_dir / "parent_template_package.json"
    output = family_dir / "xtb_interface"
    output.mkdir(parents=True, exist_ok=True)
    sample = pd.read_csv(sample_path, encoding="utf-8-sig").head(args.max_reactions).copy()
    parent = json.loads(parent_path.read_text(encoding="utf-8"))
    smarts = str(parent["reaction_smarts"][0])
    indices, _template = build_indices(sample, smarts, args.family)
    indices.to_csv(output / "template_role_indices.csv", index=False, encoding="utf-8-sig")

    mapping_path = output / "mol_files" / "mol_mapping.csv"
    if not (args.reuse_conformers and mapping_path.exists()):
        mapping_path = generate_conformers(indices, output)
    mapping = pd.read_csv(mapping_path, encoding="utf-8")
    mapping.to_csv(output / "mol_files" / "mol_mapping_all_groups.csv", index=False, encoding="utf-8-sig")
    mapping = mapping[mapping["group"].isin(SELECTED_GROUPS)].copy()
    mapping.to_csv(mapping_path, index=False, encoding="utf-8")

    xtb_runs = pd.DataFrame(columns=["filename", "status", "error"])
    if not args.prepare_only:
        xtb_results = run_xtb_for_project(output)
        summary_path = xtb_results / "xtb_run_summary.csv"
        if summary_path.exists():
            xtb_runs = pd.read_csv(summary_path, encoding="utf-8")
        extract_template_features(indices, output)
    status = group_status(mapping, xtb_runs)
    status.to_csv(output / "xtb_group_status.csv", index=False, encoding="utf-8-sig")

    feature_path = output / "features" / "11_atom_parameters.xlsx"
    features = pd.read_excel(feature_path) if feature_path.exists() else pd.DataFrame()
    if not features.empty:
        features.to_csv(output / "role_atom_features.csv", index=False, encoding="utf-8-sig")

    reactions: list[dict[str, Any]] = []
    for row_index, row in indices.iterrows():
        reaction_id = f"rxn_{row_index:04d}"
        groups = status[status["reaction_id"] == reaction_id]
        ready = int((groups["status"] == "ready").sum()) if not groups.empty else 0
        xtb_ok = int((groups["xtb_status"] == "succeeded").sum()) if not groups.empty else 0
        feature = features[features["reaction_id"] == reaction_id] if not features.empty else pd.DataFrame()
        q_a = feature["Core_A_1_q"].iloc[0] if not feature.empty and "Core_A_1_q" in feature else None
        q_b = feature["Core_B_1_q"].iloc[0] if not feature.empty and "Core_B_1_q" in feature else None
        charges_complete = bool(pd.notna(q_a) and pd.notna(q_b))
        success = bool(
            row.get("template_matched")
            and row.get("automatic_center_correct")
            and ready == 2
            and (args.prepare_only or xtb_ok == 2)
            and (args.prepare_only or charges_complete)
        )
        reactions.append(
            {
                "reaction_id": reaction_id,
                "source_index": int(row["source_index"]),
                "template_matched": bool(row.get("template_matched")),
                "automatic_center_correct": bool(row.get("automatic_center_correct")),
                "Core_A_1_map": row.get("Core_A_1_mapnum"),
                "Core_B_1_map": row.get("Core_B_1_mapnum"),
                "Core_A_1_local_index": row.get("Core_A_1_idx"),
                "Core_B_1_local_index": row.get("Core_B_1_idx"),
                "conformer_ready_groups": ready,
                "xtb_succeeded_groups": xtb_ok,
                "Core_A_1_q": q_a,
                "Core_B_1_q": q_b,
                "role_charges_complete": charges_complete,
                "interface_success_proxy": success,
            }
        )
    reaction_status = pd.DataFrame(reactions)
    reaction_status.to_csv(output / "xtb_interface_reaction_status.csv", index=False, encoding="utf-8-sig")
    total = len(reaction_status)
    metrics = {
        "family": args.family,
        "sample_count": total,
        "template_matched_count": int(reaction_status["template_matched"].sum()) if total else 0,
        "automatic_center_correct_count": int(reaction_status["automatic_center_correct"].sum()) if total else 0,
        "both_conformers_ready_count": int((reaction_status["conformer_ready_groups"] == 2).sum()) if total else 0,
        "both_xtb_groups_succeeded_count": int((reaction_status["xtb_succeeded_groups"] == 2).sum()) if total else 0,
        "both_role_charges_extracted_count": int(reaction_status["role_charges_complete"].sum()) if total else 0,
        "interface_success_proxy_count": int(reaction_status["interface_success_proxy"].sum()) if total else 0,
        "interface_success_proxy_rate": float(reaction_status["interface_success_proxy"].mean()) if total else 0.0,
        "mode": "prepare_only" if args.prepare_only else "GFN2-xTB geometry optimization via platform service",
        "feature_gate": "mapping and parent match and generic roles complete and quantum features available",
        "family_chemistry_gate_used": False,
        "claim_boundary": "Software/data-interface execution; not evidence of yield-prediction gain.",
    }
    (output / "xtb_interface_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    family_summary_path = family_dir / "summary.json"
    if family_summary_path.exists():
        family_summary = json.loads(family_summary_path.read_text(encoding="utf-8"))
        family_summary["xtb_interface"] = metrics
        family_summary_path.write_text(
            json.dumps(family_summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    combined_path = args.results_dir.resolve() / "combined_summary.json"
    if combined_path.exists():
        combined = json.loads(combined_path.read_text(encoding="utf-8"))
        if args.family in combined.get("families", {}):
            combined["families"][args.family]["xtb_interface"] = metrics
            combined_path.write_text(
                json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8"
            )
    print(json.dumps({"output_dir": str(output), **metrics}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
