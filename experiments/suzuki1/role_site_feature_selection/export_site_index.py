"""Recreate fold-specific canonical-site indices for authorized local reuse."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys

from chemistry import Chemistry, sha
from run import CFG, write_json


def site_record(row, package, role_output, sites):
    assignment = role_output(row, package)
    role = ("fixed_fallback" if assignment["role_status"] != "learned" else "learned_agrees_fixed"
            if assignment["pair"] == row["role_pair"] else "learned_reverse_fixed")
    positions = []
    for smiles in row["role_pair"]:
        center, _, handle, _ = sites(row, assignment, smiles)
        near, far = Chemistry.wrongs(smiles, center, handle)
        positions.append([[v if v is not None else -1 for v in indices]
                          for indices in ((center, handle), near, far)])
    return {"row_id": row["index"], "canonical_atom_index_0b_center_handle": positions, "role_source": role}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--private", type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[3]
    private = args.private.resolve()
    if private.is_relative_to(repo):
        parser.error("Atom indices and row IDs must remain outside the repository")
    sys.path.insert(0, str(repo / "experiments/suzuki1/code"))
    ws = args.workspace.resolve()
    os.environ.update(SUZUKI1_INPUT_DIR=str(ws / "input"), SUZUKI1_OUTPUT_DIR=str(ws / "work"))
    from rdkit import RDLogger
    from cohort import fit, role_output
    from phase2_inputs import inputs
    from quantum_features import sites
    RDLogger.DisableLog("rdApp.*")
    rows = {r["index"]: r for r in inputs()}
    path = private / "restricted_split_and_site_index.json"
    index = json.loads(path.read_text())
    for fold in index:
        ids = fold["train_ids"]
        assert sha(ids) == fold["train_id_sha256"]
        assert not set(ids) & set(fold["test_ids"])
        package = fit([rows[i]["prepared"] for i in ids], family="Suzuki")
        out = [site_record(rows[i], package, role_output, sites) for i in fold["test_ids"]]
        if out != fold["test_atom_mapping"]:
            raise ValueError("Regenerated atom indices differ from the frozen test checkpoint")
        fold["train_atom_mapping"] = [site_record(rows[i], package, role_output, sites) for i in ids]
        print(fold["protocol"], fold["fold"], len(fold["train_atom_mapping"]), flush=True)
    if len(index) != len(CFG["protocols"]) * CFG["outer_folds"]:
        raise ValueError("The input index has an incomplete set of folds")
    write_json(path, index)


if __name__ == "__main__":
    main()
