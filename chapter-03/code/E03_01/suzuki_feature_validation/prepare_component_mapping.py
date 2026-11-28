from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd
from rdkit import Chem


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA_DIR = HERE / "data"
RESULTS_DIR = HERE / "results"


def reaction_key(reaction: str) -> str:
    left, right = reaction.split(">>", 1)
    left_parts = sorted(part for part in left.replace("~", ".").split(".") if part)
    right_parts = sorted(part for part in right.replace("~", ".").split(".") if part)
    return "||".join(left_parts) + ">>" + "||".join(right_parts)


def row_reaction(row: pd.Series) -> str:
    columns = ["Reactant_1", "Reactant_2", "Catalyst", "Ligand", "Reagent", "Solvent"]
    left = ".".join(str(row[column]) for column in columns if pd.notna(row[column]))
    return f"{left}>>{row['Product']}"


def find_reactive_handle(mixture_smiles: str) -> dict[str, object]:
    candidates: list[dict[str, object]] = []
    for fragment in str(mixture_smiles).split("."):
        mol = Chem.MolFromSmiles(fragment)
        if mol is None:
            continue
        for bond in mol.GetBonds():
            a = bond.GetBeginAtom()
            b = bond.GetEndAtom()
            symbols = {a.GetSymbol(), b.GetSymbol()}
            if "B" in symbols and ("C" in symbols):
                carbon = a if a.GetSymbol() == "C" else b
                handle = b if a.GetSymbol() == "C" else a
                candidates.append(
                    {
                        "handle_type": "boryl",
                        "molecule_smiles": Chem.MolToSmiles(mol, canonical=True),
                        "center_carbon_index_0b": carbon.GetIdx(),
                        "handle_atom_index_0b": handle.GetIdx(),
                        "handle_element": "B",
                        "heavy_atoms": mol.GetNumHeavyAtoms(),
                    }
                )
            elif "C" in symbols and symbols.intersection({"Cl", "Br", "I"}):
                carbon = a if a.GetSymbol() == "C" else b
                handle = b if a.GetSymbol() == "C" else a
                candidates.append(
                    {
                        "handle_type": "leaving_group",
                        "molecule_smiles": Chem.MolToSmiles(mol, canonical=True),
                        "center_carbon_index_0b": carbon.GetIdx(),
                        "handle_atom_index_0b": handle.GetIdx(),
                        "handle_element": handle.GetSymbol(),
                        "heavy_atoms": mol.GetNumHeavyAtoms(),
                    }
                )

        triflate = Chem.MolFromSmarts("[c:1]-[O:2]-[S](=[O])(=[O])-[C](F)(F)F")
        if triflate is not None:
            matches = mol.GetSubstructMatches(triflate)
            for match in matches:
                candidates.append(
                    {
                        "handle_type": "leaving_group",
                        "molecule_smiles": Chem.MolToSmiles(mol, canonical=True),
                        "center_carbon_index_0b": int(match[0]),
                        "handle_atom_index_0b": int(match[1]),
                        "handle_element": "O(OTf)",
                        "heavy_atoms": mol.GetNumHeavyAtoms(),
                    }
                )

    if not candidates:
        raise ValueError(f"No Suzuki C-B or C-X/OTf handle found in {mixture_smiles}")
    candidates.sort(key=lambda item: int(item["heavy_atoms"]), reverse=True)
    best = candidates[0]
    best.pop("heavy_atoms", None)
    return best


def main() -> None:
    local = pd.read_csv(ROOT / "data" / "Suzuki.csv")
    split = pd.read_csv(DATA_DIR / "random_split_0.tsv", sep="\t", index_col=0)
    raw = pd.read_excel(DATA_DIR / "aap9112_Data_File_S1.xlsx", sheet_name="Sheet1")
    official_lookup = {reaction_key(reaction): int(index) for index, reaction in split["rxn"].items()}

    original_indices: list[int] = []
    for _, row in local.iterrows():
        key = reaction_key(row_reaction(row))
        if key not in official_lookup:
            raise ValueError("Local Suzuki row could not be aligned to the public benchmark")
        original_indices.append(official_lookup[key])
    local["original_index"] = original_indices

    mappings: list[dict[str, object]] = []
    pairs = [
        ("Reactant_1", "Reactant_1_Short_Hand", "reactant_1"),
        ("Reactant_2", "Reactant_2_Name", "reactant_2"),
    ]
    for local_column, public_column, source_role in pairs:
        aligned = local[[local_column, "original_index"]].merge(
            raw[[public_column]], left_on="original_index", right_index=True, how="left"
        )
        unique_pairs = aligned[[local_column, public_column]].drop_duplicates()
        counts = unique_pairs.groupby(public_column, dropna=False)[local_column].nunique(dropna=False)
        if not (counts == 1).all():
            raise ValueError(f"Category-to-SMILES mapping is not one-to-one for {public_column}: {counts}")
        for _, row in unique_pairs.iterrows():
            handle = find_reactive_handle(str(row[local_column]))
            mappings.append(
                {
                    "source_role": source_role,
                    "category_column": public_column,
                    "category": row[public_column],
                    "mixture_smiles": row[local_column],
                    **handle,
                }
            )

    mapping = pd.DataFrame(mappings)
    mapping["component_id"] = [f"substrate_{i:02d}" for i in range(len(mapping))]
    mapping = mapping[
        [
            "component_id",
            "source_role",
            "category_column",
            "category",
            "mixture_smiles",
            "molecule_smiles",
            "handle_type",
            "handle_element",
            "center_carbon_index_0b",
            "handle_atom_index_0b",
        ]
    ]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    mapping.to_csv(RESULTS_DIR / "substrate_component_mapping.csv", index=False, encoding="utf-8-sig")

    report = {
        "local_rows_aligned": len(local),
        "public_rows": len(raw),
        "unique_components": len(mapping),
        "handle_counts": dict(Counter(mapping["handle_type"])),
        "important_limitation": (
            "The 5760 HTE rows contain only 11 unique reactive substrate structures and 15 unique "
            "substrate pairs; row-level importance estimates are pseudoreplicated unless split by substrate."
        ),
    }
    (RESULTS_DIR / "component_mapping_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(mapping.to_string(index=False))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
