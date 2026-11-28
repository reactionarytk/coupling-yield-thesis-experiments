from __future__ import annotations

from typing import Any

try:
    from rdkit import Chem
except Exception:  # pragma: no cover - handled by runtime diagnostics
    Chem = None


def require_rdkit() -> None:
    if Chem is None:
        raise RuntimeError("RDKit is not installed. Install backend requirements before running chemistry matchers.")


def parse_mapped_reaction(mapped_rxn: str):
    require_rdkit()
    try:
        left, right = mapped_rxn.split(">>")
    except ValueError as exc:
        raise ValueError("Invalid mapped reaction: missing >>") from exc

    reactant_smiles_list = [s for s in left.split(".") if s]
    product_smiles = right
    reactant_mols: list[tuple[Any, dict[int, int]]] = []
    for smi in reactant_smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Cannot parse reactant SMILES: {smi}")
        mol = Chem.AddHs(mol)
        map2idx = {atom.GetAtomMapNum(): atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomMapNum()}
        reactant_mols.append((mol, map2idx))

    prod_mol = Chem.MolFromSmiles(product_smiles)
    if prod_mol is None:
        raise ValueError(f"Cannot parse product SMILES: {product_smiles}")
    prod_mol = Chem.AddHs(prod_mol)
    prod_map2idx = {atom.GetAtomMapNum(): atom.GetIdx() for atom in prod_mol.GetAtoms() if atom.GetAtomMapNum()}
    return reactant_mols, prod_mol, prod_map2idx


def get_bonds_as_map_pairs(mol) -> set[frozenset[int]]:
    pairs: set[frozenset[int]] = set()
    for bond in mol.GetBonds():
        a1 = bond.GetBeginAtom()
        a2 = bond.GetEndAtom()
        m1 = a1.GetAtomMapNum()
        m2 = a2.GetAtomMapNum()
        if m1 and m2:
            pairs.add(frozenset((int(m1), int(m2))))
    return pairs


def find_atom_by_mapnum(mol, mapnum: int | None):
    if mapnum is None:
        return None
    for atom in mol.GetAtoms():
        if atom.GetAtomMapNum() == mapnum:
            return atom
    return None


def get_neighbors_with_map(atom, max_neighbors: int = 3):
    if atom is None:
        return [None] * max_neighbors
    result = [nb for nb in atom.GetNeighbors() if nb.GetAtomMapNum()]
    result = result[:max_neighbors]
    while len(result) < max_neighbors:
        result.append(None)
    return result


def get_atom_symbol(atom) -> str | None:
    return atom.GetSymbol() if atom is not None else None


def safe_mapnum(atom) -> int | None:
    if atom is None:
        return None
    num = atom.GetAtomMapNum()
    return int(num) if num else None


def get_smarts_hits(mol, smarts: str) -> list[tuple[int, ...]]:
    require_rdkit()
    query = Chem.MolFromSmarts(smarts)
    if query is None:
        return []
    return list(mol.GetSubstructMatches(query))


def find_smarts_hit_containing_atoms(mol, patterns: list[str], required_atom_indices: list[int | None]):
    req = {idx for idx in required_atom_indices if idx is not None}
    if not req:
        return None, None
    for smarts in patterns:
        hits = get_smarts_hits(mol, smarts)
        for hit in hits:
            if req.issubset(set(hit)):
                return smarts, hit
    return None, None


def new_bond_maps(reactant_mols: list[tuple[Any, dict[int, int]]], prod_mol) -> set[frozenset[int]]:
    reactant_bonds: set[frozenset[int]] = set()
    for mol, _ in reactant_mols:
        reactant_bonds.update(get_bonds_as_map_pairs(mol))
    prod_bonds = get_bonds_as_map_pairs(prod_mol)
    return prod_bonds - reactant_bonds
