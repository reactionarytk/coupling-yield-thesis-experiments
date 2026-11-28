from __future__ import annotations

try:
    from rdkit import Chem
except Exception:  # pragma: no cover
    Chem = None


def validate_smiles(smiles: str) -> bool:
    if not smiles or not smiles.strip():
        return False
    if Chem is None:
        return True
    try:
        return Chem.MolFromSmiles(smiles.strip()) is not None
    except Exception:
        return False


def build_reaction(reactants: list[str], product: str) -> tuple[str | None, dict]:
    clean_reactants = [s.strip() for s in reactants if s and s.strip()]
    clean_product = product.strip() if product else ""
    diagnostics: dict = {"invalid_smiles": []}

    for smi in clean_reactants + ([clean_product] if clean_product else []):
        if not validate_smiles(smi):
            diagnostics["invalid_smiles"].append(smi)

    if not clean_reactants or not clean_product:
        diagnostics["error"] = "Reaction requires at least one reactant and one product."
        return None, diagnostics
    if diagnostics["invalid_smiles"]:
        diagnostics["error"] = "One or more SMILES strings failed validation."
        return None, diagnostics

    return f"{'.'.join(clean_reactants)}>>{clean_product}", diagnostics


def split_reaction(reaction: str) -> tuple[list[str], str]:
    left, right = reaction.split(">>")
    return [s for s in left.split(".") if s], right
