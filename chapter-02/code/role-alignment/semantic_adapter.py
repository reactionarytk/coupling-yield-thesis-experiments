"""Reference chemistry and output naming are separate from prototype learning."""

from collections import Counter

from rdkit import Chem

from common import split_reaction
from prototype_alignment import assign_endpoint_pair


LABELS = {"Suzuki": ["boryl", "leaving"], "Heck": ["alkenyl", "leaving"]}


def reference_roles(reaction, family):
    """Single intercomponent formed pair and unique local chemical role reference."""
    if family not in LABELS:
        return None
    try:
        lhs, _, rhs = split_reaction(reaction)
    except ValueError:
        return None
    reactants = [Chem.MolFromSmiles(value) for value in lhs.split(".")]
    product = Chem.MolFromSmiles(rhs)
    if product is None or any(mol is None for mol in reactants):
        return None
    origins = {}
    for position, mol in enumerate(reactants):
        for atom in mol.GetAtoms():
            number = atom.GetAtomMapNum()
            if number:
                if number in origins:
                    return None
                origins[number] = (position, atom)
    targets = {}
    for atom in product.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        number = atom.GetAtomMapNum()
        if number in targets or number not in origins or atom.GetAtomicNum() != origins[number][1].GetAtomicNum():
            return None
        targets[number] = atom
    formed = []
    for bond in product.GetBonds():
        a, b = (atom.GetAtomMapNum() for atom in (bond.GetBeginAtom(), bond.GetEndAtom()))
        if a in targets and b in targets and origins[a][0] != origins[b][0]:
            formed.append((a, b))
    if len(formed) != 1:
        return None

    def edited(number, elements, order, allow_h_change=False):
        center = origins[number][1]
        for bond in center.GetBonds():
            neighbor = bond.GetOtherAtom(center)
            if neighbor.GetSymbol() not in elements or bond.GetBondTypeAsDouble() != order:
                continue
            product_neighbor = targets.get(neighbor.GetAtomMapNum())
            remaining = (product.GetBondBetweenAtoms(targets[number].GetIdx(), product_neighbor.GetIdx())
                         if product_neighbor is not None else None)
            if remaining is None or remaining.GetBondTypeAsDouble() != order:
                return True
            if allow_h_change and targets[number].GetTotalNumHs() != center.GetTotalNumHs():
                return True
        return False

    candidates = []
    for first, second in (formed[0], formed[0][::-1]):
        is_first = (edited(first, {"B"}, 1) if family == "Suzuki"
                    else edited(first, {"C"}, 2, allow_h_change=True))
        if is_first and edited(second, {"F", "Cl", "Br", "I", "O"}, 1):
            candidates.append((first, second))
    return candidates[0] if len(candidates) == 1 else None


def freeze_adapter(rows, model, *, family=None, anchor=None):
    """Select one global axis orientation on the fit set after the learner has finished."""
    labels = LABELS.get(family, ["A", "B"])
    votes = Counter()
    for row in rows:
        pair, _, _ = assign_endpoint_pair(row["endpoints"], model)
        if pair is None:
            continue
        if anchor is not None:
            slots = [i for i, endpoint in enumerate(pair) if endpoint["canonical_smiles"] == anchor]
            if len(slots) == 2:
                raise ValueError("training anchor occurs on both learned roles")
            if len(slots) == 1:
                votes[slots[0]] += 1
        elif family in LABELS:
            ref = row.get("reference")
            if ref is None:
                ref = reference_roles(row["mapped_reaction"], family)
            maps = tuple(endpoint["map"] for endpoint in pair)
            if ref is not None and maps in (ref, ref[::-1]):
                votes[int(maps != ref)] += 1
    if anchor is not None and len(votes) != 1:
        raise ValueError("training anchor must identify exactly one learned role")
    if family in LABELS and votes[0] == votes[1]:
        raise ValueError("training evidence cannot orient the two chemical roles uniquely")
    order = [1, 0] if votes[1] > votes[0] else [0, 1]
    return {"order": order, "labels": labels, "training_votes": [votes[0], votes[1]],
            "basis": "training_anchor" if anchor is not None else "training_reference" if family in LABELS else "neutral"}


def standardize(pair, adapter):
    return [pair[position] for position in adapter["order"]]
