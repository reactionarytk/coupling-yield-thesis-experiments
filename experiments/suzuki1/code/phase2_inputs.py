"""Typed conditions and fixed, grouped protocols for the Suzuki1 follow-up."""

import csv
from functools import lru_cache
import json
from os import environ
from pathlib import Path
import re

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.model_selection import GroupKFold

from config import INPUT, WORK
from cohort import RESULTS as LEGACY_RESULTS, boron, fit, load_rows, role_output, splits
from test_role_site_yield import RAW, canonical, vector

OUTPUT = WORK / "phase2"
ROLE_ARCHIVE = Path(environ.get("SUZUKI1_LEGACY_ROLE_DIR", LEGACY_RESULTS))
EXTERNAL = Path(environ.get("SUZUKI1_EXTERNAL_CSV", INPUT / "crystal_yield_uspto_view.csv"))
PROTOCOLS = ("product_scaffold", "boryl_unseen", "leaving_unseen")
CHEMICAL_FIELDS = ("CatalystSMILES", "SolventSMILES")
FIELDS = ("Reagent", *CHEMICAL_FIELDS)
NUMBER = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
TEMPERATURE = re.compile(rf"^({NUMBER})(?:\s*(?:-|–|—|~|to)\s*({NUMBER}))?$", re.I)


def temperature(text):
    text = str(text or "").strip().replace("−", "-")
    text = re.sub(r"\s*(?:°\s*C|℃)\s*$", "", text, flags=re.I)
    if not text:
        return 0., 0., 1., 0., 0., "missing"
    fields = [TEMPERATURE.fullmatch(part.strip()) for part in text.split(";")]
    if not all(fields):
        return 0., 0., 0., 1., 0., "unparsed"
    values = [float(x) for field in fields for x in field.groups() if x is not None]
    if any(t < -273.15 or t > 600 for t in values):
        return 0., 0., 0., 1., 0., "unparsed"
    low, high = min(values), max(values)
    return (low + high) / 200, (high - low) / 100, 0., 0., float(len(fields) > 1), "multiple" if len(fields) > 1 else "range" if low != high else "point"


@lru_cache(None)
def condition_smiles(text):
    mol = Chem.MolFromSmiles(text)
    if mol is None or not mol.GetNumAtoms():
        return "unparsed:" + text, False
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, isomericSmiles=True), True


def typed_conditions(source):
    tokens = {}
    structures = {}
    for col in FIELDS:
        vals = [t.strip() for t in source[col].split(";") if t.strip()]
        if col == "Reagent":
            vals = [" ".join(t.casefold().split()) for t in vals]
        else:
            structures[col] = [(v, *condition_smiles(v)) for v in vals]
            vals = [k for _, k, _ in structures[col]]
        tokens.update({f"{col}={v}": 1. for v in vals or ["<missing>"]})
    return tokens, temperature(source["Temperature"]), structures


def inputs():
    rows = load_rows()
    with RAW.open(encoding="utf-8-sig", newline="") as f:
        source = list(csv.DictReader(f))
    for row in rows:
        raw = source[row["index"] - 1]
        row["typed"], row["temperature"], row["condition_structures"] = typed_conditions(raw)
    return rows


def condition_audit(rows):
    output = {}
    for col in CHEMICAL_FIELDS:
        structures = {}
        variants = set()
        invalid = 0
        for row in rows:
            for raw, standard, good in row["condition_structures"][col]:
                variants.add(raw)
                invalid += not good
                if good:
                    structures.setdefault(raw.lower(), set()).add(standard)
        collided = {k for k, vals in structures.items() if len(vals) > 1}
        output[col] = dict(raw_tokens=len(variants), malformed_token_occurrences=invalid,
                           lower_case_collision_keys=len(collided),
                           affected_records=sum(any(raw.lower() in collided for raw, _, _ in
                                                    row["condition_structures"][col]) for row in rows))
    output["temperature"] = {name: sum(row["temperature"][-1] == name for row in rows)
                             for name in ("point", "range", "multiple", "missing", "unparsed")}
    return output


def condition_matrices(rows, train, test, typed):
    field = "typed" if typed else "cond"
    tr, te = ([rows[i][field] for i in idx] for idx in (train, test))
    encoder = DictVectorizer(dtype=np.float32).fit(tr)
    if not typed:
        return encoder.transform(tr), encoder.transform(te), None
    observed = encoder.vocabulary_
    unknown = np.asarray([[any(k.startswith(col + "=") and k not in observed for k in d)
                           for col in FIELDS] for d in te], dtype=np.float32)
    temp = lambda idx: np.asarray([rows[i]["temperature"][:-1] for i in idx], dtype=np.float32)
    zeros = csr_matrix((len(train), len(FIELDS)), dtype=np.float32)
    train_columns = hstack((encoder.transform(tr), csr_matrix(temp(train)), zeros), format="csr")
    test_columns = hstack((encoder.transform(te), csr_matrix(temp(test)), csr_matrix(unknown)), format="csr")
    return train_columns, test_columns, unknown


def folds(rows, protocol):
    if protocol != "leaving_unseen":
        yield from splits(rows, protocol)
        return
    eligible = np.array([i for i, r in enumerate(rows) if r["unambiguous_boron"]])
    group = np.array([r["role_pair"][1] for r in rows])
    for n, (a, b) in enumerate(GroupKFold(5).split(eligible, groups=group[eligible]), 1):
        tr, te = eligible[a], eligible[b]
        assert set(group[tr]).isdisjoint(group[te])
        yield n, tr, te, group


def double_unseen_audit(rows):
    # Connected components of the role-specific substrate graph give exact two-sided separation.
    parent = {}

    def root(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    eligible = [r["role_pair"] for r in rows if r["unambiguous_boron"]]
    for a, b in eligible:
        parent[root(("L", b))] = root(("B", a))
    groups = np.unique([str(root(("B", a))) for a, _ in eligible], return_counts=True)[1]
    return dict(eligible=len(eligible), components=len(groups), largest=int(groups.max()),
                largest_fraction=float(groups.max() / len(eligible)))


def role_records(rows, protocol, fold, train, test):
    past = ROLE_ARCHIVE / f"roles_{protocol}_{fold}.json"
    if past.exists():
        old = json.loads(past.read_text(encoding="utf-8"))
        return {int(k): v for k, v in old.items()}
    model = fit([rows[i]["prepared"] for i in train], family="Suzuki")
    return {int(i): role_output(rows[i], model) for i in np.r_[train, test]}


@lru_cache(None)
def molecule_bits(smiles, radius=2, size=1024, counts=False):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=size, includeChirality=True)
    mol = Chem.MolFromSmiles(smiles)
    return (gen.GetCountFingerprintAsNumPy(mol) if counts else gen.GetFingerprintAsNumPy(mol)).astype(np.float32)


def structure_matrix(rows, radius=2, size=1024, counts=False, kind="fixed", roles=None, subset=None):
    subset = range(len(rows)) if subset is None else subset
    result = []
    for i in subset:
        row = rows[i]
        storage = roles[i] if roles is not None else None
        pair = row["input_pair"] if kind == "input" else row["pair"] if kind in ("canonical", "symmetric") else row["role_pair"]
        if storage is not None and kind in ("learned_fallback", "pure_neutral"):
            pair = storage["pair"]
        a, b = (molecule_bits(s, radius, size, counts) for s in pair)
        p = molecule_bits(row["product"], radius, size, counts)
        if kind == "symmetric" or (kind == "pure_neutral" and storage["role_status"] != "learned"):
            # Equal-size invariant encoding. Half-scale sums preserve a comparable linear scale.
            a, b = (a+b)/2, abs(a-b)
        result.append(np.r_[a, b, p])
    return csr_matrix(np.asarray(result, dtype=np.float32))


def structural_role(smiles_pair):
    flags = [boron(s) for s in smiles_pair]
    if sum(flags) != 1:
        return None
    return smiles_pair if flags[0] else smiles_pair[::-1]
