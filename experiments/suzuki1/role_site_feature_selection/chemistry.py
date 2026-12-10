"""Read frozen Suzuki1 inputs and existing molecular caches; no quantum calculation."""
import csv
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.model_selection import GroupKFold

SIDES = ("boryl", "leaving")
ELECTRONIC = ("center_charge", "near_charge_mean", "near_charge_sd", "bond_order_sum",
              "bond_order_max", "handle_charge", "handle_order")
GEOMETRY = ("near_length_mean", "near_length_sd", "angle_mean", "angle_sd", "handle_length",
            "handle_angle_mean", "buried_volume", "legacy_handle_angle_mean",
            "legacy_handle_angle_sd", "center_plane_distance", "sterimol_bmax")
GLOBAL = ("homo_ev", "lumo_ev", "gap_ev", "dipole_debye", "heavy_asphericity")
FIELDS = ELECTRONIC + GEOMETRY + GLOBAL
NAMES = tuple(f"{side}.{name}" for side in SIDES for name in FIELDS)
SITE = "site_morgan"
PARENTS = {"orbitals": ("homo_ev", "lumo_ev", "gap_ev"),
           "adjacent_charge": ("near_charge_mean", "near_charge_sd"),
           "adjacent_wbo": ("bond_order_sum", "bond_order_max"),
           "adjacent_length": ("near_length_mean", "near_length_sd"),
           "angle_distribution": ("angle_mean", "angle_sd"),
           "handle_angles": ("handle_angle_mean", "legacy_handle_angle_mean", "legacy_handle_angle_sd")}
SCALARS = {name: (i,) for i, name in enumerate(NAMES)}
TARGETS = {**SCALARS, **{f"{s}.{name}": tuple(NAMES.index(f"{s}.{x}") for x in cols)
                          for s in SIDES for name, cols in PARENTS.items()}, SITE: ()}
HANDLED = {"handle_charge", "handle_order", "handle_length", "handle_angle_mean",
           "buried_volume", "legacy_handle_angle_mean", "legacy_handle_angle_sd",
           "center_plane_distance", "sterimol_bmax"}
MODEL_FIELDS = (*NAMES, SITE)


def field(i):
    return NAMES[i].split(".")[1]


def type_of(i):
    name = field(i)
    return "electronic" if name in ELECTRONIC else "geometry" if name in GEOMETRY else "global"


def sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else json.dumps(
        data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def stack(*matrices):
    return hstack(matrices, format="csr", dtype=np.float32)


def grouped(ids, groups, n):
    for fit, valid in GroupKFold(n).split(ids, groups=groups[ids]):
        train, test = ids[fit], ids[valid]
        assert not set(groups[train]).intersection(groups[test])
        yield train, test


class Frame:
    def __init__(self, base, sites, qm, site_masks, units, eligible, distinct, role, y, ids, row_positions, raw_sites):
        self.base = base
        self.sites = tuple(csr_matrix(x, dtype=np.float32) for x in sites)
        self.qm = qm
        self.site_masks = site_masks
        self.units = units
        self.matched = eligible
        self.distinct = distinct
        self.role = role
        self.y, self.ids, self.pos = y, ids, row_positions
        self.raw_sites = raw_sites

    def cohort(self, name):
        if name == "A":
            return np.ones(len(self.y), dtype=bool)
        return self.matched & self.distinct if name == "B2" else self.matched

    def raw(self, variant, cohort, cols):
        raw = self.qm[variant][:, cols].copy()
        versions = range(3 if cohort == "B2" else 2)
        if cohort != "A":
            common = np.logical_and.reduce([np.isfinite(self.qm[k][:, cols]) for k in versions])
            raw[~common] = np.nan
        return raw


class Chemistry:
    def __init__(self, repo, root):
        code = repo / "experiments/suzuki1/code"
        sys.path.insert(0, str(code))
        os.environ.update(SUZUKI1_INPUT_DIR=str(root / "input"), SUZUKI1_OUTPUT_DIR=str(root / "work"))
        from rdkit import RDLogger
        from phase2_inputs import inputs, structure_matrix, condition_audit
        from quantum_descriptors import state, METHOD
        RDLogger.DisableLog("rdApp.*")
        self.rows = inputs()
        self.ids = np.array([row["index"] for row in self.rows])
        self.reaction_ids = np.array([row["reaction_id"] for row in self.rows])
        self.y = np.array([row["y"] for row in self.rows], dtype=float)
        assert len(np.unique(self.ids)) == len(self.y)
        self.structure = structure_matrix(self.rows)
        self.root = root
        inputs_names = ("suzuki1.csv", "source_cache.jsonl", "source_extraction_evidence.json",
                        "Suzuki_after 2020_4K.xlsx")
        hashes = {name: sha((root / "input" / name).read_bytes()) for name in inputs_names}
        with (root / "input/suzuki1.csv").open(encoding="utf-8-sig", newline="") as f:
            original_count = sum(1 for _ in csv.DictReader(f))
        evidence = json.loads((root / "input/source_extraction_evidence.json").read_text(encoding="utf-8-sig"))
        folder = root / "work/quantum_fusion"
        metadata = json.loads((folder / "quantum_coverage.json").read_text(encoding="utf-8-sig"))
        assert metadata["cache_signature"][0] == METHOD
        signature = json.dumps(metadata["cache_signature"], separators=(",", ":"))
        self.cache = {}
        file_digests = []
        for smiles in sorted({s for row in self.rows for s in row["pair"]}):
            key = json.dumps([signature, smiles, *state(smiles)], separators=(",", ":"))
            cache_id = sha(key.encode())
            buf = (folder / "molecules" / (cache_id + ".json")).read_bytes()
            file_digests.append([cache_id, sha(buf)])
            self.cache[smiles] = json.loads(buf.decode("utf-8-sig"))
        bilateral = sum(all(self.cache[s]["status"] == "ok" for s in r["pair"]) for r in self.rows)
        successful = sum(r["status"] == "ok" for r in self.cache.values())
        assert (len(self.cache), successful, bilateral) == (metadata["candidate_molecules"],
                 metadata["molecule_status"]["ok"], metadata["both_substrates_xtb"])
        from collections import Counter
        self.audit = {
            "original_rows": original_count, "historical_chapter2_success": evidence["analyzed_count"],
            "prediction_rows": len(self.ids), "unique_record_ids": len(np.unique(self.ids)),
            "unique_reaxys_reaction_ids": len(np.unique(self.reaction_ids)), "yield_gte_80": int(sum(self.y >= 80)),
            "unique_substrates": len(self.cache), "xtb_success": successful, "bilateral_xtb": bilateral,
            "molecule_status": dict(Counter(r["status"] for r in self.cache.values())),
            "cache_signature": metadata["cache_signature"], "cache_sha256": sha(file_digests),
            "input_sha256": hashes, "record_id_sha256": sha(self.ids.tolist()),
            "condition_audit": condition_audit(self.rows),
            "scaffold_split_sha256": sha((root / "work/pilot/suzuki_role_split_manifest.csv").read_bytes())
        }

    @lru_cache(None)
    def numeric(self, smiles, center, handle):
        from quantum_descriptors import local, molecule
        from fusion_tabular import legacy_geometry
        record = self.cache[smiles]
        e, g = local(record, smiles, center, handle)
        old = legacy_geometry(smiles, center, handle) if handle is not None else np.full(6, np.nan)
        return np.r_[e, g, old[:5], self.globals(smiles)].astype(np.float32)

    @lru_cache(None)
    def globals(self, smiles):
        from quantum_descriptors import molecule
        rec = self.cache[smiles]
        glob = rec.get("global_values", [np.nan] * 4)
        asphericity = np.nan
        if "xyz" in rec:
            mol = molecule(smiles)
            heavy = np.asarray(rec["xyz"])[:mol.GetNumAtoms()][[a.GetAtomicNum() > 1 for a in mol.GetAtoms()]]
            centered = heavy - heavy.mean(axis=0)
            eig = np.maximum(np.linalg.eigvalsh(centered.T @ centered / len(centered)), 0)
            total = eig.sum()
            asphericity = ((np.diff(eig) @ np.diff(eig) + (eig[2] - eig[0]) ** 2) /
                           (2 * total ** 2)) if total else 0.
        return np.r_[glob, asphericity]

    @staticmethod
    @lru_cache(None)
    def wrongs(smiles, correct, handle):
        if correct is None:
            return (None, None), (None, None)
        from rdkit import Chem
        from quantum_descriptors import molecule
        mol = molecule(smiles)
        ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
        atom = mol.GetAtomWithIdx(correct)
        same = lambda a, b: (a.GetAtomicNum(), a.GetIsAromatic(), a.IsInRing()) == (
            b.GetAtomicNum(), b.GetIsAromatic(), b.IsInRing())
        dist = Chem.GetDistanceMatrix(mol)[correct]
        reference_h = mol.GetAtomWithIdx(handle) if handle is not None else None
        alts = []
        for a in mol.GetAtoms():
            i = a.GetIdx()
            if dist[i] < 2 or ranks[i] == ranks[correct] or not same(a, atom):
                continue
            neighbors = [b for b in a.GetNeighbors() if reference_h and same(b, reference_h)]
            neighbors.sort(key=lambda b: (abs(b.GetDegree() - reference_h.GetDegree()), b.GetIdx()))
            h = neighbors[0].GetIdx() if neighbors else None
            mismatch = int(handle is not None and h is None)
            env = abs(a.GetDegree() - atom.GetDegree())
            alts.append((mismatch, env, dist[i], i, h))
        if not alts:
            return (None, None), (None, None)
        w = min(alts)
        far = min((a for a in alts if ranks[a[3]] != ranks[w[3]]),
                  key=lambda a: (a[0], a[1], -a[2], a[3]), default=w)
        return w[3:], far[3:]

    def pair(self, train, valid):
        from cohort import fit, role_output
        from phase2_inputs import condition_matrices
        from phase2_features import rooted
        from quantum_features import sites
        import fusion_tabular
        fusion_tabular.read_cache = self.cache.__getitem__
        ids = np.r_[train, valid]
        package = fit([self.rows[i]["prepared"] for i in train], family="Suzuki")
        n = len(ids)
        by_site = np.zeros((3, n, 2048), dtype=np.float32)
        qm = np.full((3, n, len(NAMES)), np.nan, dtype=np.float32)
        masks = np.zeros((n, 2), dtype=bool)
        raw_sites = np.full((n, 2, 3, 2), -1, dtype=int)
        units = np.empty((n, 2, 2), dtype=object)
        matched, distinct = np.ones(n, dtype=bool), np.zeros(n, dtype=bool)
        role = np.empty(n, dtype=object)
        for j, i in enumerate(ids):
            row = self.rows[i]
            assignment = role_output(row, package)
            role[j] = ("fixed_fallback" if assignment["role_status"] != "learned" else "learned_agrees_fixed"
                       if assignment["pair"] == row["role_pair"] else "learned_reverse_fixed")
            for side, smiles in enumerate(row["role_pair"]):
                center, _, handle, _ = sites(row, assignment, smiles)
                wrong, alt = self.wrongs(smiles, center, handle)
                masks[j, side] = center is not None
                matched[j] &= wrong[0] is not None and self.cache[smiles]["status"] == "ok"
                distinct[j] |= wrong[0] != alt[0]
                units[j, side] = [json.dumps([smiles, center, handle]), smiles]
                for version, (c, h) in enumerate(((center, handle), wrong, alt)):
                    if c is not None:
                        by_site[version, j, side * 1024:(side + 1) * 1024] = rooted(smiles, c)
                    raw_sites[j, side, version] = [v if v is not None else -1 for v in (c, h)]
                    qm[version, j, side * len(FIELDS):(side + 1) * len(FIELDS)] = self.numeric(smiles, c, h)
        globals_i = [i for i in range(len(NAMES)) if type_of(i) == "global"]
        assert np.allclose(qm[0][:, globals_i], qm[1][:, globals_i], equal_nan=True)
        assert np.allclose(qm[0][:, globals_i], qm[2][:, globals_i], equal_nan=True)
        conditions = condition_matrices(self.rows, train, valid, typed=True)[:2]
        return [Frame(stack(self.structure[idx], cond), by_site[:, pos], qm[:, pos], masks[pos], units[pos],
                      matched[pos], distinct[pos], role[pos], self.y[idx], self.ids[idx], idx, raw_sites[pos])
                for idx, cond, pos in zip((train, valid), conditions, (slice(0, len(train)), slice(len(train), n)))]
