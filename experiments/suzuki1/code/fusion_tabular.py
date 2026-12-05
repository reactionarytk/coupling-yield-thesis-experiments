"""Fit the restored role-condition MLP plus RF and XGBoost on the fusion partitions."""

import argparse
from functools import lru_cache
import sys
import time

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.spatial import cKDTree
import torch

from config import REPO
from fusion_splits import plans
from phase2_calibration import fit_predict
from phase2_inputs import PROTOCOLS, condition_matrices, inputs, molecule_bits, structure_matrix
from quantum_descriptors import GEOMETRY, OUTPUT, molecule, read_cache
from quantum_features import blocks, cache_records, get_roles, scaled, sites

sys.path.insert(0, str(REPO / "chapter-03/code/E03_03/03_xtb_enrichment"))
sys.path.insert(0, str(REPO / "chapter-04/code/E04_02/chapter4_role_model_20261009"))
from extract_local_3d_and_bond_invariants import angle_degrees, point_plane_distance
from model import RoleModel, centered_loss

TABULAR = ("role_fingerprint", "role_geometry", "role_quantum", "rf", "xgb")


@lru_cache(None)
def occupancy_grid():
    axis = np.arange(-3.5, 3.5 + .1, .2)
    positions = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    return cKDTree(positions[np.sum(positions ** 2, axis=1) <= 3.5 ** 2])


@lru_cache(None)
def legacy_geometry(smiles, center, handle):
    values = np.full(6, np.nan)
    if center is None or handle is None:
        return values
    cached = read_cache(smiles)
    if "xyz" not in cached:
        return values
    mol = Chem.AddHs(molecule(smiles))
    xyz = np.asarray(cached["xyz"])
    neighbors = [a.GetIdx() for a in mol.GetAtomWithIdx(center).GetNeighbors()]
    assert cached["symbols"] == [a.GetSymbol() for a in mol.GetAtoms()] and handle in neighbors
    displaced = xyz - xyz[center]
    axis = -displaced[handle] / np.linalg.norm(displaced[handle])
    scaffold = np.array([i for i in range(len(xyz)) if i not in (center, handle)], dtype=int)
    if not len(scaffold):
        return values
    vectors = displaced[scaffold]
    radial = np.linalg.norm(vectors - (vectors @ axis)[:, None] * axis, axis=1)
    periodic = Chem.GetPeriodicTable()
    radii = np.asarray([periodic.GetRvdw(mol.GetAtomWithIdx(int(i)).GetAtomicNum()) for i in scaffold])
    grid = occupancy_grid()
    occupied = np.zeros(grid.n, dtype=bool)
    for hit in grid.query_ball_point(vectors, radii):
        occupied[hit] = True
    encoded_angles = [angle_degrees(xyz[handle], xyz[center], xyz[i]) for i in neighbors if i != handle]
    heavy = xyz[[a.GetAtomicNum() > 1 for a in mol.GetAtoms()]]
    centered = heavy - heavy.mean(axis=0)
    eig = np.maximum(np.linalg.eigvalsh(centered.T @ centered / len(centered)), 0)
    denominator = eig.sum()
    asphericity = (np.diff(eig).dot(np.diff(eig)) + (eig[2] - eig[0]) ** 2) / (2 * denominator ** 2) if denominator else 0.
    values[[0, 3, 4, 5]] = (100 * occupied.mean(), point_plane_distance(xyz[center], xyz[neighbors]),
                            max(radial + radii), asphericity)
    if encoded_angles:
        values[1:3] = np.mean(encoded_angles), np.std(encoded_angles)
    return values


def role_input(rows, fit, evaluate, f, roles, cache):
    ids = np.r_[fit, evaluate]
    features, _ = blocks(rows, ids, roles, cache)
    geometry = []
    for i in ids:
        parts = []
        for smiles in rows[i]["role_pair"]:
            center, _, handle, _ = sites(rows[i], roles[i], smiles)
            parts.append(legacy_geometry(smiles, center, handle))
        geometry.append(np.concatenate(parts))
    features["legacy_geometry"] = np.asarray(geometry, dtype=np.float32)
    conditions = condition_matrices(rows, fit, evaluate, typed=True)[:2]
    cond = np.vstack([v[:, :-3].toarray() for v in conditions])
    fps = f[ids]
    return ids, cond, fps, features


def role_prep(fps, cond, descriptors, features, n_train):
    mid = fps.shape[1] // 2
    site_mid = features["site"].shape[1] // 2
    fields = []
    for side in (0, 1):
        values = [a[:, side * (a.shape[1] // 2):(side + 1) * (a.shape[1] // 2)] for a in descriptors]
        values = np.concatenate(values, axis=1)
        tr, te = scaled(values[:n_train], values[n_train:])
        fields.append(np.vstack((tr, te)))
    return dict(fb=fps[:, :mid], fl=fps[:, mid:], fcb=features["site"][:, :site_mid],
                fcl=features["site"][:, site_mid:], qb=fields[0], ql=fields[1],
                n_q_features=fields[0].shape[1], cond=cond)


def fit_role(y, ids, n_train, prep, groups, epochs, seed):
    torch.manual_seed(seed)
    regressor = RoleModel(prep, dict(dim=32, rank=8, hidden=64, gated=True, center_fp=True))
    label = torch.as_tensor(y[ids[:n_train]], dtype=torch.float32)
    mean, std = label.mean(), label.std().clamp(min=1e-6)
    label = (label - mean) / std
    fit = torch.arange(n_train)
    validate = torch.arange(n_train, len(ids))
    optimizer = torch.optim.AdamW(regressor.parameters(), lr=.003, weight_decay=.001)
    for epoch in range(1, epochs + 1):
        regressor.train()
        prediction = regressor(fit, fit, fit, cached=False)
        residual = prediction - label
        loss = residual.abs().mean() + min(epoch / 25, 1) * .05 * sum(
            centered_loss(residual, role) for role in groups)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(regressor.parameters(), 5.0)
        optimizer.step()
    regressor.eval()
    with torch.no_grad():
        result = regressor(validate, validate, validate, cached=False) * std + mean
    return result.clamp(0, 100).numpy(), sum(p.numel() for p in regressor.parameters())


def prediction_dir(epochs):
    return OUTPUT / f"tabular_r{epochs}"


def read_cohort():
    rows = inputs()
    cache = cache_records(rows)
    if any(item["status"] == "not_computed" for item in cache.values()):
        raise ValueError("Complete the GFN2-xTB cache first")
    return rows, cache


def run(args):
    torch.set_num_threads(args.threads)
    RDLogger.DisableLog("rdApp.*")
    rows, cache = read_cohort()
    y = np.asarray([r["y"] for r in rows])
    role_fps = np.stack([np.concatenate([molecule_bits(s) for s in r["role_pair"]]) for r in rows])
    structure = structure_matrix(rows)
    out = prediction_dir(args.epochs)
    out.mkdir(parents=True, exist_ok=True)
    for fold, _, tasks in plans(rows, args.protocol):
        if args.fold and fold != args.fold:
            continue
        for task, fit, evaluate in tasks:
            if args.evaluate_only and task != "evaluate":
                continue
            prefix = f"{args.protocol}_{fold}_{task}_{args.seed}"
            pending = [name for name in args.branches
                       if (task == "evaluate" or name not in ("role_fingerprint", "xgb"))
                       and not (out / f"{prefix}_{name}.csv").exists()]
            if not pending:
                continue
            if any(name.startswith("role") for name in pending):
                roles = get_roles(rows, args.protocol, fold, fit, evaluate, task)
                ids, cond, fps, features = role_input(rows, fit, evaluate, role_fps, roles, cache)
                groups = [torch.tensor(np.unique([rows[i]["role_pair"][side] for i in fit],
                                                 return_inverse=True)[1]) for side in (0, 1)]
            seed = args.seed + fold * 100 + (int(task[-1]) if task.startswith("bank") else 0)
            for name in pending:
                start = time.perf_counter()
                if name in ("rf", "xgb"):
                    prediction, _ = fit_predict(rows, structure, y, fit, evaluate, name, seed, "typed")
                    parameters = np.nan
                else:
                    desc = {
                        "role_fingerprint": [np.zeros((len(ids), 2 * len(GEOMETRY)), dtype=np.float32)],
                        "role_geometry": [features["legacy_geometry"]],
                        "role_quantum": [features[key] for key in ("legacy_geometry", "electronic", "global")],
                    }[name]
                    prep = role_prep(fps, cond, desc, features, len(fit))
                    if name == "role_fingerprint":
                        prep["fcb"], prep["fcl"] = np.zeros_like(prep["fcb"]), np.zeros_like(prep["fcl"])
                    prediction, parameters = fit_role(y, ids, len(fit), prep, groups, args.epochs, seed)
                assert np.isfinite(prediction).all()
                elapsed = time.perf_counter() - start
                temp = out / f"{prefix}_{name}.tmp"
                pd.DataFrame(dict(row_index=[rows[i]["index"] for i in evaluate], prediction=prediction,
                                  parameters=parameters, n_fit=len(fit), seconds=elapsed)).to_csv(temp, index=False)
                temp.replace(out / f"{prefix}_{name}.csv")
                print(args.protocol, fold, task, name, round(elapsed, 1), "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", choices=PROTOCOLS)
    parser.add_argument("--branches", nargs="+", choices=TABULAR, default=TABULAR)
    parser.add_argument("--epochs", type=int, default=65)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=524)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--evaluate-only", action="store_true")
    run(parser.parse_args())
