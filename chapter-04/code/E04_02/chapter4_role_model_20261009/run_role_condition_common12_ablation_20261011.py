"""Matched official-split test of xTB/DFT common12 in the existing Chapter-4 branch.

The current role-condition model receives six xTB geometry values per role.
This experiment compares geometry only, geometry+xTB common electronic values,
and geometry+DFT common electronic values, preserving the original role model,
training procedure, folds, seeds, ensemble size, and 60/40 GIN/role blend.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from data import SOURCE, load_dataset, official_split, preprocessing, group_arrays, metrics
from model import centered_loss, weight_at
from run_hybrid_official10_v1 import role_arrays
from role_condition_common12_model import RoleModelCommon12

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs" / "role_condition_common12_ablation_20261011_v2"
XTB_PATH = SOURCE / "results" / "xtb_unique_substrate_features.csv"
DFT_PATH = SOURCE / "results" / "dft_unique_substrate_features.csv"
MAPPING_PATH = SOURCE / "results" / "substrate_component_mapping.csv"
PRIOR_PATH = ROOT / "runs" / "hybrid_official10_v1" / "predictions.csv.gz"

FEATURE_COLUMNS = {
    "xTB_common12": [
        "global_homo_energy_ev", "global_lumo_energy_ev", "global_hl_gap_ev",
        "global_dipole_full_tot", "center_carbon_q", "handle_atom_q",
    ],
    "DFT_common12": [
        "global_homo_energy_ev", "global_lumo_energy_ev", "global_hl_gap_ev",
        "global_dipole_total_debye", "center_carbon_mulliken_q",
        "handle_atom_mulliken_q",
    ],
}
ARMS = ["geometry12", "geometry12_plus_xTB_common12", "geometry12_plus_DFT_common12"]
SEED_BASE = 20261009
MEMBERS = 5
EPOCHS = 430
CONFIG = dict(dim=32, rank=8, hidden=64, gated=True, feature="geometry", center_fp=True)
GIN_WEIGHT = .60


def _read_quantum(data):
    mapping = pd.read_csv(MAPPING_PATH).set_index("component_id").loc[data["ids"]]
    if mapping["handle_type"].astype(str).value_counts().to_dict() != {
        "boryl": 6, "leaving_group": 5
    }:
        raise ValueError("Expected six boryl and five leaving-group substrates")
    result = {"baseline": (np.zeros((len(data["ids"]), 6), dtype=np.float32),
                            np.zeros((len(data["ids"]), 6), dtype=np.float32))}
    for arm, path in (("xTB_common12", XTB_PATH), ("DFT_common12", DFT_PATH)):
        frame = pd.read_csv(path).set_index("component_id").loc[data["ids"]]
        if not np.array_equal(frame["handle_type"].astype(str).to_numpy(),
                              mapping["handle_type"].astype(str).to_numpy()):
            raise ValueError(f"{arm} chemical roles do not align with substrate mapping")
        values = frame[FEATURE_COLUMNS[arm]].to_numpy(dtype=np.float32)
        if values.shape != (11, 6) or not np.isfinite(values).all():
            raise ValueError(f"{arm} needs 11 complete substrates and six finite features")
        result[arm] = (values, values.copy())
    return result


def _scale_electronic(q_pair, data, train):
    """Fit role-wise scaling on unique training substrates only."""
    output = [np.zeros_like(q_pair[0]), np.zeros_like(q_pair[1])]
    stats = []
    for role_i, role in enumerate(("b", "l")):
        ids = np.unique(data[role][train])
        mean = q_pair[role_i][ids].mean(axis=0)
        std = q_pair[role_i][ids].std(axis=0)
        std = np.where(std > 1e-7, std, 1.0)
        output[role_i] = np.clip(
            (q_pair[role_i] - mean) / std, -4, 4).astype(np.float32)
        stats.append({"n_unique_train": int(len(ids)), "mean": mean.tolist(), "std": std.tolist()})
    return output[0], output[1], stats


def _summary(folds):
    rows = []
    for arm in ARMS:
        group = [row for row in folds if row["feature_set"] == arm]
        for output in ("role", "hybrid"):
            for metric in ("r2", "mae", "rmse"):
                values = np.asarray([row[output][metric] for row in group])
                rows.append({"feature_set": arm, "output": output, "metric": metric,
                             "mean": float(values.mean()),
                             "sd": float(values.std(ddof=1))})
    return rows


def _paired_effects(predictions):
    rng = np.random.default_rng(20261011)
    rows = []
    for output_col in ("role_y_pred", "hybrid_y_pred"):
        base = predictions[predictions.feature_set == "geometry12"].copy()
        base["abs_error"] = (base.y_true - base[output_col]).abs()
        base_pair = base.groupby(["split_id", "substrate_pair"]).abs_error.mean()
        base_pair.index = base_pair.index.set_names(["split_id", "substrate_pair"])
        base_pair = base_pair.groupby("substrate_pair").mean()
        for arm in ARMS[1:]:
            candidate = predictions[predictions.feature_set == arm].copy()
            candidate["abs_error"] = (candidate.y_true - candidate[output_col]).abs()
            cand_pair = candidate.groupby(["split_id", "substrate_pair"]).abs_error.mean()
            cand_pair = cand_pair.groupby("substrate_pair").mean()
            delta = (cand_pair.loc[base_pair.index] - base_pair).to_numpy()
            boot = np.asarray([rng.choice(delta, size=len(delta), replace=True).mean()
                               for _ in range(10000)])
            per_fold = []
            for split_id in range(10):
                bm = base[(base.split_id == split_id)].groupby("substrate_pair").abs_error.mean()
                cm = candidate[(candidate.split_id == split_id)].groupby("substrate_pair").abs_error.mean()
                per_fold.append(float((cm.loc[bm.index] - bm).mean()))
            rows.append({"output": output_col, "feature_set": arm,
                "mean_substrate_pair_macro_mae_delta_vs_geometry": float(delta.mean()),
                "cluster_bootstrap_95_low": float(np.quantile(boot, .025)),
                "cluster_bootstrap_95_high": float(np.quantile(boot, .975)),
                "substrate_pairs_improved": int((delta < 0).sum()),
                "folds_with_lower_mae": int(sum(value < 0 for value in per_fold)),
                "mean_fold_pair_macro_delta": float(np.mean(per_fold)),
                "uncertainty_unit": "15 substrate-pair clusters; descriptive interval"})
    return rows


def main():
    if OUT.exists():
        if any(OUT.iterdir()):
            raise FileExistsError(f"Refusing to overwrite non-empty {OUT}")
        OUT.rmdir()
    for path in (XTB_PATH, DFT_PATH, MAPPING_PATH, PRIOR_PATH):
        if not path.exists():
            raise FileNotFoundError(path)

    data = load_dataset()
    if len(data["y"]) != 5760 or len(data["pair_keys"]) != 15:
        raise ValueError("Unexpected Perera cohort")
    qm = _read_quantum(data)
    prior = pd.read_csv(PRIOR_PATH)
    prediction_lookup = {(int(r.split_id), int(r.original_index), r.family): float(r.y_pred)
                         for r in prior.itertuples()}
    for family in ("gin", "role", "hybrid"):
        if sum(1 for key in prediction_lookup if key[2] == family) != 17280:
            raise ValueError(f"Incomplete saved {family} predictions")

    OUT.mkdir(parents=True)
    folds, predictions, scaling = [], [], []
    started = time.perf_counter()
    for split_id in range(10):
        train, test = official_split(data, split_id)
        prep_base = preprocessing(data, train, feature="geometry", pair_conditions=False)
        train_ids, test_ids = role_arrays(data, train), role_arrays(data, test)
        yfit = torch.tensor(data["y"][train], dtype=torch.float32)
        role_groups = [torch.tensor(group_arrays(data, train, role), dtype=torch.long)
                       for role in ("b", "l")]
        role_pred_by_arm = {}
        # Saved Chapter-4 prediction CSV stores percentages; this branch trains
        # on the 0-1 target scale, so normalize before applying blend weights.
        frozen_gin = np.asarray([prediction_lookup[(split_id, int(data["original_index"][i]), "gin")]
                                 for i in test]) / 100.

        for arm in ARMS:
            if arm == "geometry12":
                qeb = np.zeros((len(data["ids"]), 6), dtype=np.float32)
                qel = np.zeros_like(qeb)
                q_stats = [{"n_unique_train": int(len(np.unique(data["b"][train]))),
                            "mean": [0.] * 6, "std": [1.] * 6},
                           {"n_unique_train": int(len(np.unique(data["l"][train]))),
                            "mean": [0.] * 6, "std": [1.] * 6}]
            else:
                table_name = "xTB_common12" if "xTB" in arm else "DFT_common12"
                qeb, qel, q_stats = _scale_electronic(qm[table_name], data, train)
            prep = dict(prep_base)
            prep["qeb"], prep["qel"] = qeb, qel
            scaling.append({"split_id": split_id, "feature_set": arm,
                            "boryl_electronic": q_stats[0],
                            "leaving_electronic": q_stats[1],
                            "geometry_scaling": prep_base["stats"]})
            member_predictions = []
            role_started = time.perf_counter()
            for member in range(MEMBERS):
                seed = SEED_BASE + split_id * 100000 + member * 1009
                torch.manual_seed(seed); np.random.seed(seed)
                model = RoleModelCommon12(prep, dict(CONFIG))
                optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.001)
                for epoch in range(1, EPOCHS + 1):
                    model.train(); optimizer.zero_grad(set_to_none=True)
                    err = model(*train_ids) - yfit
                    loss = err.abs().mean() + weight_at(epoch, 600, .05) * sum(
                        centered_loss(err, group) for group in role_groups)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                    optimizer.step()
                model.eval()
                with torch.no_grad():
                    member_predictions.append(model(*test_ids).numpy())
                del model, optimizer
            role_pred = np.mean(member_predictions, axis=0)
            role_pred_by_arm[arm] = role_pred
            hybrid_pred = GIN_WEIGHT * frozen_gin + (1. - GIN_WEIGHT) * role_pred
            folds.append({"split_id": split_id, "feature_set": arm,
                          "n_train": len(train), "n_test": len(test),
                          "role": metrics(data["y"][test], role_pred),
                          "hybrid": metrics(data["y"][test], hybrid_pred),
                          "role_training_seconds": time.perf_counter() - role_started})
            for i, ytrue, yp, hp in zip(test, data["y"][test] * 100.,
                                          np.clip(role_pred, 0, 1) * 100.,
                                          np.clip(hybrid_pred, 0, 1) * 100.):
                pair_idx = data["pair_keys"][int(data["pair"][i])]
                predictions.append({"split_id": split_id, "feature_set": arm,
                    "original_index": int(data["original_index"][i]),
                    "substrate_pair": " + ".join(data["ids"][int(k)] for k in pair_idx),
                    "y_true": float(ytrue), "role_y_pred": float(yp),
                    "hybrid_y_pred": float(hp)})
            pd.DataFrame(folds).to_csv(OUT / "metrics_by_split.csv", index=False,
                                       encoding="utf-8-sig")
            pd.DataFrame(predictions).to_csv(OUT / "predictions.csv.gz", index=False,
                                              compression="gzip", encoding="utf-8-sig")
            print("ARM_FOLD_COMPLETE", json.dumps(folds[-1], ensure_ascii=False), flush=True)

        # Verify that the zero-electronic arm recovers the saved Chapter-4 role
        # branch and hybrid predictions before interpreting either QM contrast.
        test_idx = test
        prior_role = np.asarray([prediction_lookup[(split_id, int(data["original_index"][i]), "role")]
                                 for i in test_idx])
        prior_hybrid = np.asarray([prediction_lookup[(split_id, int(data["original_index"][i]), "hybrid")]
                                   for i in test_idx])
        control_role = np.clip(role_pred_by_arm["geometry12"], 0, 1) * 100.
        control_hybrid = np.clip(GIN_WEIGHT * frozen_gin + .40 * role_pred_by_arm["geometry12"],
                                 0, 1) * 100.
        parity = {"split_id": split_id,
                  "max_abs_role_prediction_difference": float(np.max(np.abs(control_role - prior_role))),
                  "max_abs_hybrid_prediction_difference": float(np.max(np.abs(control_hybrid - prior_hybrid)))}
        with (OUT / "baseline_parity_by_split.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(parity) + "\n")
        print("BASELINE_PARITY", json.dumps(parity), flush=True)

    pred_frame = pd.DataFrame(predictions)
    summary = _summary(folds)
    paired = _paired_effects(pred_frame)
    pd.DataFrame(summary).to_csv(OUT / "metrics_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(paired).to_csv(OUT / "paired_feature_effects.csv", index=False,
                                 encoding="utf-8-sig")
    pd.DataFrame(scaling).to_json(OUT / "train_fold_scaling.json", orient="records",
                                   force_ascii=False, indent=2)
    protocol = {"status": "completed", "dataset": "Perera Suzuki, 5760 rows, 15 substrate pairs",
        "split": "same ten official 70/30 row splits; 4032 train and 1728 test each",
        "feature_arms": ARMS,
        "per_role_feature_dimensions": {"geometry12": 6, "geometry12_plus_xTB_common12": 12,
                                        "geometry12_plus_DFT_common12": 12},
        "feature_definition": {"existing_geometry": "six xTB geometry values per role (12 total)",
                               "xTB_common12": FEATURE_COLUMNS["xTB_common12"],
                               "DFT_common12": FEATURE_COLUMNS["DFT_common12"]},
        "model": "Existing Chapter-4 role-condition model with a separate six-to-32 electronic adapter for each chemical role; adapter outputs are added to the existing xTB geometry pathway before the same condition gate.",
        "training": {"members_per_fold": MEMBERS, "epochs": EPOCHS,
                     "optimizer": "AdamW lr=0.003, weight_decay=0.001",
                     "loss": "absolute error plus the existing matched-role centered residual term, maximum weight 0.05",
                     "seeds": "20261009 + split_id*100000 + member*1009",
                     "blend": "fixed 0.60 saved GIN + 0.40 current role branch"},
        "preprocessing": "All standardization fits use unique role-specific substrates from the training split only; geometry pipeline remains the existing Chapter-4 pipeline; electronic values are role-wise standardized and clipped to [-4,4].",
        "baseline_control": "Electronic vectors are zero; original geometry and all learned weights are retained. Saved baseline prediction parity is recorded per split.",
        "uncertainty": "Pair-cluster bootstrap resamples 15 substrate pairs; descriptive only.",
        "limitations": ["Repeated public random splits have known substrates on both sides; this is an interpolation ablation, not novel-substrate validation.",
                        "Earlier feature/model development used this public matrix, so it is not an independent blind confirmation.",
                        "No federated-learning behavior is included."],
        "elapsed_seconds": time.perf_counter() - started,
        "metrics_summary": summary, "paired_effects": paired}
    (OUT / "protocol_and_results.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    print("EXPERIMENT_COMPLETE", json.dumps({"out": str(OUT), "summary": summary,
        "paired_effects": paired, "elapsed_seconds": protocol["elapsed_seconds"]},
        ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
