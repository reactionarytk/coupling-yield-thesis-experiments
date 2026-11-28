from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rdkit
import sklearn
import xgboost
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

sys.dont_write_bytecode = True
ALL_COLUMNS = "--all-columns" in sys.argv[1:]
OUT = Path(__file__).resolve().parent
if ALL_COLUMNS:
    OUT = OUT / "all_columns"
    OUT.mkdir(exist_ok=True)
ROOT = Path.cwd()
ARCHIVE = ROOT / "00_当前论文/07_分章代码数据与结果/第三章"
DATA = ARCHIVE / "数据/E03_01_三套数据与角色特征接口"
CODE = ARCHIVE / "代码/E03_02_电子特征与验证集选择/suzuki_evidence_completion_20261016/feature_experiments.py"
OLD_RESULTS = ARCHIVE / "结果/E03_02_电子特征与验证集选择/正式电子特征结果/perera"
SPEC = importlib.util.spec_from_file_location("chapter3_experiment", CODE)
ch3 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ch3)
ch3.ROOT = ROOT
ch3.SOURCE = ROOT / "reaction-center-platform/experiments/suzuki_feature_validation"

source_pairs = {
    ch3.SOURCE / "results/categorical_baselines/suzuki_hte_5760_normalized.csv": DATA / "results/categorical_baselines/suzuki_hte_5760_normalized.csv",
    ch3.SOURCE / "results/substrate_component_mapping.csv": DATA / "results/substrate_component_mapping.csv",
    ROOT / "suzuki_template_aligned_validation_20261011/results/template_derived_atom_indices.csv": DATA / "模板接口/template_derived_atom_indices.csv",
}
source_pairs.update({
    ch3.SOURCE / f"data/random_split_{i}.tsv": DATA / f"Perera/官方划分/random_split_{i}.tsv"
    for i in range(10)
})
source_hashes = {}
for live, archived in source_pairs.items():
    sha = hashlib.sha256(live.read_bytes()).hexdigest()
    assert sha == hashlib.sha256(archived.read_bytes()).hexdigest(), str(live)
    source_hashes[live.relative_to(ROOT).as_posix()] = sha

roles = ("boryl", "leaving")
df, blocks, cats, numeric, audit = ch3.make_features("perera")
_, mapping, *_ = ch3.tables("perera")
assert len(df) == 5760 and df.original_index.is_unique and df.pair_key.nunique() == 15
assert df.yield_pct.between(0, 100).all()
assert set(mapping.component_id) == set(df.boryl_component_id) | set(df.leaving_component_id)
old_cheap = blocks["cheap"].copy()
n_local = 256
n_global = 10
n_scalar_site = 4
width = n_local + n_global + n_scalar_site
assert old_cheap.shape == (len(df), 2 * width)
global_cols = np.r_[n_local:n_local+n_global, width+n_local:width+n_local+n_global]
local_cols = np.r_[0:n_local, width:width+n_local]
global_features = old_cheap[:, global_cols]
correct_local = old_cheap[:, local_cols]
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_local, includeChirality=False)
near_fps = {}
other_fps = {}
audit_centers = []
for row in mapping.itertuples(index=False):
    mol = Chem.MolFromSmiles(row.molecule_smiles)
    center = int(row.center_carbon_index_0b)
    handle = int(row.handle_atom_index_0b)
    atom = mol.GetAtomWithIdx(center)
    assert atom.GetAtomicNum() == 6 and mol.GetBondBetweenAtoms(center, handle) is not None
    sym = Chem.CanonicalRankAtoms(mol, breakTies=False, includeChirality=False)
    candidates = [
        a.GetIdx() for a in mol.GetAtoms()
        if a.GetAtomicNum() == 6 and a.GetIsAromatic() == atom.GetIsAromatic()
        and a.IsInRing() == atom.IsInRing() and sym[a.GetIdx()] != sym[center]
    ]
    truth = gen.GetFingerprint(mol, fromAtoms=[center])
    candidates = sorted(i for i in candidates if gen.GetFingerprint(mol, fromAtoms=[i]) != truth)
    # Nearest non-equivalent carbon is the primary perturbation.
    # Score-free ordering uses graph distance then the saved atom index.
    distances = Chem.GetDistanceMatrix(mol)[center]
    near = min(candidates, key=lambda i: (distances[i], i))
    # Pick the most distant distinct alternative as a sensitivity check.
    near_fp = gen.GetFingerprint(mol, fromAtoms=[near])
    others = [i for i in candidates if gen.GetFingerprint(mol, fromAtoms=[i]) != near_fp]
    other = min(others, key=lambda i: (-distances[i], i))
    row_audit = {
        "component_id": row.component_id, "molecule_smiles": row.molecule_smiles,
        "index_source": row.index_source, "reference_center_0b": center, "handle_0b": handle,
        "eligible_wrong_centers": len(candidates),
    }
    for label, idx, target in (("near", near, near_fps), ("other", other, other_fps)):
        alt = gen.GetFingerprint(mol, fromAtoms=[idx])
        vector = np.zeros(n_local, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(alt, vector)
        target[row.component_id] = vector
        row_audit.update({
            f"{label}_center_0b": idx, f"{label}_distance_bonds": int(distances[idx]),
            f"{label}_ref_tanimoto": float(DataStructs.TanimotoSimilarity(truth, alt)),
            f"{label}_same_degree": mol.GetAtomWithIdx(idx).GetDegree() == atom.GetDegree(),
        })
    audit_centers.append(row_audit)

def pair_matrix(values):
    return np.hstack([
        np.vstack([values[cid] for cid in df[f"{role}_component_id"]]) for role in roles
    ])

near_local = pair_matrix(near_fps)
other_local = pair_matrix(other_fps)
for p in (near_local, other_local):
    assert all((p[:, s:s+n_local] != correct_local[:, s:s+n_local]).any(axis=1).all() for s in (0, n_local))
blocks_by_arm = {
    "A_Morgan": None,
    "B_global": global_features,
    "C_true_center": np.hstack([global_features, correct_local]),
    "D_wrong_near": np.hstack([global_features, near_local]),
    "D2_wrong_far": np.hstack([global_features, other_local]),
    "E_thesis_full": old_cheap,
}
assert blocks_by_arm["C_true_center"].shape == blocks_by_arm["D_wrong_near"].shape == blocks_by_arm["D2_wrong_far"].shape
pair_otf = df.loc[df.leaving_component_id=="substrate_02", "pair_key"].nunique()
splits = list(ch3.splits("perera", df))
assert len(splits) == 21
y = df.yield_pct.to_numpy(float)
old = pd.read_csv(OLD_RESULTS / "metrics_by_split.csv", dtype={"fold": str})
old = old.loc[old.model == "xgboost"].set_index(["scheme","fold","arm"])
old_preds = pd.read_csv(OLD_RESULTS / "predictions.csv.gz", dtype={"fold": str})
old_preds = old_preds.loc[(old_preds.model == "xgboost") & old_preds.arm.isin(["F0_morgan", "F1_cheap"])]
pd.DataFrame(audit_centers).to_csv(OUT / "center_audit.csv", index=False, encoding="utf-8-sig")
old_methods = {"A_Morgan": "F0_morgan", "E_thesis_full": "F1_cheap"}
metrics = []
prediction_rows = []
repro_errors = []
master_indices = np.arange(len(df))
started = time.monotonic()
# With a fixed estimator and seed, evaluate all arms on each identical split.
for scheme, fold, tr, te in splits:
    assert len(np.intersect1d(tr,te)) == 0 and np.array_equal(np.sort(np.r_[tr,te]),master_indices)
    if scheme.startswith("leave_"):
        role = scheme.removeprefix("leave_")
        assert set(df.iloc[te][f"{role}_component_id"]) == {fold}
        assert fold not in set(df.iloc[tr][f"{role}_component_id"])
    else:
        assert (len(tr),len(te)) == (4032,1728)
    rows = pd.DataFrame({
        "scheme":scheme,"fold":fold,"row_id":df.iloc[te].row_id.to_numpy(),
        "original_index":df.iloc[te].original_index.to_numpy(),"pair_key":df.iloc[te].pair_key.to_numpy(),
        "y_true": y[te],
    })
    old_split = old_preds.loc[(old_preds.scheme == scheme) & (old_preds.fold == fold)]
    for arm, block in blocks_by_arm.items():
        actual = dict(blocks)
        if block is not None: actual["cheap"] = block
        xx, zz = ch3.build_x(actual, cats, numeric, tr, te, "F0_morgan" if block is None else "F1_cheap")
        model = ch3.estimator("xgboost")
        if ALL_COLUMNS:
            model.set_params(colsample_bytree=1.0)
        model.fit(xx, y[tr])
        pred = np.clip(model.predict(zz), 0, 100)
        rows[arm] = pred
        score = ch3.score(y[te], pred)
        record = {"scheme":scheme,"fold":fold,"arm":arm,"n_train":len(tr),"n_test":len(te),
                  "retained_columns":xx.shape[1],**score}
        if arm in old_methods and not ALL_COLUMNS:
            old_arm = old_methods[arm]
            old_p = old_split.loc[old_split.arm == old_arm].set_index("row_id").loc[rows.row_id]
            assert np.array_equal(rows.original_index, old_p.original_index) and np.allclose(rows.y_true,old_p.y_true,atol=1e-10,rtol=0)
            record["archive_mae"] = float(old.loc[scheme,fold,old_arm].mae)
            record["max_prediction_diff_from_archive"] = np.max(np.abs(old_p.y_pred.to_numpy()-pred))
            repro_errors.append((scheme, fold, arm, float(record["max_prediction_diff_from_archive"]), score["mae"] - record["archive_mae"]))
        metrics.append(record)
    prediction_rows.append(rows)
    pd.DataFrame(metrics).to_csv(OUT / "metrics_by_split.csv", index=False, encoding="utf-8-sig")
    print(f"{scheme:15s} {fold:13s} {time.monotonic()-started:6.1f}s", flush=True)

m = pd.DataFrame(metrics)
p = pd.concat(prediction_rows, ignore_index=True)
p.to_csv(OUT / "paired_predictions.csv.gz", index=False, compression="gzip")
summary = m.groupby(["scheme","arm"],sort=False).agg(
    splits=("fold","size"),mae=("mae","mean"),mae_sd=("mae","std"),
    rmse=("rmse","mean"),retained_min=("retained_columns","min"),retained_max=("retained_columns","max"),
).reset_index()
results = []
for scheme, sub in p.groupby("scheme",sort=False):
    for new, ref in (("B_global","A_Morgan"), ("C_true_center","B_global"),
                     ("C_true_center","D_wrong_near"), ("C_true_center","D2_wrong_far"),
                     ("E_thesis_full","C_true_center"), ("E_thesis_full","A_Morgan")):
        sub = sub.copy()
        sub["delta"] = (sub.y_true-sub[new]).abs() - (sub.y_true-sub[ref]).abs()
        per_fold = sub.groupby("fold").delta.mean()
        units = sub.groupby("pair_key" if scheme == "official70_30" else "fold").delta.mean().to_numpy()
        rng = np.random.default_rng(20261127)
        boot = rng.choice(units,(20000,len(units)),replace=True).mean(axis=1)
        results.append({
            "scheme":scheme,"new":new,"reference":ref,"delta_fold_mean":per_fold.mean(),
            "better_folds":int((per_fold < -1e-7).sum()),"folds":len(per_fold),
            "bootstrap_n_units":len(units),"delta_unit_mean":units.mean(),
            "descriptive_low":np.quantile(boot,.025),"descriptive_high":np.quantile(boot,.975),
        })
summary.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(results).to_csv(OUT / "paired_effects.csv", index=False, encoding="utf-8-sig")
run = {
    "records":len(df),"pairs":int(df.pair_key.nunique()),"manual_otf_pairs":int(pair_otf),
    "features_global":audit["cheap_per_role"]["scalar_names"][:10],
    "features_site_scalars_legacy_only":audit["cheap_per_role"]["scalar_names"][10:],
    "model":model.get_params(),
    "versions":{"rdkit":rdkit.__version__,"scikit_learn":sklearn.__version__,"xgboost":xgboost.__version__},
    "sha256":source_hashes,
    "original_table_reproduction":None if ALL_COLUMNS else {"max_abs_prediction_difference":max(abs(item[3]) for item in repro_errors),
        "max_abs_fold_mae_difference":max(abs(item[4]) for item in repro_errors)},
    "seconds":time.monotonic()-started,
}
(OUT/"run_manifest.json").write_text(json.dumps(run,ensure_ascii=False,indent=2),encoding="utf-8")
print(summary.to_string(index=False),flush=True)
print(pd.DataFrame(results).to_string(index=False),flush=True)
print(run["original_table_reproduction"],flush=True)
