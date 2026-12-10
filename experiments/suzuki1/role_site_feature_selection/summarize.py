"""Export aggregate tables and publication figures; export individual OOF locally."""
from argparse import ArgumentParser
import csv
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from chemistry import FIELDS, GLOBAL, NAMES, SITE, TARGETS, field, sha, type_of
from run import CFG, MODELS, config, write_json

ARMS = ("E0", "E1", "E2", "E4", "E5", "E6")
SHORT = ("Scaffold", "Boryl-unseen", "Leaving-unseen")
SPLITS_CN = ("产物骨架留出", "含硼底物未见", "离去侧底物未见")
PRED = {"ridge": "Ridge", "xgb": "XGBoost", "rf": "RF"}
ABOUT = [
    ("中心原子电荷", "e"), ("邻接原子平均电荷", "e"), ("邻接原子电荷标准差", "e"),
    ("邻接键 Wiberg 键级之和", "无量纲"), ("邻接键 Wiberg 键级最大值", "无量纲"),
    ("柄原子电荷", "e"), ("中心与柄原子的 Wiberg 键级", "无量纲"),
    ("中心邻接键长均值", "Å"), ("中心邻接键长标准差", "Å"),
    ("邻接键角均值", "度"), ("邻接键角标准差", "度"), ("中心与柄的键长", "Å"),
    ("相对柄键的邻接夹角均值，隐式氢口径", "度"), ("3.5 Å 球内体素占有比例", "%"),
    ("相对柄键的邻接夹角均值，显式氢口径", "度"),
    ("相对柄键的邻接夹角标准差，显式氢口径", "度"),
    ("中心到邻原子局部平面的距离", "Å"), ("相对柄键轴的最大范德华横向半径", "Å"),
    ("最高占据分子轨道能量", "eV"), ("最低未占据分子轨道能量", "eV"),
    ("LUMO 与 HOMO 的能量差", "eV"), ("偶极矩大小", "D"), ("重原子坐标非球形度", "无量纲")
]


def table(frame, path, cols=None):
    frame = pd.DataFrame(frame, columns=cols)
    frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.8g")
    return frame


def coverage(rows, name, protocol):
    x = rows[(rows.protocol == protocol) & (rows.inner_fold == 0) & (rows.feature == name)]
    return int(x.validation_finite.sum()), int(x.validation_n.sum())


def dictionary(rows, audit, condition_counts):
    expected = {n: dict(zip(("physical_meaning", "unit"), ABOUT[j % len(FIELDS)])) for j, n in enumerate(NAMES)}
    labels = [
        ("B.boryl_morgan", "含硼侧", "含硼底物整分子 Morgan", "1024位", "结构", audit["prediction_rows"]),
        ("B.leaving_morgan", "离去侧", "离去底物整分子 Morgan", "1024位", "结构", audit["prediction_rows"]),
        ("B.product_morgan", "产物", "指定目标产物整分子 Morgan", "1024位", "结构", audit["prediction_rows"]),
        ("B.reagent", "条件", "标准化试剂词条及缺失标识", "二元", "条件", condition_counts.get("Reagent")),
        ("B.catalyst", "条件", "催化剂 SMILES 规范化词条及缺失标识", "二元", "条件", condition_counts.get("CatalystSMILES")),
        ("B.solvent", "条件", "溶剂 SMILES 规范化词条及缺失标识", "二元", "条件", condition_counts.get("SolventSMILES")),
        ("B.temperature", "条件", "温度中点、跨度与缺失、未解析、多值标识", "°C/100及二元", "条件",
         audit["prediction_rows"] - audit["condition_audit"]["temperature"]["missing"] -
         audit["condition_audit"]["temperature"]["unparsed"])
    ]
    collection = []
    for name, role, meaning, unit, layer, n in labels:
        collection.append({"feature": name, "role": role, "physical_meaning": meaning, "unit": unit,
                           "level": layer, "site_required": False, "method": "项目原有口径",
                           "source": "phase2_inputs.py; source_cache.jsonl/suzuki1.csv",
                           "availability_scope": "Suzuki1 全库；非空原始词条或可解析温度",
                           "coverage_n": n, "reference_n": audit["prediction_rows"],
                           "missing_fraction": 1 - n / audit["prediction_rows"] if n is not None else None,
                           "status": "fixed"})
    for name, info in expected.items():
        kind = type_of(NAMES.index(name))
        role, key = name.split(".")
        layer = "整分子" if key in GLOBAL else "成键中心或邻域"
        reuse = key in ("buried_volume", "legacy_handle_angle_mean", "legacy_handle_angle_sd",
                        "center_plane_distance", "sterimol_bmax", "heavy_asphericity")
        method = ("归档力场构象及历史几何描述" if kind == "geometry" or key == "heavy_asphericity"
                  else "GFN2-xTB 单点")
        for p in CFG["protocols"]:
            n, denom = coverage(rows, name, p)
            collection.append({"feature": name, "role": role, **info, "level": layer,
                               "site_required": key not in GLOBAL,
                               "method": method, "source": ("fusion_tabular.py:legacy_geometry" if reuse
                               else "quantum_descriptors.py:local/parse_output") + "; work/quantum_fusion/molecules/*.json",
                               "availability_scope": p, "coverage_n": n, "reference_n": denom,
                               "missing_fraction": 1 - n / denom, "status": "candidate"})
    for p in CFG["protocols"]:
        n, denom = coverage(rows, SITE, p)
        collection.append({"feature": SITE, "role": "含硼侧、离去侧", "physical_meaning": "核验成键中心半径2的手性 Morgan",
                           "unit": "1024位×2", "level": "局部块", "site_required": True,
                           "method": "Chapter 2 折内角色与模板核验 + RDKit rooted Morgan",
                           "source": "cohort.py; phase2_features.py:rooted; source_cache.jsonl", "coverage_n": n,
                           "reference_n": denom, "missing_fraction": 1-n/denom, "availability_scope": p, "status": "candidate"})
    collection.extend([
        {"feature": "availability_masks", "role": "两侧独立", "physical_meaning": "每项数值有效性与两侧位点可用性",
         "unit": "二元", "level": "辅助", "site_required": False, "method": "有限值和已核验位点判断",
         "source": "chemistry.py; run.py", "coverage_n": audit["prediction_rows"],
         "reference_n": audit["prediction_rows"], "missing_fraction": 0., "status": "control"},
        {"feature": "historical_DFT", "role": "按历史数据集", "physical_meaning": "ORCA 电荷、能级及多极矩等",
         "unit": "依各属性", "level": "历史外部对照", "site_required": None, "coverage_n": 0,
         "reference_n": audit["prediction_rows"], "missing_fraction": 1,
         "method": "历史 ORCA 工作流，当前无可核验的 Suzuki1 逐条映射产物",
         "source": "chapter-03/code/E03_01/suzuki_feature_validation/compute_unique_substrate_dft.py; chapter-03/results/site-and-feature-selection/",
         "status": "excluded_unmatched"},
        {"feature": "historical_reference_views", "role": "按历史实验", "physical_meaning": "邻域半径、哈希尺寸和计数位的敏感性配置",
         "unit": "按配置", "level": "局部结构", "site_required": True,
         "method": "历史不同 Morgan 配置，主实验预设一个独立块以避免重复筛选相同物理内容",
         "source": "phase2_features.py:VIEWS; phase2_inputs.py:structure_matrix", "status": "reference_design"}
    ])
    return collection, expected


def condition_coverage(source, results, audit):
    if source is None:
        return {}
    path = source / "input/suzuki1.csv"
    assert sha(path.read_bytes()) == audit["input_sha256"][path.name]
    eligible = {i for r in results if r["protocol"] == "product_scaffold" for i in r["split"]["test_ids"]}
    counts = dict.fromkeys(("Reagent", "CatalystSMILES", "SolventSMILES"), 0)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for i, row in enumerate(csv.DictReader(handle), 1):
            if i in eligible:
                for field in counts:
                    counts[field] += int(bool(row[field].strip()))
    return counts


def prediction_frame(results):
    parts = []
    for res in results:
        for which in (*MODELS, "rf"):
            values = res["models"][which]["oof"] if which in MODELS else res["rf"]
            x = pd.DataFrame(values).assign(protocol=res["protocol"], fold=res["fold"], predictor=which)
            if which in MODELS and not config(res["models"][which]["final"])[1]:
                x.loc[x.arm == "E8", "arm"] = "E8_site_negative_control"
            parts.append(x)
    frame = pd.concat(parts, ignore_index=True)
    key = ["protocol", "predictor", "cohort", "arm", "row_id"]
    assert not frame.duplicated(key).any()
    frame["signed_error"] = frame.predicted - frame.actual
    frame["abs_error"] = frame.signed_error.abs()
    frame["squared_error"] = frame.signed_error ** 2
    return frame


def metrics(x):
    n = len(x)
    err = x.squared_error.sum()
    tss = ((x.actual - x.actual.mean()) ** 2).sum()
    return {"n": n, "mae": float(x.abs_error.mean()), "rmse": float(np.sqrt(err / n)),
            "r2": float(1-err/tss) if tss > 0 else None, "bias": float(x.signed_error.mean())}


def paired(frame, left, right, cohort):
    key = ["fold", "row_id"]
    a = frame[frame.arm == left]
    b = frame[frame.arm == right]
    if a.empty or b.empty:
        return None
    a, b = a.set_index(key), b.set_index(key)
    common = a.index.intersection(b.index, sort=False)
    if common.empty:
        return None
    if set(common) != set(a.index) or set(common) != set(b.index):
        raise ValueError(f"Unequal records in {left}/{right}, {cohort}")
    a, b = a.loc[common], b.loc[common]
    assert np.array_equal(a.actual, b.actual) and np.array_equal(a.group, b.group)
    differences = a.abs_error - b.abs_error
    g = a.assign(d=differences).groupby("group").d.agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(CFG["seed"])
    boots = []
    for _ in range(CFG["bootstrap_repeats"] // 100):
        replicate = g[rng.integers(len(g), size=(100, len(g)))].sum(axis=1)
        boots.extend(replicate[:, 0] / replicate[:, 1])
    lower, upper = np.quantile(boots, [.025, .975])
    return {"n": len(a), "n_folds": len(common.get_level_values("fold").unique()), "groups": len(g),
            "mae_reference": a.abs_error.mean(), "mae_treatment": b.abs_error.mean(), "gain_pp": differences.mean(),
            "ci_low": lower, "ci_high": upper,
            "decision": "positive_interval" if lower > 0 else "negative_interval" if upper < 0 else "includes_zero"}


CONTRASTS = [
    ("H1", "A", "E1", "E6", "primary"),
    ("H2_full_input", "A", "E0", "E6", "primary"),
    ("H2_quantum_given_site", "A", "SITE_only", "SITE_plus_selected_numeric", "primary"),
    ("H3", "B", "E7", "E6B", "primary"),
    ("H3_alternative", "B2", "E7_alt", "E6B2", "sensitivity"),
    ("RSIFS_vs_RF_top_k", "A", "E2", "E6", "primary"),
    ("RSIFS_vs_random", "A", "E3_mean_error", "E6", "control"),
    ("stability_vs_all", "A", "E1", "E4", "ablation"),
    ("search_gain", "A", "E4", "E5", "ablation"),
    ("site_gate_gain", "A", "E5", "E6", "ablation"),
    ("full_input_vs_masks", "A", "E6_masks_only", "E6", "control"),
    ("chemical_correspondence", "B", "E8", "E6B", "control"),
    ("site_block_correspondence", "B", "E8_site_negative_control", "E6B", "control"),
    ("global_correspondence", "B", "E8_global", "E6_global_perm_reference", "control"),
    ("local_morgan_near", "B", "local_morgan_near", "local_morgan_correct", "diagnostic"),
    ("local_morgan_far", "B2", "local_morgan_far", "local_morgan_correct_B2", "diagnostic"),
    ("local_morgan_permutation", "B", "local_morgan_perm", "local_morgan_correct", "diagnostic"),
    ("ranked_local_near", "B", "ranked_local_near", "ranked_local_correct", "diagnostic"),
    ("ranked_local_far", "B2", "ranked_local_far", "ranked_local_correct_B2", "diagnostic"),
    ("ranked_local_permutation", "B", "ranked_local_perm", "ranked_local_correct", "diagnostic"),
    ("ranked_local_added_to_site", "B", "ranked_local_base", "ranked_local_correct", "diagnostic")
]


def fold_tables(results, oof):
    comparisons, summaries = [], []
    for (p, pred), merged in oof.groupby(["protocol", "predictor"], sort=False):
        a = merged[merged.cohort == "A"]
        selection = [("A", a), ("B_Atrained", a[a.in_B])]
        if pred in MODELS:
            selection.extend((cohort, merged[merged.cohort == cohort]) for cohort in ("B", "B2"))
        for cohort, chunk in selection:
            for arm, x in chunk.groupby("arm", sort=False):
                baseline = {"protocol": p, "predictor": pred, "cohort": cohort, "arm": arm}
                summaries.append({**baseline, "fold": "all", "yield_band": "all", **metrics(x)})
                for fold, f in x.groupby("fold"):
                    summaries.append({**baseline, "fold": fold, "yield_band": "all", **metrics(f)})
                if arm in ARMS or arm in ("E6B", "E7", "E6B2", "E7_alt"):
                    labels = pd.cut(x.actual, [-np.inf, 30, 60, 79.9999999, 89.9999999, np.inf],
                                    labels=["<=30", "30-60", "60-<80", "80-<90", ">=90"])
                    for band, z in x.groupby(labels, observed=True):
                        summaries.append({**baseline, "fold": "all", "yield_band": str(band), **metrics(z)})
            names = CFG["random_trials"]
            if cohort in ("A", "B_Atrained") and pred in MODELS:
                random = [metrics(chunk[chunk.arm == f"E3_{i+1:02d}"]) for i in range(names)]
                result = pd.DataFrame(random)
                row = result.mean().to_dict()
                row.update(random_mae_sd=float(result.mae.std(ddof=1)))
                summaries.append({"protocol": p, "predictor": pred, "cohort": cohort, "arm": "E3_mean",
                                  "fold": "all", "yield_band": "all", **row})
            contrasts = list(CONTRASTS)
            if cohort == "B_Atrained":
                contrasts = [(label, cohort, left, right, "matched_A_trained") for label, c, left, right, _ in CONTRASTS
                             if c == "A" and label in ("H1", "H2_full_input", "H2_quantum_given_site", "RSIFS_vs_RF_top_k")]
            if pred == "rf":
                contrasts = [c for c in contrasts if c[0] in ("H1", "H2_full_input", "RSIFS_vs_RF_top_k")]
            chunk = chunk.copy()
            if cohort == "A" and pred in MODELS:
                r = chunk[chunk.arm.str.startswith("E3_")]
                avg = r.groupby(["fold", "row_id"], as_index=False).agg(
                    abs_error=("abs_error", "mean"), actual=("actual", "first"), group=("group", "first"))
                avg["arm"] = "E3_mean_error"
                chunk = pd.concat([chunk, avg], ignore_index=True)
            for label, c, left, right, level in contrasts:
                if cohort != c:
                    continue
                pair_scope = chunk
                if label in ("chemical_correspondence", "site_block_correspondence"):
                    pair_scope = chunk[chunk.fold.isin(chunk.loc[chunk.arm == left, "fold"])]
                v = paired(pair_scope, left, right, cohort)
                comparisons.append({"protocol": p, "predictor": pred, "cohort": cohort, "contrast": label,
                                    "reference": left, "treatment": right, "level": level,
                                    **(v or {"decision": "inapplicable_no_selected_site_or_group"})})
            for arm in [arm for arm in chunk.arm.unique() if cohort == "A" and arm.startswith("candidate:")]:
                name = arm.split(":", 1)[1]
                v = paired(chunk, "candidate_base:" + name, arm, cohort)
                if v:
                    comparisons.append({"protocol": p, "predictor": pred, "cohort": cohort,
                                        "contrast": "candidate:" + name, "reference": "candidate_base:" + name,
                                        "treatment": arm, "level": "selection_conditioned_diagnostic", **v})
    return summaries, comparisons


def flatten(results, pub, private):
    imp, stable, q, subset, validation, high, results_selected, candidates, splits, fail = ([] for _ in range(10))
    for res in results:
        common = {"protocol": res["protocol"], "fold": res["fold"]}
        use = res["split"]
        splits.append({**common, **{key: value for key, value in use.items()
                                   if key not in ("test_ids", "train_ids", "test_atom_mapping")}})
        candidates.append({**common, "split_sha256": use["split_sha256"], "candidate_features": res["candidates"],
                           "members": {x: [NAMES[i] for i in TARGETS[x]] for x in res["candidates"]}})
        for arr, key in ((imp, "importance"), (q, "quality")):
            arr.extend({**common, **x} for x in res[key])
        entity = {}
        for x in res["importance"]:
            if x["method"] == "entity_missing_stratified":
                entity.setdefault(x["feature"], []).append(x)
        for x in res["stable"]:
            rows = entity.get(x["feature"], [])
            contributions = [r["pfi_pp"] for r in rows if r["pfi_pp"] is not None]
            stable.append({**common, **x, "entity_mean_pfi_pp": float(np.mean(contributions)) if contributions else None,
                           "entity_eligible_inner_folds": len(contributions),
                           "entity_positive_inner_folds": sum(r > 0 for r in contributions),
                           "entity_mean_permutable_fraction": float(np.mean([r["permutable_fraction"] for r in rows])) if rows else None})
        for which, y in res["models"].items():
            ctx = {**common, "predictor": which}
            for arr, key in ((subset, "subset"), (validation, "validation"), (high, "high_yield")):
                arr.extend({**ctx, **x} for x in y[key])
            fail.extend({**ctx, "status": text} for text in y["failures"])
            results_selected.append({**ctx, "split_sha256": use["split_sha256"], "final": y["final"],
                                     "general": y["general"], "site_specific": y["site_specific"],
                                     "diagnostic_local": y["diagnostic"], "high_yield": y["high_selected"],
                                     "arms": y["arms"], "candidate_labels": y["details"],
                                     "noncandidate_label": "D; not retained by ranking, not exhausted by ablation",
                                     "noncandidate_features": sorted(set(TARGETS) - set(y["details"]))})
    table(imp, pub / "feature_importance.csv")
    table(stable, pub / "feature_stability.csv")
    quality = table([{**r, "spearman_abs_gte_0p90": json.dumps(r.get("spearman_abs_gte_0p90", {}))} for r in q],
                    pub / "feature_quality.csv")
    trial_cols = ["protocol", "fold", "predictor", "stage", "target", "move", "round",
                  "feature", "before", "after_count", "gain", "winning_folds", "mean_loss", "accepted"]
    subs = table(subset, pub / "subset_search.csv", trial_cols)
    table([{**r, "features": "|".join(r["features"])} for r in high], pub / "high_yield_metrics.csv")
    table(fail, pub / "failure_and_inapplicable.csv", ["protocol", "fold", "predictor", "status"])
    write_json(pub / "candidate_features.json", candidates)
    write_json(pub / "selected_features.json", results_selected)
    write_json(private / "restricted_split_and_site_index.json",
               [{"protocol": r["protocol"], "fold": r["fold"], **r["split"]} for r in results])
    return quality, subs, validation, splits, results_selected


def manifest(pub, cohort_splits, selections, stability, quality, about, audit):
    mapping = {(r["protocol"], r["fold"]): r for r in cohort_splits}
    st = {(r.protocol, r.fold, r.feature): r for r in stability.itertuples()}
    out = []
    for row in selections:
        p, fold, model = row["protocol"], row["fold"], row["predictor"]
        split = mapping[(p, fold)]
        q = quality[(quality.protocol == p) & (quality.fold == fold) & (quality.inner_fold == 0)].set_index("feature")
        tracks = []
        for item in row["final"]:
            ranked = st[(p, fold, item)]
            kind, cols = config([item])
            attributes = []
            for name in [NAMES[i] for i in cols] + ([SITE] if kind else []):
                site = name == SITE or field(NAMES.index(name)) not in GLOBAL
                role = "both fixed slots" if name == SITE else name.split(".")[0]
                stats = q.loc[name]
                attributes.append({"name": name, "meaning": about.get(name, {"physical_meaning": "正确位点局部 Morgan"})["physical_meaning"],
                                   "role": role, "site_dependent": site,
                                   "atom_index_source": "restricted_split_and_site_index.json; 0-based canonical RDKit (center, handle)" if site else None,
                                   "source": ("phase2_features.rooted; cohort.role_output" if name == SITE else
                                              "chemistry.Chemistry.numeric/globals; archived conformer/GFN2 cache"),
                                   "outer_train_coverage": stats.train_finite / stats.train_n,
                                   "outer_train_median": None if name == SITE else float(stats.fit_median),
                                   "outer_train_scale": None if name == SITE else float(stats.fit_scale)})
            tracks.append({"candidate": item, "attributes": attributes,
                           "mean_row_pfi_pp": float(ranked.mean_pfi_pp), "positive_inner_folds": int(ranked.positive_inner_folds),
                           "rank_sd": float(ranked.rank_sd),
                           "entity_mean_pfi_pp": float(ranked.entity_mean_pfi_pp) if pd.notna(ranked.entity_mean_pfi_pp) else None,
                           "entity_positive_inner_folds": int(ranked.entity_positive_inner_folds),
                           "validation": row["candidate_labels"][item]})
        out.append({"protocol": p, "outer_fold": fold, "predictor": model, "split_sha256": split["split_sha256"],
                    "train_id_sha256": split["train_id_sha256"], "test_id_sha256": split["test_id_sha256"],
                    "fit_fixed_role_order": ["boryl", "leaving"], "fixed_base": True,
                    "missing_policy": "site zero block with role masks; numeric train median, train finite SD and independent missing flags",
                    "features": tracks})
    write_json(pub / "chapter4_feature_manifest.json", {
        "reuse_rule": "Match outer training hash exactly. If using a separate calibration pool, reselect and refit solely within development rows.",
        "chapter4_comparison": "original model and RF each use both base and the same frozen features; retraining was outside this run",
        "cache_sha256": audit["cache_sha256"], "protocol_sha256": sha(CFG), "folds": out
    })


def plots(pub, results, subs, stab, metrics, ci):
    folder = pub / "figures"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "axes.titleweight": "bold"})
    blue, green, gold = "#265981", "#168374", "#b47728"

    def save(fig, name):
        path = folder / (name + ".svg")
        fig.savefig(path, bbox_inches="tight")
        clean = "\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines())
        path.write_text(clean + "\n", encoding="utf-8")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.5), layout="constrained")
    ax.set_axis_off()
    step = [(.12,.77,"Suzuki1 + verified\nroles and descriptors"),
            (.38,.77,"4 grouped inner folds\nRF permutation & stability"),
            (.68,.77,"Incremental tests\nRidge + XGBoost"),
            (.87,.39,"Matched near/far\nsite controls"),
            (.61,.12,"Limited subset search\nFreeze by outer fold"),
            (.27,.12,"Outer E0–E8 evaluation\npaired group bootstrap")]
    for x,y,label in step:
        ax.text(x,y,label,ha="center",va="center", transform=ax.transAxes,
                bbox={"boxstyle":"round,pad=.7","facecolor":"#e8f2f7","edgecolor":blue},color="#13314b")
    for (x,y,_),(u,v,_) in zip(step,step[1:]):
        rate = .39 if y == v else .29
        ax.annotate("", xy=(u+(x-u)*rate, v+(y-v)*rate), xytext=(x+(u-x)*rate,y+(v-y)*rate),
                    arrowprops={"arrowstyle":"->","color":blue,"linewidth":1.5}, xycoords="axes fraction")
    save(fig, "01_rsifs_flow")

    c = np.stack([pd.DataFrame(r["correlation"]).reindex(index=NAMES, columns=NAMES).to_numpy(float)
                  for r in results])
    with np.errstate(divide="ignore", invalid="ignore"):
        values = np.nansum(c, axis=0) / np.isfinite(c).sum(axis=0)
    fig, ax = plt.subplots(figsize=(12, 10), layout="constrained")
    im = ax.imshow(values, cmap="RdBu_r", vmin=-1, vmax=1)
    names = [x.replace("boryl.", "B:").replace("leaving.", "L:") for x in NAMES]
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=6)
    ax.set_yticks(range(len(names)), names, fontsize=6)
    ax.axhline(len(FIELDS)-.5, color="black", lw=.9)
    ax.axvline(len(FIELDS)-.5, color="black", lw=.9)
    ax.set_title("Mean fold-training Spearman correlations")
    fig.colorbar(im, ax=ax, shrink=.7)
    save(fig, "02_descriptor_correlations")

    ranks = stab.groupby("feature").agg(pfi=("mean_pfi_pp", "mean"), sd=("mean_pfi_pp", "std"),
                                        positive=("positive_inner_folds", "mean"), selection=("candidate", "mean"))
    ranks = ranks.nlargest(14, "pfi").sort_values("pfi")
    fig, axs = plt.subplots(1,2, figsize=(11,6), layout="constrained", sharey=True,
                            gridspec_kw={"width_ratios":[1.25,1]})
    axs[0].barh(ranks.index, ranks.pfi, xerr=ranks.sd, color=blue, error_kw={"alpha":.6,"lw":1})
    axs[0].axvline(0,color="#442d20",lw=.8)
    axs[0].set_xlabel("RF row permutation MAE increase (pp; SD across outer folds)")
    axs[1].barh(ranks.index, ranks.selection * 100, color=green)
    axs[1].set_xlabel("Outer folds entering shortlist (%)")
    fig.suptitle("Candidate contribution and selection stability")
    save(fig, "03_rf_importance_stability")

    fig, axs = plt.subplots(1, 2, figsize=(10,3.7), layout="constrained")
    actual = subs[(subs.target == "mae") & (subs.stage == "E5") & (subs.move == "add")]
    for ax, which in zip(axs, MODELS):
        for (_, _), z in actual[actual.predictor == which].groupby(["protocol", "fold"]):
            best = z.sort_values("gain", ascending=False).drop_duplicates("round").sort_values("round")
            if not best.empty:
                start = float(best.iloc[0].mean_loss + best.iloc[0].gain)
                successful = z[z.accepted].sort_values("round")
                count = [0, *successful.after_count.to_list()]
                trajectory = [start, *successful.mean_loss.to_list()]
                ax.plot(count, trajectory, marker="o", ms=2, alpha=.43, color=blue)
                rejected = best[~best["round"].isin(successful["round"])]
                ax.scatter(rejected.after_count, rejected.mean_loss, s=11, c=gold, marker="x")
        ax.set_xlabel("Number of numeric fields + site blocks")
        ax.set_title(PRED[which])
        ax.set_ylabel("Inner MAE (pp)")
    fig.suptitle("Inner forward search, including stopped proposals")
    save(fig, "04_subset_error_curve")

    fig, axs = plt.subplots(1,2, figsize=(10,4.2), layout="constrained", sharey=True)
    for ax, which in zip(axs, MODELS):
        for j,(arm,name,color) in enumerate((("E0","Base","#a2b4c3"),("E1","All",gold),
                                             ("E2","RF Top-K",blue),("E6","RSIFS",green))):
            view = metrics[(metrics.arm == arm) & (metrics.fold == "all") & (metrics.yield_band == "all") &
                           (metrics.cohort == "A") & (metrics.predictor == which)].set_index("protocol")
            ax.bar(np.arange(3)+(j-1.5)*.18, view.reindex(CFG["protocols"]).mae, width=.17, label=name, color=color)
        ax.set_xticks(range(3), SHORT, rotation=12)
        ax.set_title(PRED[which])
    axs[0].set_ylabel("Outer MAE (pp)")
    axs[1].legend(frameon=False, fontsize=8)
    save(fig, "05_ablation_outer")

    fig, axs = plt.subplots(1,2, figsize=(10,5.7), layout="constrained", sharex=True)
    plotted = ["H3","H3_alternative","local_morgan_near","local_morgan_far","ranked_local_near","ranked_local_far"]
    for ax, which in zip(axs, MODELS):
        view = ci[(ci.predictor == which) & ci.contrast.isin(plotted)]
        for j, (protocol, short) in enumerate(zip(CFG["protocols"],SHORT)):
            for k, contrast in enumerate(plotted):
                row = view[(view.protocol == protocol)&(view.contrast == contrast)]
                y = j*7+k
                if not row.empty and pd.notna(row.iloc[0].gain_pp):
                    a = row.iloc[0]
                    ax.hlines(y,a.ci_low,a.ci_high, color=(blue,green,gold)[k//2],lw=1.25)
                    ax.scatter(a.gain_pp,y,c=(blue,green,gold)[k//2],s=18,marker="o" if k % 2 == 0 else "D")
                elif k < 2:
                    ax.text(.02,y,"no selected local input",transform=ax.get_yaxis_transform(),fontsize=6,color="#7b7d80")
        ax.set_yticks([j*7+2.5 for j in range(3)],SHORT)
        ax.axvline(0,color="#3b4450",lw=.8,ls="--")
        ax.set_title(PRED[which])
        ax.set_xlabel("Wrong-site MAE − correct-site MAE (pp)")
        ax.invert_yaxis()
    fig.suptitle("Paired site effects: final (blue), site Morgan (green), ranked local scalar/group (gold)\nCircle: primary near rule; diamond: distinct far-rule sensitivity")
    save(fig, "06_paired_site_effects")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--public", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--workspace", type=Path, help="Authorized source workspace for condition coverage")
    args = parser.parse_args()
    pub, private = args.public.resolve(), args.private.resolve()
    if private.is_relative_to(pub):
        parser.error("Keep the private directory outside the public output tree")
    pub.mkdir(parents=True, exist_ok=True)
    results = [json.loads((private / f"{p}_{i}.json").read_text())
               for p in CFG["protocols"] for i in range(1, CFG["outer_folds"]+1)]
    assert all(r["protocol_sha256"] == sha(CFG) for r in results)
    assert len({r["cache_sha256"] for r in results}) == 1
    for p in CFG["protocols"]:
        folds = [r["split"] for r in results if r["protocol"] == p]
        tests = [v for fold in folds for v in fold["test_ids"]]
        assert len(tests) == len(set(tests))
        for r in folds:
            assert not set(r["train_ids"]) & set(r["test_ids"])
            assert set(r["train_ids"]) | set(r["test_ids"]) == set(tests)
    audit = json.loads((private / "data_audit.json").read_text())
    q, subsets, validation, splits, selected = flatten(results, pub, private)
    feat, about = dictionary(q, audit, condition_coverage(args.workspace, results, audit))
    table(feat, pub / "feature_dictionary.csv")
    stability = pd.read_csv(pub / "feature_stability.csv")
    manifest(pub, splits, selected, stability, q, about, audit)
    write_json(pub / "leakage_checks.json", {"frozen_protocol_sha256": sha(CFG), "data": audit,
               "outer_exactly_once_per_protocol": True, "test_independent_of_feature_choice_in_code": True,
               "matching_y_rows_checked_in_paired_bootstrap": True,
               "Ridge_XGB_hyperparameters_fixed": True, "split_details": splits})
    oof = prediction_frame(results)
    table(oof, private / "oof_predictions.csv")
    metric_rows, comparison_rows = fold_tables(results, oof)
    metrics_df = table(metric_rows, pub / "ablation_metrics.csv")
    ci = table(comparison_rows, pub / "paired_bootstrap.csv")
    table([*validation, *[{"protocol": r["protocol"], "predictor": r["predictor"], "cohort": r["cohort"],
                          "contrast": r["contrast"], "reference_mae": r.get("mae_reference"),
                          "treatment_mae": r.get("mae_treatment"), "gain_pp": r.get("gain_pp"),
                          "ci_low": r.get("ci_low"), "ci_high": r.get("ci_high"), "test_n": r.get("n"),
                          "scope": "outer"} for r in comparison_rows]], pub / "feature_validation.csv")
    plots(pub, results, subsets, stability, metrics_df, ci)
    from report import generate
    generate(pub, audit, splits, selected, metrics_df, ci)
    print(f"Exported {len(oof):,} private OOF rows and {len(results)} outer folds")


if __name__ == "__main__":
    main()
