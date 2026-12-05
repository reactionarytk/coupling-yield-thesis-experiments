"""Freeze original and inner-fitted blends, then score ranking and calibration."""

import argparse
from itertools import combinations

import numpy as np
import pandas as pd
from rdkit import RDLogger
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack, vstack
from sklearn.metrics import average_precision_score, r2_score

from cohort import yield_band
from fusion_graph import MODES, prediction_dir as graph_dir
from fusion_splits import fold_plan
from fusion_tabular import TABULAR, prediction_dir as tabular_dir
from phase2_calibration import BUDGETS, TARGET_YIELD, candidate_mask, point_metrics, ranks
from phase2_features import stats_ci
from phase2_inputs import PROTOCOLS, inputs
from quantum_descriptors import OUTPUT

ORIGINAL = ("gin", "role_geometry", "gine")
ENHANCED = ("gin", "role_quantum", "gine_site")
BANK_MEMBERS = (*ORIGINAL, "role_quantum", "gine_site", "rf")
FIXED = {"fixed_two": dict(zip(ORIGINAL[:2], (.60, .40))),
         "fixed_three": dict(zip(ORIGINAL, (.35, .20, .45)))}
ADAPTIVE = {"adaptive_three": ORIGINAL, "adaptive_three_rf": (*ORIGINAL, "rf"),
            "adaptive_quantum_three": ENHANCED, "adaptive_quantum_rf": (*ENHANCED, "rf")}
MEMBERS = (*MODES, *TABULAR)


def minimum_mae(prediction, actual):
    n, p = prediction.shape
    pred = csr_matrix(prediction)
    residual = -eye(n, format="csr")
    inequalities = vstack([hstack([pred, residual]), hstack([-pred, residual])], format="csr")
    equality = csr_matrix(np.r_[np.ones(p), np.zeros(n)][None, :])
    solution = linprog(np.r_[np.zeros(p), np.full(n, 1 / n)], A_ub=inequalities,
                       b_ub=np.r_[actual, -actual], A_eq=equality, b_eq=[1.],
                       bounds=(0, None), method="highs")
    if not solution.success:
        raise ValueError(solution.message)
    w = solution.x[:p].clip(min=0)
    return w / w.sum()


def collect(protocol, fold, task, keys, branches, args, seed=None, graph_epochs=None):
    prefix = f"{protocol}_{fold}_{task}_{args.seed if seed is None else seed}"
    result, info = {}, []
    for name in branches:
        directory = (graph_dir(graph_epochs or args.graph_epochs, args.batch, args.mc)
                     if name in MODES else tabular_dir(args.role_epochs))
        saved = pd.read_csv(directory / f"{prefix}_{name}.csv").set_index("row_index")
        assert saved.index.is_unique and set(saved.index) == set(keys)
        result[name] = saved.loc[keys, "prediction"].to_numpy()
        info.append(dict(protocol=protocol, fold=fold, stage=task, model=name,
                         n_fit=int(saved["n_fit"].iloc[0]), n_score=len(saved),
                         parameters=saved.parameters.iloc[0], seconds=float(saved.seconds.iloc[0])))
    frame = pd.DataFrame(result, index=keys)
    assert np.isfinite(frame).all().all()
    return frame, info


def compose(frame, weights):
    return frame[list(weights)].to_numpy() @ np.array(list(weights.values()))


def summary(records, protocol):
    results, comparisons = [], []
    y_bands = yield_band(records.y.to_numpy())
    methods = [key for key in records.columns if key not in {"y", "group", "fold", "row_index"}]
    for model in methods:
        valid = records[model].notna()
        segments = [("all", valid)]
        segments.extend((label, valid & (y_bands == label)) for label in np.unique(y_bands))
        for cohort, mask in segments:
            if not mask.any():
                continue
            y = records.loc[mask, "y"].to_numpy()
            pred = records.loc[mask, model].to_numpy()
            results.append(dict(protocol=protocol, model=model, cohort=cohort, n=len(y),
                                r2=r2_score(y, pred) if cohort == "all" else np.nan,
                                **point_metrics(y, pred)))
    pairs = [("fixed_three", "fixed_two"), ("fixed_three", "gine"), ("fixed_three", "rf"),
             ("gine_site", "gine"), ("role_quantum", "role_geometry"),
             ("role_geometry", "role_fingerprint"), ("adaptive_three", "fixed_three"),
             ("adaptive_three_rf", "adaptive_three"), ("adaptive_three_rf", "rf"),
             ("adaptive_quantum_three", "adaptive_three"), ("adaptive_quantum_rf", "adaptive_quantum_three"),
             ("adaptive_quantum_rf", "rf"), ("inner_selected_fusion", "rf")]
    if "fixed_three_multiseed" in methods:
        pairs.append(("fixed_three_multiseed", "fixed_three"))
    if "fixed_three_graph_long" in methods:
        pairs.extend([("gin_long", "gin"), ("gine_long", "gine"),
                      ("fixed_three_graph_long", "fixed_three"), ("fixed_three_graph_long", "rf")])
    for a, b in pairs:
        covered = records[[a, b]].notna().all(axis=1)
        compare = records[covered]
        difference = abs(compare[a] - compare.y) - abs(compare[b] - compare.y)
        comparisons.append(dict(protocol=protocol, a=a, b=b, n=len(compare), **stats_ci(compare.group, difference)))
    save(protocol, "fusion_full", results)
    save(protocol, "fusion_paired", comparisons)


def screening(keys, y, pred):
    rank, _ = ranks(pred, keys)
    high = y >= TARGET_YIELD
    average_precision = float(average_precision_score(high, pred))
    for budget in BUDGETS:
        mask = candidate_mask(rank, budget)
        precision = float(high[mask].mean())
        yield budget, mask, dict(n=int(mask.sum()), pool=len(y), hits=int(high[mask].sum()),
                                 positives=int(high.sum()), precision=precision,
                                 prevalence=float(high.mean()), recall=float(high[mask].sum() / high.sum()),
                                 ap=average_precision)


def save(protocol, name, rows):
    pd.DataFrame(rows).to_csv(OUTPUT / f"{name}_{protocol}.csv", index=False)


def evaluate(args):
    RDLogger.DisableLog("rdApp.*")
    rows = inputs()
    key = np.asarray([row["index"] for row in rows])
    y = np.asarray([row["y"] for row in rows])
    trace, weights, associations, timings, gates, calibration = [], [], [], [], [], []
    for fold, dev, cal, test, group, bank in fold_plan(rows, args.protocol):
        base_parts = []
        for stage, fit, valid in bank:
            frame, info = collect(args.protocol, fold, stage, key[valid], BANK_MEMBERS, args)
            assert all(row["n_fit"] == len(fit) for row in info)
            frame["y"] = y[valid]
            timings.extend(info)
            base_parts.append(frame)
        folds = pd.concat(base_parts)
        assert folds.index.is_unique and set(folds.index) == set(key[dev])
        residual = folds[list(BANK_MEMBERS)].sub(folds.y, axis="index")
        residual_correlation = residual.corr()
        associations.extend(dict(fold=fold, a=a, b=b, pearson=residual_correlation.loc[a, b])
                            for a, b in combinations(BANK_MEMBERS, 2))
        blends = dict(FIXED)
        for name, members in ADAPTIVE.items():
            w = minimum_mae(folds[list(members)].to_numpy(), folds.y.to_numpy())
            blends[name] = dict(zip(members, w))
        bank_mae = {name: float(abs(compose(folds, w) - folds.y).mean()) for name, w in blends.items()}
        chosen = min(bank_mae, key=bank_mae.get)
        weights.extend(dict(fold=fold, model=name, branch=branch, weight=w, development_oof_mae=bank_mae[name],
                            inner_selected=(name == chosen)) for name, blend in blends.items() for branch, w in blend.items())
        whole, info = collect(args.protocol, fold, "evaluate", key[np.r_[cal, test]], MEMBERS, args)
        assert all(row["n_fit"] == len(dev) for row in info)
        timings.extend(info)
        for name, w in blends.items():
            whole[name] = compose(whole, w)
        whole["inner_selected_fusion"] = whole[chosen]
        if args.multiseed:
            for model in ORIGINAL:
                additional_seeds = (1524, 2524, 3524, 4524) if model == "role_geometry" else (1524, 2524)
                averages = [whole[model].to_numpy()]
                for seed in additional_seeds:
                    add, info = collect(args.protocol, fold, "evaluate", key[np.r_[cal, test]], (model,), args, seed)
                    timings.extend({**row, "model": f"{model}_seed{seed}"} for row in info)
                    averages.append(add[model].to_numpy())
                whole[f"{model}_multiseed"] = np.mean(averages, axis=0)
            whole["fixed_three_multiseed"] = compose(whole, {f"{key}_multiseed": value for key, value in
                                                           FIXED["fixed_three"].items()})
        if args.long_graph_epochs:
            longer, info = collect(args.protocol, fold, "evaluate", key[np.r_[cal, test]], ("gin", "gine"),
                                   args, graph_epochs=args.long_graph_epochs)
            timings.extend({**row, "model": f"{row['model']}_long"} for row in info)
            for name in longer:
                whole[f"{name}_long"] = longer[name]
            whole["fixed_three_graph_long"] = compose(
                whole, {"gin_long": .35, "role_geometry": .20, "gine_long": .45})
        for model, column in whole.items():
            observed = column.loc[key[test]].to_numpy()
            cal_estimates = column.loc[key[cal]].to_numpy()
            cal_rank, _ = ranks(cal_estimates, key[cal])
            for budget, mask, gate in screening(key[test], y[test], observed):
                gates.append(dict(fold=fold, model=model, budget=budget, **gate))
                cal_mask = candidate_mask(cal_rank, budget)
                deltas = {"uncalibrated": 0., "global_residual": np.median(y[cal] - cal_estimates),
                          "candidate_residual": np.median(y[cal][cal_mask] - cal_estimates[cal_mask])}
                for variant, delta in deltas.items():
                    estimate = np.clip(observed[mask] + delta, 0, 100)
                    calibration.append(pd.DataFrame(dict(fold=fold, model=model, budget=budget, method=variant,
                                                         group=group[test][mask], y=y[test][mask], prediction=estimate)))
        whole = whole.loc[key[test]].copy()
        whole["y"], whole["group"], whole["fold"], whole["row_index"] = y[test], group[test], fold, key[test]
        trace.append(whole)
    results = pd.concat(trace, ignore_index=True)
    assert results.row_index.is_unique
    results.to_csv(OUTPUT / f"fusion_oof_{args.protocol}.csv", index=False)
    summary(results, args.protocol)
    save(args.protocol, "fusion_weights", weights)
    save(args.protocol, "fusion_residual_correlation", associations)
    save(args.protocol, "fusion_training_cost", timings)
    gate_table = pd.DataFrame(gates)
    all_gates = []
    for (name, budget), sub in gate_table.groupby(["model", "budget"]):
        n, pool, hits, positives = sub[["n", "pool", "hits", "positives"]].sum()
        all_gates.append(dict(model=name, budget=budget, n=n, pool=pool, hits=hits,
                              precision=hits/n, recall=hits/positives, baseline=positives/pool,
                              enrichment=(hits/n)/(positives/pool), average_precision=sub.ap.mean()))
    save(args.protocol, "fusion_screening", all_gates)
    saved_candidates = pd.concat(calibration, ignore_index=True)
    scored, comparison = [], []
    for (model, budget), part in saved_candidates.groupby(["model", "budget"]):
        variants = {}
        for name, scores in part.groupby("method"):
            variants[name] = abs(scores.prediction.to_numpy() - scores.y.to_numpy())
            scored.append(dict(model=model, budget=budget, method=name, n=len(scores),
                               **point_metrics(scores.y.to_numpy(), scores.prediction.to_numpy())))
        groups = part[part.method == "uncalibrated"].group
        comparison.extend(dict(model=model, budget=budget, a=name, b="uncalibrated",
                               n=len(groups), **stats_ci(groups, variants[name] - variants["uncalibrated"]))
                          for name in ("global_residual", "candidate_residual"))
    save(args.protocol, "fusion_calibration", scored)
    save(args.protocol, "fusion_calibration_paired", comparison)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", choices=PROTOCOLS)
    parser.add_argument("--graph-epochs", type=int, default=18)
    parser.add_argument("--batch", type=int, default=384)
    parser.add_argument("--role-epochs", type=int, default=65)
    parser.add_argument("--seed", type=int, default=524)
    parser.add_argument("--mc", type=int, default=1)
    parser.add_argument("--multiseed", action="store_true")
    parser.add_argument("--long-graph-epochs", type=int)
    evaluate(parser.parse_args())
