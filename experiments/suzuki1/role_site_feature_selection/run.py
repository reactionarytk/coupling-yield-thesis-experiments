"""Nested RSIFS experiment. Restricted row-level outputs stay in --output."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import multiprocessing as mp
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import vstack
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from xgboost import XGBRegressor

from chemistry import Chemistry, FIELDS, MODEL_FIELDS, NAMES, SITE, TARGETS, grouped, sha, stack, type_of

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "protocol.json").read_text())
MODELS = ("ridge", "xgb")
PORTFOLIO = dict(zip(("product_scaffold", "boryl_unseen", "leaving_unseen"), range(3)))
ALL_COLS = tuple(range(len(NAMES)))
DATA = None
OUTPUT = None


def write_json(path, value):
    path = Path(path)
    part = path.with_suffix(path.suffix + ".part")
    part.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    part.replace(path)


def seed(*parts):
    return int(np.random.SeedSequence([CFG["seed"], *parts]).generate_state(1)[0])


def config(labels):
    return SITE in labels, tuple(sorted({i for key in labels for i in TARGETS[key]}))


def number_features(labels):
    site, cols = config(labels)
    return len(cols) + int(site)


def loss(y, pred, target="mae"):
    if target == "pr_auc":
        return float(-average_precision_score(y >= CFG["high_yield"]["threshold"], pred))
    return float(np.mean(np.abs(y - pred)))


def prep(raw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        center = np.nan_to_num(np.nanmedian(raw, axis=0), nan=0.)
        scale = np.nan_to_num(np.nanstd(raw, axis=0), nan=1.)
    return center, np.where(scale > 1.e-8, scale, 1.)


def columns(raw, state, mask_only=False):
    available = np.isfinite(raw)
    med, scale = state
    values = np.where(available, (raw - med) / scale, 0).astype(np.float32)
    missing = (~available).astype(np.float32)
    return (missing,) if mask_only else (values, missing)


def model(name, state_seed):
    cfg = CFG["models"][name]
    if name == "ridge":
        return Ridge(**cfg)
    cls = XGBRegressor if name == "xgb" else RandomForestRegressor
    return cls(random_state=state_seed, **cfg)


def block_plan(x, units):
    keys, first, inv = np.unique(units.astype(str), return_index=True, return_inverse=True)
    del keys
    representative = x[first]
    if not np.allclose(representative[inv], x, equal_nan=True):
        raise ValueError("A molecule/site entity has inconsistent descriptors")
    patterns = np.packbits(np.isfinite(representative), axis=1)
    _, strata = np.unique(patterns, axis=0, return_inverse=True)
    groups = [np.flatnonzero(strata == k) for k in np.unique(strata)]
    groups = [g for g in groups if len(g) > 1 and np.isfinite(representative[g]).any()
              and not np.allclose(representative[g], representative[g[0]], equal_nan=True)]
    fraction = float(np.isin(inv, np.concatenate(groups)).mean()) if groups else 0.
    return first, inv, groups, fraction


def row_plan(mask):
    patterns = np.packbits(mask, axis=1)
    _, code = np.unique(patterns, axis=0, return_inverse=True)
    return [np.flatnonzero(code == i) for i in np.unique(code) if np.any(mask[code == i])]


def perm_index(groups, n, rng):
    mapped = np.arange(n)
    for group in groups:
        mapped[group] = rng.permutation(group)
    return mapped


def reorder_numeric(frame, raw, cols, rng):
    out = raw.copy()
    for side in (0, 1):
        for local in (False, True):
            subset = [j for j, col in enumerate(cols) if col // len(FIELDS) == side
                      and (type_of(col) != "global") == local]
            if not subset:
                continue
            batch = raw[:, subset]
            first, inv, groups, _ = block_plan(batch, frame.units[:, side, 0 if local else 1])
            mapped = perm_index(groups, len(first), rng)
            out[:, subset] = batch[first[mapped[inv]]]
    return out


def fit_predict(first, second, which, labels, rng_seed, cohort="A", variant=0,
                mask_only=False, force_site=False, replace_site=False):
    site, cols = config(labels)
    fit, test = first.cohort(cohort), second.cohort(cohort)
    if not fit.any() or not test.any():
        raise ValueError(f"Empty matched control cohort {cohort}")
    fv = variant if variant in (1, 2) else 0
    site_variant = fv if replace_site else 0
    raw_first = first.raw(fv, cohort, cols)
    raw_second = second.raw(fv, cohort, cols)
    for f, raw in ((first, raw_first), (second, raw_second)):
        if len(raw) != len(f.y):
            raise AssertionError("Feature matrix is misaligned")
    state = prep(raw_first[fit])
    blocks = []
    for k, (frame, mask, raw) in enumerate(((first, fit, raw_first), (second, test, raw_second))):
        chunks = [frame.base]
        rng = np.random.default_rng(seed(rng_seed, k, 887))
        if site or force_site:
            sf = frame.sites[site_variant]
            if variant == 3 and replace_site:
                sf = sf[perm_index(row_plan(frame.site_masks), len(raw), rng)]
            if not (mask_only and site and not force_site):
                chunks.append(sf)
            chunks.append(frame.site_masks)
        if cols:
            if variant == 3:
                raw = reorder_numeric(frame, raw, cols, rng)
            chunks.extend(columns(raw, state, mask_only))
        blocks.append(stack(*chunks)[mask])
    reg = model(which, rng_seed).fit(blocks[0], first.y[fit])
    return np.clip(reg.predict(blocks[1]), 0, 100)


def pfi(first, second, rng_seed, inner):
    state = prep(first.qm[0])
    xt, mt = columns(first.qm[0], state)
    xv, mv = columns(second.qm[0], state)
    right = (second.sites[0], second.site_masks)
    train = stack(first.base, first.sites[0], first.site_masks, xt, mt)
    test = stack(second.base, *right, xv, mv)
    reg = model("rf", rng_seed).fit(train, first.y)
    original = loss(second.y, reg.predict(test).clip(0, 100))
    mdis = reg.feature_importances_
    fp_start = first.base.shape[1]
    q_start = fp_start + 2050
    cfg = CFG["rf_rank"]
    trace = []
    for idx, (name, ix) in enumerate(TARGETS.items()):
        if name == SITE:
            mask = second.site_masks
            coverage = float(np.mean(mask.all(axis=1)))
            varying = bool(first.site_masks.any())
        else:
            mask = np.isfinite(second.qm[0][:, ix])
            coverage = float(np.mean(mask.all(axis=1)))
            varying = bool(np.any(np.std(xt[:, ix], axis=0) > cfg["fold_near_zero_sd"]))
        rng = np.random.default_rng(seed(rng_seed, idx))
        method = "row"
        rows = row_plan(mask)
        perturbations = []
        for _ in range(cfg["repeats"] if varying else 0):
            order = perm_index(rows, len(second.y), rng)
            if name == SITE:
                perturbations.append(stack(second.base, second.sites[0][order], second.site_masks, xv, mv))
            else:
                z = xv.copy()
                z[:, ix] = xv[np.ix_(order, ix)]
                perturbations.append(stack(second.base, *right, z, mv))
        scores = batch_scores(reg, perturbations, second.y, original)
        mdi = (mdis[fp_start:fp_start + 2048].sum() if name == SITE else
               mdis[q_start + np.array(ix, dtype=int)].sum())
        trace.append({"inner_fold": inner, "feature": name, "method": method,
                      "pfi_pp": float(scores.mean()) if len(scores) else 0.,
                      "repeat_sd_pp": float(scores.std(ddof=1)) if len(scores) > 1 else 0.,
                      "coverage": coverage, "permutable_fraction": sum(map(len, rows)) / len(second.y),
                      "mdi": float(mdi), "original_mae": original, "train_varying": varying})
    return reg, original, state, trace


def batch_scores(reg, parts, y, baseline):
    if not parts:
        return np.array([], dtype=float)
    pred = reg.predict(vstack(parts, format="csr")).reshape(len(parts), -1).clip(0, 100)
    return np.mean(np.abs(pred - y), axis=1) - baseline


def entity_pfi(rf, first, second, candidates, rng_seed, inner):
    reg, original, state, _ = rf
    del first
    out = []
    xv, mv = columns(second.qm[0], state)
    for idx, name in enumerate(candidates):
        ix = TARGETS[name]
        if not ix:
            continue
        subset = second.qm[0][:, ix]
        side = ix[0] // len(FIELDS)
        key = second.units[:, side, 1 if type_of(ix[0]) == "global" else 0]
        first, inv, groups, fraction = block_plan(subset, key)
        rng = np.random.default_rng(seed(rng_seed, idx, 777))
        matrices = []
        for _ in range(CFG["rf_rank"]["repeats"] if fraction else 0):
            mapped = perm_index(groups, len(first), rng)
            z = xv.copy()
            z[:, ix] = xv[np.ix_(first[mapped[inv]], ix)]
            matrices.append(stack(second.base, second.sites[0], second.site_masks, z, mv))
        gains = batch_scores(reg, matrices, second.y, original)
        out.append({"inner_fold": inner, "feature": name, "method": "entity_missing_stratified",
                    "coverage": float(np.isfinite(subset).all(axis=1).mean()),
                    "permutable_fraction": fraction, "distinct_entities": len(first),
                    "exchangeable_entities": int(sum(map(len, groups))), "original_mae": original,
                    "pfi_pp": float(gains.mean()) if len(gains) else None,
                    "repeat_sd_pp": float(gains.std(ddof=1)) if len(gains) > 1 else None})
    return out


def shortlist(rows):
    per_fold = pd.DataFrame(rows).pivot(index="feature", columns="inner_fold", values="pfi_pp")
    ranks = per_fold.rank(axis=0, ascending=False, method="min")
    s = pd.DataFrame({"mean_pfi_pp": per_fold.mean(axis=1), "positive_inner_folds": per_fold.gt(0).sum(axis=1),
                      "mean_rank": ranks.mean(axis=1), "rank_sd": ranks.std(axis=1)})
    s = s.join(pd.DataFrame(rows).groupby("feature")[["coverage", "mdi"]].mean())
    c = CFG["rf_rank"]
    chosen = s[(s.index != SITE) & (s.mean_pfi_pp > c["min_mean_exclusive"]) &
               (s.positive_inner_folds >= c["positive_inner_folds"])]
    chosen = chosen.sort_values(["mean_pfi_pp", "mean_rank"], ascending=[False, True])
    names = list(chosen.index[:c["max_numeric_groups"]]) + [SITE]
    s["candidate"] = s.index.isin(names)
    return names, s.reset_index().to_dict("records")


def has_local(name):
    return name == SITE or any(type_of(i) != "global" for i in TARGETS[name])


def detok(site, cols):
    return ([SITE] if site else []) + [NAMES[i] for i in cols]


def improvements(old, new):
    diff = np.asarray(old) - np.asarray(new)
    return float(diff.mean()), int(sum(diff > 0))


def qualifies(gain, wins, target="mae"):
    c = CFG["search"]
    lim = c["min_mean_pr_auc_gain"] if target == "pr_auc" else c["min_mean_mae_gain_pp"]
    return gain >= lim and wins >= c["min_fold_wins"]


def run_model(which, inner, outer, candidates, stability, rng_seed, context):
    trace, validation, feature_details, oof, high = [], [], {}, [], []

    @lru_cache(None)
    def scores(site, cols, cohort="A", variant=0, mask_only=False, force_site=False, replace_site=False):
        labels = detok(site, cols)
        results = []
        for i, (ft, fv) in enumerate(inner):
            results.append(fit_predict(ft, fv, which, labels, seed(rng_seed, i), cohort,
                                       variant, mask_only, force_site, replace_site))
        return tuple(results)

    def losses(labels, target="mae", cohort="A", variant=0, mask_only=False, force_site=False, replace_site=False):
        pred = scores(*config(labels), cohort, variant, mask_only, force_site, replace_site)
        return [loss(fv.y[fv.cohort(cohort)], p, target) for (_, fv), p in zip(inner, pred)]

    def validate(name, contrast, old, new, cohort="A"):
        gain, wins = improvements(old, new)
        for i, (before, after) in enumerate(zip(old, new), 1):
            validation.append({"feature": name, "contrast": contrast, "inner_fold": i, "cohort": cohort,
                               "reference_mae": before, "treatment_mae": after, "gain_pp": before-after,
                               "train_n": int(inner[i-1][0].cohort(cohort).sum()),
                               "test_n": int(inner[i-1][1].cohort(cohort).sum())})
        return gain, wins

    groups = stability
    base = losses([])
    site_base = losses([SITE])
    for name in candidates:
        versus_b = validate(name, "add_to_B", base, losses([name]))
        for_site = name != SITE
        inputs = [SITE, name] if for_site else [SITE]
        adj = (validate(name, "add_to_B_site", site_base, losses(inputs)) if for_site else versus_b)
        masks = validate(name, "values_vs_identical_masks",
                         losses(inputs, mask_only=True, force_site=for_site),
                         losses(inputs, force_site=for_site))
        primary = adj if for_site else versus_b
        loc = None
        alt = None
        if has_local(name):
            right = losses(inputs, cohort="B")
            wrong = losses(inputs, cohort="B", variant=1, replace_site=not for_site)
            loc = validate(name, "wrong_near_minus_correct", wrong, right, "B")
            if all(ft.cohort("B2").any() and fv.cohort("B2").any() for ft, fv in inner):
                alt_right = losses(inputs, cohort="B2")
                alt_wrong = losses(inputs, cohort="B2", variant=2, replace_site=not for_site)
                alt = validate(name, "wrong_far_minus_correct", alt_wrong, alt_right, "B2")
            perm = losses(inputs, cohort="B", variant=3, replace_site=not for_site)
            validate(name, "permuted_minus_correct", perm, right, "B")
        valid = qualifies(*primary) and qualifies(*masks)
        specific = bool(valid and loc is not None and qualifies(*loc) and alt is not None and qualifies(*alt))
        feature_details[name] = {"class": "B" if specific else "A" if valid else "C",
                                 "B_gain_pp": versus_b[0], "B_wins": versus_b[1],
                                 "B_site_gain_pp": primary[0], "B_site_wins": primary[1],
                                 "mask_control_gain_pp": masks[0], "mask_control_wins": masks[1],
                                 "site_gain_pp": loc[0] if loc else None, "site_wins": loc[1] if loc else None,
                                 "far_site_gain_pp": alt[0] if alt else None, "far_site_wins": alt[1] if alt else None}

    def search_menu(menu, stage, target="mae"):
        selected = []
        start = losses([], target)
        for round_id in range(1, CFG["search"]["forward_rounds"] + 1):
            options = []
            for name in sorted(menu):
                proposal = selected + [name]
                if name in selected or number_features(proposal) == number_features(selected):
                    continue
                candidate_loss = losses(proposal, target)
                gain, wins = improvements(start, candidate_loss)
                options.append((gain, wins, name, candidate_loss))
            good = [x for x in options if qualifies(x[0], x[1], target)]
            winner = max(good, key=lambda x: (x[0], x[1], x[2]), default=None)
            for gain, wins, name, l in options:
                trace.append({"stage": stage, "target": target, "move": "add", "round": round_id,
                              "feature": name, "before": "|".join(selected), "after_count": number_features(selected + [name]),
                              "gain": gain, "winning_folds": wins, "mean_loss": float(np.mean(l)),
                              "accepted": winner is not None and name == winner[2]})
            if winner is None:
                break
            selected.append(winner[2])
            start = winner[3]
        for round_id in range(1, CFG["search"]["backward_rounds"] + 1):
            options = []
            for name in selected:
                proposal = [x for x in selected if x != name]
                l = losses(proposal, target)
                gain, wins = improvements(start, l)
                options.append((gain, wins, name, l, len(proposal) < len(selected)))
            tol = CFG["search"]["min_mean_mae_gain_pp"] if target == "mae" else CFG["search"]["min_mean_pr_auc_gain"]
            good = [x for x in options if x[0] >= -tol and sum(np.asarray(x[3]) - start <= tol) >= 3]
            winner = max(good, key=lambda x: (x[0], x[1], x[2]), default=None)
            for gain, wins, name, l, _ in options:
                trace.append({"stage": stage, "target": target, "move": "remove", "round": round_id,
                              "feature": name, "before": "|".join(selected),
                              "after_count": number_features([x for x in selected if x != name]),
                              "gain": gain, "winning_folds": wins, "mean_loss": float(np.mean(l)),
                              "accepted": winner is not None and name == winner[2]})
            if winner is None:
                break
            selected.remove(winner[2])
            start = winner[3]
        return selected

    all_labels = list(MODEL_FIELDS)
    optimized = search_menu(candidates, "E5")
    final_menu = [x for x, v in feature_details.items()
                  if (v["class"] == "B" if has_local(x) else v["class"] == "A")]
    final = search_menu(final_menu, "E6")
    general = [x for x, v in feature_details.items() if v["class"] in ("A", "B")]
    selected_site, selected_cols = config(final)
    types = Counter((i // len(FIELDS), type_of(i)) for i in selected_cols)
    mdimap = {x["feature"]: x["mdi"] for x in groups}
    top_k_cols, random_cols = [], [[] for _ in range(CFG["random_trials"])]
    rng = np.random.default_rng(seed(rng_seed, 163))
    for (side, kind), count in sorted(types.items()):
        pool = [i for i in ALL_COLS if i // len(FIELDS) == side and type_of(i) == kind]
        top_k_cols.extend(sorted(pool, key=lambda i: (-mdimap[NAMES[i]], NAMES[i]))[:count])
        for rep in random_cols:
            rep.extend(int(i) for i in rng.choice(pool, count, replace=False))
    arms = {"E0": [], "E1": all_labels, "E2": detok(selected_site, top_k_cols), "E4": candidates,
            "E5": optimized, "E6": final, **{f"E3_{i+1:02d}": detok(selected_site, cols)
            for i, cols in enumerate(random_cols)}}
    ft, fv = outer

    @lru_cache(None)
    def generate(site, cols, cohort="A", variant=0, mask_only=False, force_site=False, replace_site=False):
        return fit_predict(ft, fv, which, detok(site, cols), rng_seed, cohort, variant,
                           mask_only, force_site, replace_site)

    def predict(labels, arm, cohort="A", variant=0, mask_only=False, force_site=False, replace_site=False):
        p = generate(*config(labels), cohort, variant, mask_only, force_site, replace_site)
        frame = fv.cohort(cohort)
        for i, value in zip(np.flatnonzero(frame), p):
            oof.append({"arm": arm, "cohort": cohort, "row_id": int(fv.ids[i]), "actual": float(fv.y[i]),
                        "predicted": float(value), "group": str(context["group"][fv.pos[i]]),
                        "in_B": bool(fv.matched[i]), "in_B2": bool(fv.matched[i] and fv.distinct[i])})
        return p

    for arm, labels in arms.items():
        predict(labels, arm)
    predict([SITE], "SITE_only")
    predict(detok(True, selected_cols), "SITE_plus_selected_numeric")
    predict(final, "E6_masks_only", mask_only=True)
    local_selected = any(type_of(i) != "global" for i in selected_cols)
    failure = []
    if selected_site or local_selected:
        force_site = local_selected and not selected_site
        move_site = selected_site and not local_selected
        predict(final, "E6B", "B", force_site=force_site)
        predict(final, "E7", "B", 1, force_site=force_site, replace_site=move_site)
        predict(final, "E8", "B", 3, force_site=force_site, replace_site=move_site)
        if ft.cohort("B2").any() and fv.cohort("B2").any():
            predict(final, "E6B2", "B2", force_site=force_site)
            predict(final, "E7_alt", "B2", 2, force_site=force_site, replace_site=move_site)
    else:
        failure.append("E7/E8 final site controls inapplicable: no local feature selected")
        if selected_cols:
            predict(final, "E6_global_perm_reference", "B")
            predict(final, "E8_global", "B", 3)
    diag = next((name for name in candidates if name != SITE and has_local(name)), None)
    for prefix, name in (("local_morgan", SITE), ("ranked_local", diag)):
        if name is None:
            failure.append("No stable local quantitative candidate for outer diagnostic")
            continue
        labels = [name] if name == SITE else [SITE, name]
        predict(labels, f"{prefix}_correct", "B")
        predict(labels, f"{prefix}_near", "B", 1, replace_site=name == SITE)
        predict(labels, f"{prefix}_perm", "B", 3, replace_site=name == SITE)
        if ft.cohort("B2").any() and fv.cohort("B2").any():
            predict(labels, f"{prefix}_correct_B2", "B2")
            predict(labels, f"{prefix}_far", "B2", 2, replace_site=name == SITE)
        if name != SITE:
            predict([SITE], f"{prefix}_base", "B")
    for name in final_menu:
        labels = [SITE, name] if name != SITE else [SITE]
        baseline = [SITE] if name != SITE else []
        predict(labels, f"candidate:{name}")
        predict(baseline, f"candidate_base:{name}")
    high_final = search_menu(candidates, "high_yield", "pr_auc")
    for tag, labels in (("base", []), ("selected_AP", high_final), ("selected_MAE", final)):
        p = generate(*config(labels))
        # The same regression predictions are used as a monotonic score for threshold screening.
        order = np.lexsort((fv.ids.astype(np.uint64) * np.uint64(11400714819323198485), p))
        labels_true = fv.y >= CFG["high_yield"]["threshold"]
        top = labels_true[order[-max(1, round(len(order) * .10)):]]
        high.append({"arm": tag, "features": labels, "pr_auc_ap": -loss(fv.y, p, "pr_auc"),
                     "precision_at_10pct": float(top.mean()), "recall_at_10pct": float(top.sum()/sum(labels_true)),
                     "enrichment_at_10pct": float(top.mean()/labels_true.mean()), "n": len(fv.y),
                     "n_positive": int(sum(labels_true))})
    return {"validation": validation, "subset": trace, "details": feature_details, "arms": arms,
            "general": general, "final": final, "site_specific": [x for x in final if has_local(x)],
            "diagnostic": diag, "high_yield": high, "high_selected": high_final,
            "failures": failure, "oof": oof}


def quality(outer, inner):
    out, corr = [], []
    for i, (ft, fv) in enumerate([outer, *inner]):
        x = ft.qm[0]
        med, scale = prep(x)
        correlations = pd.DataFrame(x, columns=NAMES).corr(method="spearman")
        if i == 0:
            corr = correlations.where(pd.notna(correlations), None).to_dict()
        for j, name in enumerate(NAMES):
            finite = x[:, j][np.isfinite(x[:, j])]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                sd = float(np.std(finite)) if len(finite) else None
            cc = correlations[name].drop(name).dropna()
            related = {str(k): round(float(v), 6) for k, v in cc.items() if abs(v) >= .9}
            outliers = None
            if len(finite):
                q1, q3 = np.quantile(finite, [.25, .75])
                iqr = q3 - q1
                outliers = int(np.sum((finite < q1 - 3*iqr) | (finite > q3 + 3*iqr)))
            out.append({"inner_fold": i, "feature": name, "train_n": len(x), "validation_n": len(fv.y),
                        "train_finite": len(finite), "validation_finite": int(np.isfinite(fv.qm[0][:, j]).sum()),
                        "fit_median": float(med[j]), "fit_scale": float(scale[j]), "finite_sd": sd,
                        "near_zero_variance": sd is None or sd <= 1.e-8, "iqr3_outliers_diagnostic": outliers,
                        "spearman_abs_gte_0p90": related})
        out.append({"inner_fold": i, "feature": SITE, "train_n": len(x), "validation_n": len(fv.y),
                    "train_finite": int(ft.site_masks.all(axis=1).sum()),
                    "validation_finite": int(fv.site_masks.all(axis=1).sum())})
    return out, corr


def fold_run(task):
    protocol, fold, tr, te, group = task
    part = OUTPUT / f"{protocol}_{fold}.json"
    if part.exists():
        previous = json.loads(part.read_text())
        if previous["protocol_sha256"] != sha(CFG) or previous["cache_sha256"] != DATA.audit["cache_sha256"]:
            raise ValueError("Checkpoint belongs to a different frozen run")
        return str(part)
    start = time.monotonic()
    outer = DATA.pair(tr, te)
    inner, checks = [], []
    for j, (fit, val) in enumerate(grouped(tr, group, CFG["inner_folds"]), 1):
        assert not np.intersect1d(np.r_[fit, val], te).size
        assert not set(group[fit]) & set(group[val])
        inner.append(DATA.pair(fit, val))
        checks.append({"inner_fold": j, "fit_rows": len(fit), "valid_rows": len(val),
                       "fit_id_sha256": sha(DATA.ids[fit].tolist()), "valid_id_sha256": sha(DATA.ids[val].tolist()),
                       "fit_B": int(inner[-1][0].matched.sum()), "valid_B": int(inner[-1][1].matched.sum()),
                       "fit_B2": int(inner[-1][0].cohort("B2").sum()), "valid_B2": int(inner[-1][1].cohort("B2").sum()),
                       "group_overlap": 0, "outer_test_overlap": 0})
    ft, fv = outer
    q, corr = quality(outer, inner)
    for column in corr.values():
        for name, value in column.items():
            if not np.isfinite(value):
                column[name] = None
    s = seed(PORTFOLIO[protocol], fold)
    fits = [pfi(x, y, seed(s, i), i) for i, (x, y) in enumerate(inner, 1)]
    importance = [line for *_, traces in fits for line in traces]
    candidates, stability = shortlist(importance)
    for i, (fitted, (x, y)) in enumerate(zip(fits, inner), 1):
        importance.extend(entity_pfi(fitted, x, y, candidates, seed(s, i), i))
    print(protocol, fold, "importance ready", len(candidates), round(time.monotonic()-start), flush=True)
    del fits
    fitted_models = {}
    for which in MODELS:
        fitted_models[which] = run_model(which, inner, outer, candidates, stability, s, {"group": group})
        print(protocol, fold, which, fitted_models[which]["final"], round(time.monotonic()-start), flush=True)
    rf_predictions = []
    for arm, labels in fitted_models["ridge"]["arms"].items():
        if arm not in ("E0", "E1", "E2", "E5", "E6"):
            continue
        p = fit_predict(ft, fv, "rf", labels, s)
        rf_predictions.extend({"arm": arm, "cohort": "A", "row_id": int(i), "actual": float(y),
                               "predicted": float(pred), "group": str(g), "in_B": bool(b),
                               "in_B2": bool(b and v)} for i, y, pred, g, b, v in
                              zip(fv.ids, fv.y, p, group[te], fv.matched, fv.distinct))
    mapping = [{ "row_id": int(row_id), "canonical_atom_index_0b_center_handle": sites.tolist(),
                 "role_source": str(role)} for row_id, sites, role in zip(fv.ids, fv.raw_sites, fv.role)]
    assert not set(group[tr]) & set(group[te])
    result = {"protocol": protocol, "fold": fold, "protocol_sha256": sha(CFG),
              "cache_sha256": DATA.audit["cache_sha256"], "seed": s,
              "split": {"train_size": len(tr), "test_size": len(te), "train_B": int(ft.matched.sum()),
                        "test_B": int(fv.matched.sum()), "train_B2": int(ft.cohort("B2").sum()),
                        "test_B2": int(fv.cohort("B2").sum()),
                        "train_id_sha256": sha(DATA.ids[tr].tolist()), "test_id_sha256": sha(DATA.ids[te].tolist()),
                        "split_sha256": sha([DATA.ids[tr].tolist(), DATA.ids[te].tolist(),
                                            group[tr].tolist(), group[te].tolist()]),
                        "train_test_group_overlap": 0, "train_test_row_overlap": 0, "inner": checks,
                        "test_role_provenance": dict(Counter(fv.role)), "test_ids": fv.ids.tolist(),
                        "train_ids": ft.ids.tolist(), "test_atom_mapping": mapping},
              "importance": importance, "quality": q, "correlation": corr,
              "stable": stability, "candidates": candidates, "models": fitted_models, "rf": rf_predictions,
              "elapsed_s": round(time.monotonic()-start, 1)}
    write_json(part, result)
    return str(part)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    global DATA, OUTPUT
    OUTPUT = args.output.resolve()
    if OUTPUT.is_relative_to(HERE.parents[2]):
        parser.error("Use a restricted output directory outside the source repository")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    DATA = Chemistry(HERE.parents[2], args.workspace.resolve())
    audit_path = OUTPUT / "data_audit.json"
    if audit_path.is_file() and json.loads(audit_path.read_text()) != DATA.audit:
        parser.error("Existing output belongs to different input files; use a separate directory")
    if not audit_path.is_file():
        write_json(audit_path, DATA.audit)
    from phase2_inputs import folds
    tasks = [(name, n, tr, te, g) for name in CFG["protocols"] for n, tr, te, g in folds(DATA.rows, name)]
    assert len(tasks) == len(CFG["protocols"]) * CFG["outer_folds"]
    if args.limit:
        tasks = tasks[:args.limit]
    print("Frozen RSIFS folds", len(tasks), "raw/prediction/xTB:", DATA.audit["original_rows"],
          DATA.audit["prediction_rows"], DATA.audit["xtb_success"], flush=True)
    if args.workers == 1:
        for complete in map(fold_run, tasks):
            print("Published private checkpoint", complete, flush=True)
        return
    if "fork" not in mp.get_all_start_methods():
        parser.error("Parallel run needs a fork-capable host; use --workers 1")
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        for complete in pool.map(fold_run, tasks):
            print("Published private checkpoint", complete, flush=True)


if __name__ == "__main__":
    main()
