"""Check five-neighbour and fixed chemical role baselines on the same Suzuki split."""

import json

import numpy as np
import pandas as pd
from rdkit import DataStructs, RDLogger
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, mean_absolute_error
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

from test_role_site_yield import OPTIONS, OUT, THRESHOLD, fingerprint, load_cohort, take_top, vector


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    RDLogger.DisableLog("rdApp.*")
    records, _ = load_cohort()
    pairs = [tuple(fingerprint(s) for s in r["role_pair"]) for r in records]
    fixed = csr_matrix(np.array([np.concatenate([vector(a), vector(b), vector(fingerprint(r["product"]))])
                                 for (a, b), r in zip(pairs, records)]))
    conditions = [r["cond"] for r in records]
    y = np.array([r["y"] for r in records])
    group = [r["scaffold"] for r in records]
    details = []
    fixed_oof = []
    for fold, (train, test) in enumerate(GroupKFold(5).split(pairs, groups=group), 1):
        known = [list(side) for side in zip(*(pairs[i] for i in train))]
        high = y[train] >= THRESHOLD
        scores = []
        for i in test:
            a, b = pairs[i]
            sim = (np.asarray(DataStructs.BulkTanimotoSimilarity(a, known[0])) +
                   np.asarray(DataStructs.BulkTanimotoSimilarity(b, known[1]))) / 2
            boundary = np.partition(sim, -5)[-5]
            better, tied = sim > boundary, sim == boundary
            weights = better + tied * ((5 - better.sum()) / tied.sum())
            scores.append(float((weights @ high) / weights.sum()))
        weight = take_top(np.asarray(scores), .10)
        details.append(dict(fold=fold, ap=average_precision_score(y[test] >= THRESHOLD, scores),
                            precision=float(weight @ (y[test] >= THRESHOLD) / weight.sum()),
                            top10_true_yield=float(weight @ y[test] / weight.sum())))
        encoder = DictVectorizer(dtype=np.float32).fit([conditions[i] for i in train])
        tr = hstack([fixed[train], encoder.transform([conditions[i] for i in train])]).tocsr()
        te = hstack([fixed[test], encoder.transform([conditions[i] for i in test])]).tocsr()
        ridge = Ridge(alpha=20, solver="lsqr").fit(tr, y[train]).predict(te).clip(0, 100)
        tree = XGBRegressor(**OPTIONS).fit(tr, y[train]).predict(te).clip(0, 100)
        log = LogisticRegression(C=.1, solver="liblinear", max_iter=500, random_state=524).fit(tr, high)
        score = log.predict_proba(te)[:, 1]
        fixed_oof.append(pd.DataFrame({"old_csv_row_index": [records[i]["index"] for i in test],
                                       "fold": fold, "y": y[test], "ridge": ridge, "xgb": tree,
                                       "high": score, "neighbor_high": scores}))
    out = pd.DataFrame(details)
    out.to_csv(OUT / "suzuki_role_neighbor_high.csv", index=False)
    rules = pd.concat(fixed_oof, ignore_index=True)
    rules.to_csv(OUT / "suzuki_fixed_role_baselines.csv", index=False)
    print(json.dumps({"neighbor":out.drop(columns="fold").mean().to_dict(),
                      "fixed_role_mae": {key: mean_absolute_error(rules.y, rules[key]) for key in ["ridge", "xgb"]}}))


if __name__ == "__main__":
    main()
