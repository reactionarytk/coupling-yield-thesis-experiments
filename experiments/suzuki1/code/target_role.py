"""Test structural information under the same candidate gate and high-yield objective."""

import json

import numpy as np
import pandas as pd
from rdkit import RDLogger
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction import DictVectorizer

from cohort import RESULTS, load_rows, splits
from tabular import blocks, predict_fit, xgb
from test_role_site_yield import take_top
from evaluate import pair_ci


def main():
    RDLogger.DisableLog("rdApp.*")
    rows = load_rows()
    y = np.array([r["y"] for r in rows])
    results, summaries = [],[]
    for proto in ("product_scaffold","boryl_unseen"):
        folds = []
        for fold,train,test,group in splits(rows,proto):
            expert = pd.read_csv(RESULTS/f"experts_{proto}_{fold}.csv").set_index("old_csv_row_index")
            locked = expert.loc[[rows[i]["index"] for i in test]]
            assert np.allclose(locked.y,y[test])
            role = json.loads((RESULTS/f"roles_{proto}_{fold}.json").read_text(encoding="utf-8"))
            _,sym,learned,correct,_,_,_,_,wrong = blocks(rows,role)
            ids = np.r_[train,test]
            n = len(train)
            cv = DictVectorizer(dtype=np.float32).fit([rows[i]["cond"] for i in train])
            c = cv.transform([rows[i]["cond"] for i in ids])
            weight = np.where(y[train]>=80,int(locked.high_weight.iloc[0]),1)
            values = {"protocol":proto,"fold":fold,"group":group[test],
                      "reaction_id":[rows[i]["reaction_id"] for i in test],"y":y[test],
                      "locked_top10":take_top(locked.p_high.to_numpy(),.1),"fixed":locked.weighted.to_numpy()}
            for key,data in {"symmetric":(sym,), "learned":(learned,),
                             "correct":(learned,correct),"wrong":(learned,wrong)}.items():
                x = hstack([*(csr_matrix(a[ids]) for a in data),c],format="csr")
                values[key] = predict_fit(xgb(),x,y[ids],np.arange(n),np.arange(n,len(ids)),weight)
            folds.append(pd.DataFrame(values))
            print(proto,fold,flush=True)
        table = pd.concat(folds,ignore_index=True)
        results.append(table)
        for a,b in (("learned","fixed"),("learned","symmetric"),("correct","learned"),("correct","wrong")):
            w = table.locked_top10
            summaries.append(dict(protocol=proto,a=a,b=b,n=w.sum(),
                                  mae_a=w@abs(table[a]-table.y)/w.sum(),
                                  mae_b=w@abs(table[b]-table.y)/w.sum(),
                                  **pair_ci(table,a,b,w)))
    pd.concat(results).to_csv(RESULTS/"target_role_oof.csv",index=False)
    out = pd.DataFrame(summaries)
    out.to_csv(RESULTS/"target_role_paired.csv",index=False)
    print(out.to_string(index=False))


if __name__=="__main__":
    main()
