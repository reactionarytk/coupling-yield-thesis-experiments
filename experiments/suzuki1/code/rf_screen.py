"""Check the strongest full-yield baseline on the high-yield decision task."""

import numpy as np
import pandas as pd
from rdkit import RDLogger
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

from cohort import RESULTS, load_rows, splits
from evaluate import pair_ci
from tabular import fixed_features
from test_role_site_yield import OPTIONS, fingerprint, take_top, vector

PARAMS = dict(n_estimators=160,min_samples_leaf=2,max_features=.30,n_jobs=4,random_state=524)


def main():
    RDLogger.DisableLog("rdApp.*")
    rows = load_rows()
    y = np.array([r["y"] for r in rows])
    fixed = np.stack([np.concatenate([vector(fingerprint(s)) for s in (*r["role_pair"],r["product"])]) for r in rows])
    metrics,paired = [],[]
    for proto in ("product_scaffold","boryl_unseen"):
        out = []
        for fold,tr,te,groups in splits(rows,proto):
            ex = pd.read_csv(RESULTS/f"experts_calibrated_{proto}_{fold}.csv").set_index("old_csv_row_index")
            de = pd.read_csv(RESULTS/f"descriptors_{proto}_{fold}.csv").set_index("old_csv_row_index")
            ids = [rows[i]["index"] for i in te]
            x = fixed_features(rows,tr,te,fixed)
            n = len(tr)
            rf = RandomForestClassifier(**PARAMS)
            p = rf.fit(x[:n],y[tr]>=80).predict_proba(x[n:])[:,1]
            a,b = next(GroupKFold(4).split(tr,groups=groups[tr]))
            fit,val = tr[a],tr[b]
            iv = fixed_features(rows,fit,val,fixed)
            k = len(fit)
            p_v = XGBClassifier(**OPTIONS).fit(iv[:k],y[fit]>=80).predict_proba(iv[k:])[:,1]
            pred = RandomForestRegressor(**PARAMS).fit(iv[:k],y[fit]).predict(iv[k:])
            w = take_top(p_v,.1)
            shift = float(np.median((y[val]-pred)[w>0]))
            rf_y = de.loc[ids,"rf_ecfp_fixed"].to_numpy()
            e = ex.loc[ids]
            assert np.allclose(e.y,y[te])
            result = pd.DataFrame(dict(protocol=proto,fold=fold,group=groups[te],old_csv_row_index=ids,
                                       reaction_id=[rows[i]["reaction_id"] for i in te],y=y[te],rf_p80=p,
                                       rf_reg=rf_y,rf_calibrated=(rf_y+shift).clip(0,100),xgb_p80=e.p_high.to_numpy(),
                                       xgb_calibrated=e.candidate_shift.to_numpy(),xgb_weighted=e.weighted.to_numpy(),
                                       top10=take_top(e.p_high.to_numpy(),.1)))
            for name in ("rf_p80","rf_reg","xgb_p80"):
                for frac in (.05,.10,.20,.30,.50):
                    weight=take_top(result[name].to_numpy(),frac)
                    label=result.y>=80
                    metrics.append(dict(protocol=proto,fold=fold,model=name,budget=frac,
                                        precision=weight@label/weight.sum(),ap=average_precision_score(label,result[name])))
            out.append(result)
            print(proto,fold,flush=True)
        table = pd.concat(out,ignore_index=True)
        table.to_csv(RESULTS/f"rf_screen_oof_{proto}.csv",index=False)
        for a,b in (("rf_reg","xgb_weighted"),("rf_calibrated","xgb_weighted"),("rf_calibrated","xgb_calibrated")):
            w=table.top10
            paired.append(dict(protocol=proto,a=a,b=b,mae_a=w@abs(table[a]-table.y)/w.sum(),
                               mae_b=w@abs(table[b]-table.y)/w.sum(),**pair_ci(table,a,b,w)))
    pd.DataFrame(metrics).to_csv(RESULTS/"rf_screen_by_budget.csv",index=False)
    pd.DataFrame(paired).to_csv(RESULTS/"rf_screen_paired.csv",index=False)


if __name__=="__main__":
    main()
