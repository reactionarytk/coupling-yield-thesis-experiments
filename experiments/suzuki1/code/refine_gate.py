"""Evaluate candidate calibration on the stronger RF-ranking gate."""

import numpy as np
import pandas as pd
from rdkit import RDLogger
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

from cohort import RESULTS, load_rows, splits
from evaluate import pair_ci
from rf_screen import PARAMS
from tabular import fixed_features
from test_role_site_yield import fingerprint, take_top, vector


def main():
    RDLogger.DisableLog("rdApp.*")
    rows = load_rows()
    y = np.array([r["y"] for r in rows])
    fixed = np.stack([np.concatenate([vector(fingerprint(s)) for s in (*r["role_pair"],r["product"])]) for r in rows])
    metrics, intervals = [],[]
    for protocol in ("product_scaffold","boryl_unseen"):
        rf = pd.read_csv(RESULTS/f"rf_screen_oof_{protocol}.csv").set_index("old_csv_row_index")
        ex = pd.read_csv(RESULTS/f"experts_calibrated_{protocol}.csv").set_index("old_csv_row_index")
        cases = []
        for fold,train,test,group in splits(rows,protocol):
            a,b = next(GroupKFold(4).split(train,groups=group[train]))
            fit,val = train[a],train[b]
            data = fixed_features(rows,fit,val,fixed)
            n = len(fit)
            f = RandomForestRegressor(**PARAMS).fit(data[:n],y[fit])
            pred = f.predict(data[n:])
            weights = take_top(pred,.1)
            shift = np.median((y[val]-pred)[weights>0])
            ids = [rows[i]["index"] for i in test]
            r,e = rf.loc[ids],ex.loc[ids]
            frame = pd.DataFrame(dict(protocol=protocol,fold=fold,group=group[test],y=y[test],
                                      old_csv_row_index=ids,reaction_id=r.reaction_id.to_numpy(),
                                      rf=r.rf_reg.to_numpy(),rf_p80=r.rf_p80.to_numpy(),
                                      xgb_p80=e.p_high.to_numpy(),rf_shift=(r.rf_reg.to_numpy()+shift).clip(0,100),
                                      xgb_weighted=e.weighted.to_numpy(),xgb_expert=e.high_expert.to_numpy(),
                                      xgb_mixed=e.mixed.to_numpy(),selected=take_top(r.rf_reg.to_numpy(),.1)))
            assert np.allclose(r.y,y[test]) and np.allclose(e.y,y[test])
            cases.append(frame)
            print(protocol,fold,flush=True)
        table = pd.concat(cases,ignore_index=True)
        table.to_csv(RESULTS/f"rf_gate_oof_{protocol}.csv",index=False)
        sel = table.selected
        for model in ("rf","rf_shift","xgb_weighted","xgb_expert","xgb_mixed"):
            error=table[model]-table.y
            metrics.append(dict(protocol=protocol,model=model,n=sel.sum(),
                                high_fraction=sel@(table.y>=80)/sel.sum(),mae=sel@abs(error)/sel.sum(),
                                bias=sel@error/sel.sum()))
        for a,b in (("rf_shift","rf"),("xgb_weighted","rf_shift"),("xgb_expert","rf_shift"),("xgb_mixed","rf_shift")):
            intervals.append(dict(protocol=protocol,a=a,b=b,**pair_ci(table,a,b,sel)))
    pd.DataFrame(metrics).to_csv(RESULTS/"rf_gate_metrics.csv",index=False)
    pd.DataFrame(intervals).to_csv(RESULTS/"rf_gate_paired.csv",index=False)


if __name__=="__main__":
    main()
