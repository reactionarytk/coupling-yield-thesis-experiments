"""Structure-only transfer to the public Crystal-Yield Suzuki patent records."""

import ast
import csv
import json

import numpy as np
import pandas as pd
from rdkit import RDLogger

from phase2_calibration import COMPARISONS, compare_fold, fit_predict, inner_bank, paired, point_metrics
from phase2_inputs import EXTERNAL, INPUT, OUTPUT, inputs, structural_role, structure_matrix
from test_role_site_yield import canonical


CONDITIONS = ("catalysts", "bases", "solvents", "ligands")


def source_records():
    if EXTERNAL.is_file():
        with EXTERNAL.open(encoding="utf-8-sig", newline="") as file:
            yield from csv.DictReader(file)
        return
    for part in ("het", "homo"):
        source = INPUT / f"suzuki_from_arom_USPTO_parsed_{part}.txt"
        with source.open(encoding="utf-8") as file:
            for line in file:
                parsed = ast.literal_eval(line)
                (a, b, products), = parsed["rx"]
                yield {
                    "source_file": f"crystal_yield_uspto_{part}.txt",
                    "substrate_1": a,
                    "substrate_2": b,
                    "products": " | ".join(products),
                    "yield_pct": parsed["yield"],
                    **{c: " | ".join(sorted(map(str, parsed[c]))) for c in CONDITIONS},
                }


def external_rows(training):
    seen, rows = set(), []
    blocked = {r["pair"] for r in training}
    sides = [set(r["role_pair"][j] for r in training) for j in (0,1)]
    counts = dict(input=0,invalid_or_ambiguous=0,training_pair_overlap=0,duplicate=0)
    for number, record in enumerate(source_records(), 1):
        counts["input"] += 1
        pair = tuple(sorted(canonical(record[col]) for col in ("substrate_1", "substrate_2")))
        product = canonical(record["products"]) if "|" not in record["products"] else ""
        role = structural_role(pair) if all(pair) else None
        y = float(record["yield_pct"])
        if not role or not product or not 0 <= y <= 100:
            counts["invalid_or_ambiguous"] += 1
            continue
        if pair in blocked:
            counts["training_pair_overlap"] += 1
            continue
        conditions = [tuple(sorted(record.get(c, "").split(" | "))) for c in CONDITIONS]
        key = (pair, product, y, *conditions)
        if key in seen:
            counts["duplicate"] += 1
            continue
        seen.add(key)
        fresh = [role[j] not in sides[j] for j in (0, 1)]
        rows.append(dict(index=number, role_pair=role, pair=pair, product=product, y=y,
                         family_file=record["source_file"], both_new=all(fresh)))
    assert not ({r["pair"] for r in rows} & blocked)
    counts.update(tested=len(rows), test_pairs=len({r["pair"] for r in rows}),
                  both_roles_new=sum(r["both_new"] for r in rows),high=sum(r["y"]>=80 for r in rows),
                  reported_ge90=sum(r["y"]>=90 for r in rows),
                  source_parts=pd.Series([r["family_file"] for r in rows]).value_counts().to_dict())
    return rows, counts


def run():
    RDLogger.DisableLog("rdApp.*")
    OUTPUT.mkdir(parents=True,exist_ok=True)
    training = inputs()
    test, counts = external_rows(training)
    rows = training+test
    y = np.array([r["y"] for r in rows])
    keys = np.array([r["index"] for r in rows])
    group = np.array([r["scaffold"] for r in training]+[repr(r["pair"]) for r in test])
    regime = np.array([r["family_file"] for r in test])
    train,te = np.arange(len(training)), np.arange(len(training),len(rows))
    fp = structure_matrix(rows)
    picks,metrics,full=[],[],[]
    for name in ("rf","xgb"):
        bank,_=inner_bank(rows,fp,y,keys,train,group,name,524,"structure")
        pred,_=fit_predict(rows,fp,y,train,te,name,524,"structure")
        qoof,scores=compare_fold(bank,pred,keys[te],y[te],group[te],"crystal_yield",1,name,524,
                                 "frozen_transfer",regimes=regime)
        picks.append(qoof)
        metrics.extend(scores)
        both=np.array([r["both_new"] for r in test])
        for description,mask in [("all",np.ones(len(te),dtype=bool)),("both_substrates_new",both)]:
            if mask.any():
                full.append(dict(model=name,cohort=description,n=int(mask.sum()),**point_metrics(y[te][mask],pred[mask])))
        print("Crystal-Yield",name,counts["tested"],round(full[-2]["mae"] if len(full)>=2 else full[-1]["mae"],4),flush=True)
    all_picks=pd.concat(picks,ignore_index=True)
    (OUTPUT/"external_cohort.json").write_text(json.dumps(counts,indent=2),encoding="utf-8")
    pd.DataFrame(metrics).to_csv(OUTPUT/"external_candidates.csv",index=False)
    pd.DataFrame(full).to_csv(OUTPUT/"external_full_metrics.csv",index=False)
    paired(all_picks,COMPARISONS).to_csv(OUTPUT/"external_paired.csv",index=False)


if __name__=="__main__":
    run()
