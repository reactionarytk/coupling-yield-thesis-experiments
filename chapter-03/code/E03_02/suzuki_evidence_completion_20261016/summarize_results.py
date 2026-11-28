import json
from pathlib import Path
import pandas as pd
HERE=Path(__file__).resolve().parent
for name in ['perera','angello','aircp']:
    p=HERE/'feature_results_v2'/name/'metrics_by_split.csv'
    if not p.exists():continue
    d=pd.read_csv(p)
    print('\nDATASET',name)
    subset=d[(d.model=='xgboost') & (~d.arm.str.contains('random'))]
    print(subset.groupby(['scheme','arm'])[['mae','r2']].mean().round(4).to_string())
    p2=HERE/'feature_results_v2'/name/'nested_selection/selection_by_outer_split.csv'
    if p2.exists():
        s=pd.read_csv(p2);print('SELECTIONS',s.groupby(['scheme','selected_arm']).size().to_string())
gp=HERE/'graph_results/seed_0/metrics_by_split.csv'
if gp.exists():
    d=pd.read_csv(gp);print('\nGRAPH');print(d.groupby('arm')[['mae','rmse','r2']].mean().round(5).to_string())
