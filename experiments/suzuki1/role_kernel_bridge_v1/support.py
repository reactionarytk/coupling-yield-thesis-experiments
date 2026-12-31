"""Exploratory decomposition of frozen mixtures. No changed predictions."""
from score import *
import score as sc
sc.kc=[('K5','K10'),('K10','K6'),('K5','K6'),('K2','K3'),('K3','K10'),('K4c','K6')]
rng=np.random.default_rng(P['seed'])
rows=[]
for s in splits:
    res=sc.measure(s,2,rng)[2]
    for r in res:r.pop('primary')
    for field in ['delta']:
        assert abs(res[0][field]+res[1][field]-res[2][field])<1e-8
    rows.extend(res)
table(D/'support.csv',rows)
