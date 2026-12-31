"""Secondary readout check, same held-out queries. No model selection."""
from base import *
import pandas as pd
def summary():
    rows=[]
    timing=pd.read_csv(D/'diagnostics.csv')
    for s in splits:
        y=[];means=[];both=[];svg=[]
        for k in keys:
            if k[:-2]!=s:continue
            a,c,b,g,cv=checks(k);r=np.load(O/('kernel_'+k+'.npz'))
            assert np.array_equal(r['idx'],b)
            y.extend(td.y[b])
            means.append(np.column_stack([r[x+'_mean'] for x in ['K2','K3','K4','K5','K6','Hay']]))
            both.append(np.column_stack([r[x] for x in ['K2','K3','K4','K5','K6','Hay']]))
            svg.append(np.column_stack([r[x+'SVR'] for x in ['K6','Hay']]))
        yy=np.asarray(y)[:,None]
        a=abs(np.vstack(means)-yy).mean(0)
        b=abs(np.vstack(both)-yy).mean(0)
        c=abs(np.vstack(svg)-yy).mean(0)
        for j,x in enumerate(['K2','K3','K4','K5','K6','Hay']):
            part=timing[(timing.split==s)&(timing.method==x)]
            rows.append(dict(split=s,method=x,n=len(y),mean_only_mae=a[j],combined_mae=b[j],svr_mae=c[j-4] if j>=4 else '',
                             all_zero=int(part.no_hit.sum()),zero_cells=np.average(part.zero_cell,weights=part.test*part.fit),
                             mean_top=np.average(part.mean_top,weights=part.test),gram_rank_proxy=part.participation_rank.mean()))
    table(D/'ablation.csv',rows)
if __name__=='__main__':summary()
