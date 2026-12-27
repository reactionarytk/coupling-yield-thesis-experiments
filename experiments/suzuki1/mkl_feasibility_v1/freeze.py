"""Seal all development choices before any held-out scoring."""
from learn import *
import pandas as pd
names=['K','Kadd','Eq6','EqAdd','MKL6','Add6','MKL14']
def choose(h):
    return int(h[:,1].argmin())
def config(z,mode):
    v=z[mode][choose(z[mode]),6:]
    return [v[:6]]+([v[6:9],v[9:14]] if mode=='MKL14' else [])
def freeze():
    rows=[];traces=[];sealed={}
    for k in keys():
        a,c,b,g,cv=checks(k)
        f=O/('train_'+k+'.npz')
        z=load(f)
        sealed[k]=digest(f)
        assert z['dev']==td.gm.sha(ids[a[np.argsort(ids[a])]]) and z['n']==len(a)
        r=dict(split=k[:-2],fold=k[-1],n=len(a),K=float(z['K']),Kadd=float(z['Kadd']),Eq6=z['MKL6'][0,0],EqAdd=z['Add6'][0,0])
        for m in ('MKL6','Add6','MKL14'):
            h=z[m];j=choose(h);r[m]=h[j,0];r[m+'_step']=j
            for s,zz in enumerate(h):
                assert np.isclose(zz[2:6].sum(),zz[0])
                for v in ([zz[6:12],zz[12:15],zz[15:20]] if m=='MKL14' else [zz[6:12]]):
                    assert min(v)>-1e-11 and np.isclose(sum(v),1)
                traces.append(dict(split=k[:-2],fold=k[-1],model=m,step=s,selected=int(j==s),dev_mae=zz[0],objective=zz[1]))
        rows.append(r)
    dev=pd.DataFrame(rows);summary=[]
    for p,sub in dev.groupby('split'):
        assert len(sub)==5
        v={x:np.average(sub[x],weights=sub.n) for x in names}
        summary.append(dict(split=p,**v,gain=v['K']-v['MKL6'],win=int((sub.MKL6<sub.K).sum()),vs_eq=v['Eq6']-v['MKL6']))
    s=next(i for i in summary if i['split']==P['primary'])
    go=bool(s['gain']>=.20 and s['win']>=4 and s['vs_eq']>0)
    lock=dict(signature=SIG,protocol=digest(D/'protocol.json'),upstream=td.sign,training=sealed,outer_folds=30,grouped_inner=120,calibration_used=False,decision_expand=go)
    dest=D/'development_lock.json'
    if dest.exists():assert read(dest)==lock
    else:td.save(dest,lock)
    for nm,df in [('dev_folds',dev),('dev_summary',pd.DataFrame(summary)),('optimization',pd.DataFrame(traces))]:
        df.to_csv(D/(nm+'.csv'),index=False,float_format='%.9f')
    print(s,'expand',go)
if __name__=='__main__':freeze()
