"""Check paired signs, selection traces and summarize independent reconstruction."""
from pathlib import Path
import numpy as np,pandas as pd
import json,os
D=Path(__file__).resolve().parent
O=Path(os.environ['KS_RUN'])
def read(p):return json.loads(p.read_text('utf8'))
locks=read(D/'lock.json')
def details():
    rows=[]
    for k in locks['files']:
        d=read(O/('fit_'+k+'.json'))
        r=read(O/('ref_'+k+'.json'))
        u=set(r['E3s']['cols'])
        v={j[0][0] for j in d['paths']['E4']}
        v6=d['paths']['E6']
        rows.append(dict(split=k[:-2],same=int(u==v),neither=int(not u|v),both=int(bool(u and v)),ridge=len(u),krr=len(v),
            unique_krr=len(v-u),shared=len(u&v),group=len(v6),moved=int(d['paths']['E5']!=v6),
            interaction=int(any(op!='direct' for cols,op,e in v6)),numeric=int(any(cols[0]<46 for cols,op,e in v6))))
        assert len([j for j in d['trace'] if j['step']==0 and 'name' in j])==2*(46+8+24)
        for step in d['trace']:
            if step['accepted'] and 'why' in step:
                assert step['why']=='eligible' and all(step[j][0]>=.05 and step[j][1]>=3 for j in ['delta','net'])
    return pd.DataFrame(rows).groupby('split').sum().to_dict('index')
if __name__=='__main__':
    info=dict(overlap=details())
    for p in ['devcheck','recheck']:
        vals=[read(O/(p+'_'+k+'.json'))['errors'] for k in locks['files']]
        info[p]={name:max(x[name] for x in vals) for name in vals[0]}
    assert max(info['devcheck'].values())<.001
    assert max(info['recheck'].values())<.0001
    df=pd.read_csv(D/'metrics.csv').set_index(['split','model'])
    table=pd.read_csv(D/'paired.csv')
    checks=0
    for i,r in table.iterrows():
        a,b=(r.split,r.reference),(r.split,r.target)
        if a in df.index and b in df.index:
            assert abs(df.loc[a,'mae']-df.loc[b,'mae']-r.gain)<2e-8
            checks+=1
    assert table.primary.sum()==1
    info['arithmetic_checks']=checks
    print(info)
    (D/'independent.json').write_text(json.dumps(info,indent=2),'utf8')
