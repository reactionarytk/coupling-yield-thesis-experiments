"""Verify source artifacts and frozen historical metrics. No method comparisons."""
from scay import *
from restore_check import audit_all
def main():
    src=Path(os.environ['TOP'])/'private'
    manifest=src/'rsay_read/RSAY_Recovery_Manifest.json'
    assert sha(manifest.read_bytes())=='5e1925e968a880618fe3ec7eb34d0a60764d6b204413c3acf52ad26b0c193bd2'
    for entry in json.loads(manifest.read_text())['archives']:
        f=src/('rsay_read' if entry['archive'].startswith('RSAY') else 'rsifs11_persistence_readback')/entry['archive']
        assert sha(f.read_bytes())==entry['sha256']
    audit_all()
    ref=json.loads((HERE/'data_audit.json').read_text())
    perf=pd.read_csv(HERE/'p5_performance.csv')
    checks=[];hist=[]
    for k,(a,c,b,g,banks) in db.plans.items():
        t=read('p0/'+k+'.pkl')
        d=t['test']
        for sel,label in zip(selectors,['historical','RFclass','XGBclass','F0','F1','F2','target']):
            x=perf[(perf.key==k)&(perf.model==label)&(perf.cohort=='all')].iloc[0]
            hit=(db.y[b][mask(d,sel)]>=80).sum()
            assert hit==x.hits
            z=dict(key=k,selector=sel,hits=hit,N=x.K)
            if sel not in ('RFclass','XGBclass'):
                err=abs(db.y[b]-d[sel].values)[mask(d)]
                assert np.isclose(err.mean(),x.locked_MAE,atol=1e-9,rtol=0)
                z['locked_MAE']=err.mean()
            hist.append(z)
        assert len(t['cal'])==len(c)
        checks.append(dict(key=k,dev=len(a),cal=len(c),test=len(b),groups=[len(np.unique(g[x])) for x in [a,c,b]],
                   hashes=[sha(db.ids[x].tolist()) for x in [a,c,b]]))
    dump('data_audit.json',dict(source=ref,protocol_hash=sig,at80=int((db.y==80).sum()),minimum=db.y.min(),maximum=db.y.max(),
         ambiguous=int((~db.unique).sum()),splits=checks,historical_metrics_verified=True,
         coverage=dict(test='all restored',calibration='15 fresh predictions, no refits',dev='archived global and local experts, RF grid and classifier completion, gated bank predictions from fit-only halves; no independently tuned RF OOF needed or used. Target bank diagnostic uses fit-only surrogate gamma.')))
    pd.DataFrame(hist).to_csv('historical_check.csv',index=False)
    print('PASS',len(hist),'matched hits plus locked MAEs',flush=True)
if __name__=='__main__':main()
