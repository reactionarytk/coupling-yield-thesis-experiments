"""Rebuild choices, check point/ranking metrics and refit one kernel bank directly from the private archive."""
from assessment import *
from io import BytesIO
def check_archive(file):
    receipt=load('receipt_P2')
    assert digest(file)==receipt['sha256']
    locks=load('locks');weights=load('decisions');split=load('splits')
    assert digest(D/'decisions.json')==locks['policy']
    mt=pd.read_csv(D/'metrics.csv');screen=pd.read_csv(D/'rank.csv')
    rates={};counts=0
    with zipfile.ZipFile(file) as z:
        assert z.testzip() is None
        man=json.loads(z.read('sha256.json'))
        assert len(man)==receipt['members']==60
        for name,h in man.items():assert hashlib.sha256(z.read(name)).hexdigest()==h
        def readmem(key):
            with np.load(BytesIO(z.read(key+'.npz')),allow_pickle=False) as f:return dict(f)
        for proto in dict.fromkeys(k[:-2] for k in tasks):
            preds=[];real=[];hits=0;n=0
            for j in range(1,6):
                k=proto+'_'+str(j);a,c,b,g,cv=tasks[k];d=readmem('dev_'+k);v=readmem('out_'+k)
                assert man['out_'+k+'.npz']==locks['files'][k]
                assert np.array_equal(v['idx'],np.r_[c,b]) and np.array_equal(d['q'],np.concatenate([w for _,w in cv]))
                for p0,ix in [('dev',a),('test',b),('cal',c)]:assert sha(ids[ix])==split[k][p0]
                assert not set(g[a])&(set(g[b])|set(g[c])) and not set(g[c])&set(g[b])
                ww=choose(d['v'],y[d['q']])
                assert ww==weights[k]
                counts+=1
                if k=='product_scaffold_1':
                    checkv,x,extra=bank(a,np.r_[c,b])
                    for s,cols in ww.items():
                        base=checkv[:,:,:3].reshape(len(c)+len(b),-1) if s in ('MAE','MSE') else checkv[:,:,5]
                        assert np.allclose(base[:,cols].mean(1),v[s],rtol=0,atol=1e-7)
                point=v['MAE'][len(c):]
                real.extend(y[b]);preds.extend(point)
                take=order(point,b)[:round(.10*len(b))]
                hits+=int((y[b][take]>=80).sum());n+=len(take)
            row=mt.query('protocol==@proto and fold==0 and model=="MAE"').iloc[0]
            metrics=stats(np.array(real),np.array(preds))
            assert all(abs(row[name]-r)<1e-9 for name,r in metrics.items())
            rank=screen.query('protocol==@proto and fold==0 and model=="MAE"').iloc[0]
            assert (rank.k,rank.hits)==(n,hits)
            rates[proto]=dict(n=len(real),mae=float(metrics['mae']),hits=hits,k=n)
    rec=dict(private_sha256=receipt['sha256'],members=len(man),folds=counts,first_fold_refit_tolerance=1e-7,recomputed=rates)
    if '--record' in sys.argv:log('verification',rec)
    else:assert rec==load('verification')
    print(rec)
if __name__=='__main__':check_archive(Path(sys.argv[1]))
