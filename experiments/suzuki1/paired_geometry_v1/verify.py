"""Read back a local final archive and independently recompute the scaffold primary delta."""
import json,zipfile,sys,csv
from geometry import *
stage=sys.argv[1]
fpath=out.parent/'backup'/('private_'+stage+'.zip')
meta=json.loads((HERE/('receipt_'+stage+'.json')).read_text())
assert digest(fpath)==meta['sha256']
from io import BytesIO
with zipfile.ZipFile(fpath) as z:
    manifest=json.loads(z.read('sha256.json'))
    assert len(manifest)==meta['members']
    for key,val in manifest.items():
        assert hashlib.sha256(z.read(key)).hexdigest()==val
    fi=[k for k in manifest if k.startswith('fit_')]
    assert len(fi)==150
    n=0;gain=0;hits=0;keys=[]
    for j in range(1,6):
        name='product_scaffold_'+str(j)
        ar=np.load(BytesIO(z.read('fit_'+name+'_0_RF.npz')))
        b,pred=ar['b'],ar['pred'].mean(0)
        assert np.array_equal(b,plans[name][2])
        n+=len(b);keys.extend(b)
        gain+=sum(abs(y[b]-pred[4])-abs(y[b]-pred[5]))
        chosen=sorted(range(len(b)),key=lambda i:(-pred[0,i],ids[b[i]]))[:(len(b)+9)//10]
        hits+=sum(y[b[chosen]]>=80)
    assert n==4627==len(set(keys))
    def lookup(file,**select):
        d=list(csv.DictReader((HERE/file).open()))
        return next(q for q in d if all(q[k]==v for k,v in select.items()))
    reported=lookup('paired_bootstrap.csv',scope='all',contrast='E10-E11',model='RF',protocol='product_scaffold')
    assert abs(gain/n-float(reported['gain']))<1e-8
    assert hits==int(lookup('screening.csv',model='RF',protocol='product_scaffold',arm='B0')['hits'])
    export(HERE/'restore_test.json',dict(members=len(manifest),restored_in_memory=True,fit_checkpoints=len(fi),scaffold_records=n,primary=float(gain/n),B0_hits=int(hits),passed=True))
    print('verified',n,gain/n,hits)
