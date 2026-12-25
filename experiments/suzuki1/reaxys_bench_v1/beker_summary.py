from pathlib import Path
import numpy as np
import csv,os
H=Path(os.environ['BENCH'])
D=Path(__file__).parent
y=np.load(H/'data.npz')['y']
f=[]
for name in ['fine','coarse','fineLig','coarseLig','paperfine','papercoarse','paperfineLig','papercoarseLig']:
    for legacy in ['', 'legacy']:
        for path in sorted(H.glob(legacy+name+'_*.npz')):
            k=path.stem[len(name)+len(legacy)+1:]
            z=np.load(path)
            part=np.load(H/('part_'+k+'.npz'))
            assert np.array_equal(z['b'],part['b']) and z['epochs']==30
            assert z['updates']==30*((len(part['a'])+19)//20)
            if not legacy:assert z['optimizer_start']==0
            p=z['p'];err=p-y[z['b']]
            f.append(dict(model=legacy+name,protocol=k[:-2],fold=k[-1],test=len(p),fit=len(part['a']),epochs=int(z['epochs']),batch=20,updates=int(z['updates']),start=int(z['optimizer_start']),parameters=int(z['nparam']),pred_sd=np.std(p),outside=int(np.sum((p<0)|(p>100))),mae=np.abs(err).mean(),mse=np.mean(err**2),last_fit_mse=z['history'][-1]))
assert len(f)==300
with (D/'beker_checks.csv').open('w',newline='') as g:
    w=csv.DictWriter(g,fieldnames=list(f[0]));w.writeheader();w.writerows(f)
print('folds',len(f),'epochs',sum(r['epochs'] for r in f),'minimum predicted sd',min(r['pred_sd'] for r in f))
