"""Source-loop fidelity diagnostic ONLY. Adam deliberately survives across folds.
No comparison or selection uses these outputs. The condition-search test loop is not a yield fit.
"""
import beker as b
import numpy as np
import csv,sys
from pathlib import Path
D=Path(__file__).parent
def run(name):
    if all((b.H/('loop_'+name+f'_B80_{j}.npz')).exists() for j in range(1,6)):return
    x=b.design(name);m,r=b.init(x.shape[1]);total=0
    for j in range(1,6):
        tag=f'B80_{j}'; f=b.H/('loop_'+name+'_'+tag+'.npz')
        with np.load(b.H/('part_'+tag+'.npz')) as z:u,v=z['a'],z['b']
        m.set_weights([r(shape=t.shape) for t in m.get_weights()])
        assert int(m.optimizer.iterations.numpy())==total
        history=[]
        for epoch in range(30):
            h=m.fit(x[u],b.y[u]/100,epochs=1,batch_size=20,shuffle=True,verbose=0,
                    validation_data=(x[v],b.y[v]/100))
            # Original validation pass is diagnostic only. No early stopping or epoch selection.
            history.append(h.history['loss'][0])
        p=m(x[v],training=False).numpy().ravel()*100
        it=int(m.optimizer.iterations.numpy())-total
        assert it==30*((len(u)+19)//20) and np.isfinite(p).all()
        with f.with_suffix('.part').open('wb') as h:
            np.savez_compressed(h,b=v,p=p,history=history,epochs=30,optimizer_start=total,
                    updates=it,**{'weights_'+str(i):t for i,t in enumerate(m.get_weights())})
        f.with_suffix('.part').replace(f)
        print(name,j,total,it,flush=True);total+=it
names=['fine','coarse','fineLig','coarseLig']
if __name__=='__main__':
    if len(sys.argv)>1:run(sys.argv[1])
    else:
        rows=[]
        for name in names:
            for j in range(1,6):
                k=f'B80_{j}'; part=np.load(b.H/('part_'+k+'.npz'))
                for variant in ['loop_','legacy','']:
                    z=np.load(b.H/(variant+name+'_'+k+'.npz'))
                    assert np.array_equal(z['b'],part['b']) and z['epochs']==30
                    p=z['p'];obs=b.y[z['b']]
                    rows.append(dict(input=name,mode={'loop_':'repeated_fit_shared','legacy':'one_fit_shared','':'one_fit_isolated'}[variant],fold=j,epochs=30,batch=20,start=int(z['optimizer_start']),updates=int(z['updates']),mae=abs(obs-p).mean(),r2=1-((p-obs)**2).sum()/((obs-obs.mean())**2).sum()))
        with (D/'b80_diagnostic.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
