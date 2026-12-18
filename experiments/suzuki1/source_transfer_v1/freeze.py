from train import *
assert len(tasks)==30
info={}
for k,(a,c,b,g,cv) in tasks.items():
    z=read('out_'+k)
    assert np.array_equal(z['idx'],np.r_[c,b]) and all(np.isfinite(v).all() for name,v in z.items() if name!='sig')
    info[k]=digest(H/('out_'+k+'.npz'))
log('locks',dict(policy=digest(D/'decisions.json'),files=info))
