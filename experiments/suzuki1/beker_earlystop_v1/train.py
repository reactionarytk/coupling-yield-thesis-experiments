"""Nested epoch selection. Each task is an independent, resumable model/outer-fold pair."""
from pathlib import Path
import os,sys,time,json,hashlib,gc
import numpy as np
D=Path(__file__).resolve().parent
V=D.parent/'reaxys_bench_v1';sys.path.insert(0,str(V))
O=Path(os.environ['STOP_OUT']).resolve()
H=Path(os.environ['BENCH']).resolve()
assert D.parents[2] not in O.parents and H!=O
cfg=json.loads((D/'protocol.json').read_text());audit=json.loads((D/'audit.json').read_text())
digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
ix=lambda x:hashlib.sha256(np.array(x,dtype='<i8').tobytes()).hexdigest()
assert digest(D/'protocol.json')==audit['protocol']
models=[a+s for s in cfg['inputs'] for a in ['','paper']]
jobs=[(m,k) for m in models for k in audit['parts']]
def save(f,**d):
 tmp=f.with_suffix('.partial')
 with tmp.open('wb') as z:np.savez_compressed(z,**d)
 tmp.replace(f)
def rule(a):
 best=0
 for i,val in enumerate(a):
  if val<a[best]:best=i
  if i+1>=50 and i-best>=20:return best+1,i+1
 return None
def init():
 global b,g,ids,original
 assert digest(H/'features.npy')==audit['features'] and digest(H/'data.npz')==audit['data']
 ids=np.load(H/'data.npz')['ids']
 import beker as b
 import beker_paper as g
 assert b.tf.__version__=='2.8.4' and b.keras.__version__=='2.8.0'
 original=b.makeModel
 b.tf.get_logger().setLevel('ERROR')
def build(x):
 net,r=b.init(x.shape[1])
 net.set_weights([r(shape=t.shape) for t in net.get_weights()])
 assert int(net.optimizer.iterations)==0 and np.isclose(float(net.optimizer.lr),.001)
 return net
def fit_inner(x,u,v,epochs):
 net=build(x)
 inputs=b.tf.constant(x[v],dtype=b.tf.float32)
 obs=b.y[v].astype('float64')
 values=[]
 class Monitor(b.keras.callbacks.Callback):
  def on_epoch_end(self,epoch,logs=None):
   p=self.model(inputs,training=False).numpy().reshape(-1)*100
   values.append((np.abs(obs-p).mean(),logs['loss'],float(p.std())))
 hist=net.fit(x[u],b.y[u]/100,batch_size=20,shuffle=True,epochs=epochs,callbacks=[Monitor()],verbose=0)
 assert len(hist.history['loss'])==epochs and int(net.optimizer.iterations)==epochs*((len(u)+19)//20)
 assert np.isfinite(values).all()
 return np.array(values)
def run(name,key):
 prefix=O/(name+'_'+key);out=prefix.with_suffix('.npz')
 if out.exists():return
 start=time.monotonic();info=audit['parts'][key]
 if name.startswith('paper'):g.paper();x=b.design(name[5:])
 else:b.makeModel=original;x=b.design(name)
 with np.load(O/('cv_'+key+'.npz')) as z:
  a=z['a'];q=z['b'];cal=z['cal'];cv=[(z['u'+str(i)],z['v'+str(i)]) for i in range(4)]
 assert ix(ids[a])==info['dev_id'] and ix(ids[q])==info['test_id'] and ix(ids[cal])==info['cal_id']
 assert [[ix(ids[u]),ix(ids[v])] for u,v in cv]==info['inner']
 assert not set(a)&(set(q)|set(cal))
 sizes=[len(v) for u,v in cv]
 end=50
 while True:
  vals=[]
  for i,(u,v) in enumerate(cv):
   f=O/(prefix.name+'_cv'+str(i)+'.npz')
   old=None
   if f.exists():
    with np.load(f) as z:
     assert z['protocol'].item()==audit['protocol']
     old=z['curve']
   if old is not None and len(old)>=end:vals.append(old[:end]);continue
   path=fit_inner(x,u,v,end)
   if old is not None:np.testing.assert_allclose(old,path[:len(old)],rtol=1e-6,atol=1e-6)
   save(f,curve=path,protocol=audit['protocol'])
   vals.append(path);gc.collect()
  pooled=np.average(np.array(vals)[:,:,0],axis=0,weights=sizes)
  decision=rule(pooled)
  if decision:break
  assert end<500,'review required without plateau; no test evaluation'
  end=min(500,end+50)
 selected,stop=decision
 lock=prefix.with_suffix('.json')
 freeze=dict(model=name,key=key,selected=selected,stop=stop,n_dev=len(a),n_cal=len(cal),sizes=sizes,protocol=audit['protocol'],mae=pooled[:stop].tolist())
 lock.write_text(json.dumps(freeze),encoding='utf-8')
 net=build(x);snapshots={}
 class Capture(b.keras.callbacks.Callback):
  def on_epoch_end(self,epoch,logs=None):
   if epoch+1 in {30,selected}:snapshots[epoch+1]=self.model.get_weights()
 n=max(30,selected)
 hist=net.fit(x[a],b.y[a]/100,epochs=n,batch_size=20,shuffle=True,verbose=0,callbacks=[Capture()])
 assert int(net.optimizer.iterations)==n*((len(a)+19)//20)
 predictions=[]
 for k in [30,selected]:
  net.set_weights(snapshots[k]);predictions.append(net(x[q],training=False).numpy().ravel()*100)
 assert np.isfinite(predictions).all()
 with np.load(H/out.name) as z:
  assert np.array_equal(z['b'],q) and z['epochs']==30 and net.count_params()==z['nparam']
  gap=np.max(np.abs(z['p']-predictions[0]))
 save(out,b=q,p30=predictions[0],p=predictions[1],e=selected,stop=stop,curve=pooled[:stop],train=hist.history['loss'],gap=gap,lock=digest(lock),**{f'w{k}_{i}':v for k,w in snapshots.items() for i,v in enumerate(w)})
 print(name,key,'best',selected,'stop',stop,'match30',gap,'seconds',round(time.monotonic()-start,1),flush=True)
 gc.collect()
if __name__=='__main__':
 init()
 for m,k in jobs[int(sys.argv[1])::int(sys.argv[2])]:run(m,k)
