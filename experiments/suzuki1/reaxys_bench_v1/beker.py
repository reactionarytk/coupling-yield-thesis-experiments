"""Beker et al., Table 3 rows 2-5. Pinned public Keras makeModel, no external data."""
import warnings,sys,os,random,hashlib,ast,json
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import optimizers
from tensorflow.keras.layers import Input,Dense,Dropout
from tensorflow.keras.models import Model
from contextlib import redirect_stdout
H=Path(os.environ['BENCH'])
F=H.parent/'refs/regressor.py'
raw=F.read_bytes()
assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()=='2628c9932a1a7e81807e2f066e666ca000d7cf68'
a=ast.parse(raw);a.body=[t for t in a.body if isinstance(t,ast.FunctionDef) and t.name=='makeModel']
exec(compile(a,'pinned_regressor','exec'))
X=np.load(H/'features.npy')
y=np.load(H/'data.npz')['y']
def design(name):
    one=lambda j:keras.utils.to_categorical(X[:,j]-1,num_classes=[7,13,6][j])
    return np.hstack([one(1 if name.startswith('fine') else 2),one(0),X[:,4:1028],(X[:,3:4]-90)/100,X[:,1028:] if name.endswith('Lig') else X[:,:0]])
def init(n):
    keras.backend.clear_session()
    random.seed(10);np.random.seed(10);tf.random.set_seed(10)
    with open(os.devnull,'w') as quiet,redirect_stdout(quiet):m=makeModel(n)
    return m,tf.keras.initializers.RandomNormal()
def run(name):
    x=design(name)
    print(name,x.shape,tf.__version__,keras.__version__,flush=True)
    legacy=name.startswith('legacy')
    if legacy: x=design(name[6:]);m,r=init(x.shape[1])
    for key in json.loads((Path(__file__).parent/'splits.json').read_text()):
        if key.startswith('R90') or (legacy and not key.startswith('B80')):continue
        f=H/(name+'_'+key+'.npz')
        if f.exists() and not legacy:continue
        with np.load(H/('part_'+key+'.npz')) as z:u,v=z['a'],z['b']
        if not legacy:m,r=init(x.shape[1])
        m.set_weights([r(shape=t.shape) for t in m.get_weights()])
        start=int(m.optimizer.iterations.numpy())
        if not legacy:assert start==0
        hist=m.fit(x[u],y[u]/100,epochs=30,batch_size=20,shuffle=True,verbose=0)
        pred=m(x[v],training=False).numpy().ravel()*100
        it=int(m.optimizer.iterations.numpy())-start
        assert len(hist.history['loss'])==30 and it==30*((len(u)+19)//20) and np.isfinite(pred).all()
        data=dict(b=v,p=pred,history=hist.history['loss'],nparam=m.count_params(),epochs=30,updates=it,optimizer_start=start,**{'weights_'+str(i):t for i,t in enumerate(m.get_weights())})
        with f.with_suffix('.part').open('wb') as h:np.savez_compressed(h,**data)
        f.with_suffix('.part').replace(f)
        print(key,'saved',it,flush=True)
if __name__=='__main__':
    run(sys.argv[1]);run('legacy'+sys.argv[1])
