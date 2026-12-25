"""Public fingerprint package defaults on private planned substrate pair and target."""
import os,sys,json,hashlib,time
from pathlib import Path
import numpy as np,pandas as pd
H=Path(os.environ['BENCH']);D=Path(__file__).parent
def vec(name):
    f=H/(name+'.npy')
    if f.exists():return np.load(f)
    d=pd.read_csv(H/'private.csv',keep_default_na=False)
    eq=(d.h+'.'+d.b+'>>'+d.p).tolist()
    if name=='DRFP':
        from drfp import DrfpEncoder
        # NumPy/Windows raises OverflowError for unsigned 32-bit hashes cast via C long.
        # Identical 32 bits and modulo 2048 as the author's int32 wrapping.
        from hashlib import blake2b
        DrfpEncoder.hash=staticmethod(lambda items: np.asarray([int(blake2b(t,digest_size=4).hexdigest(),16) for t in items],dtype=np.uint32).view(np.int32))
        x=np.asarray(DrfpEncoder.encode(eq))
        assert x.shape==(len(eq),2048)
    else:
        import torch
        from rxnfp.transformer_fingerprints import get_default_model_and_tokenizer,RXNBERTFingerprintGenerator
        m,t=get_default_model_and_tokenizer()
        print('rxnfp',next(m.parameters()).device,flush=True)
        enc=RXNBERTFingerprintGenerator(m,t)
        x=np.vstack([enc.convert_batch(eq[i:i+48]) for i in range(0,len(eq),48)])
        assert x.shape==(len(eq),256)
    assert np.isfinite(x).all()
    with f.with_suffix('.part').open('wb') as h:np.save(h,x.astype('f'))
    f.with_suffix('.part').replace(f)
    print('prepared',name,flush=True)
    return np.load(f)
def run(name,offset,n):
    import xgboost as xgb
    assert xgb.__version__=='1.5.0'
    x=vec(name);y=np.load(H/'data.npz')['y']
    keys=json.loads((D/'splits.json').read_text())
    seq=[k for k in keys if not k.startswith('B80')]
    # Optional reverse schedule for additional CPU workers. Thread count changes only execution.
    for key in (seq[offset::n] if n>0 else seq[::-1][offset::-n]):
        if n<0:
            j=seq.index(key)
            prev=[H/(name+'_'+s+'.npz') for s in seq[j%2:j:2]]
            if name=='RXNFP' or j%2==0:
                if sum(not d.exists() for d in prev)<2:continue
        f=H/(name+'_'+key+'.npz')
        if f.exists() or (os.getenv("JOB") and key!=os.getenv("JOB")):continue
        start=time.time()
        with np.load(H/('part_'+key+'.npz')) as z:a,b=z['a'],z['b']
        fit=xgb.XGBRegressor(n_estimators=999,learning_rate=.01,max_depth=12,min_child_weight=6,colsample_bytree=.6,subsample=.8,random_state=42,n_jobs=int(os.getenv("XGB_NJ","3")))
        fit.fit(x[a],y[a],verbose=False)
        pred=fit.predict(x[b])
        assert fit.get_booster().num_boosted_rounds()==999 and np.isfinite(pred).all()
        with f.with_suffix('.part').open('wb') as h:
            np.savez_compressed(h,p=pred,b=b,rounds=999,model=np.frombuffer(fit.get_booster().save_raw(),dtype='uint8'))
        f.with_suffix('.part').replace(f)
        print(name,key,round(time.time()-start,2),flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
