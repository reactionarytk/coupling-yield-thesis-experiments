"""Read-only import of trusted RSAY and paired_geometry snapshots. Never use untrusted pickle."""
import os,sys,hashlib,json,csv,time,zipfile
from pathlib import Path
from functools import lru_cache
from collections import Counter
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'paired_geometry_v1'))
import geometry as gm
from geometry import root,y,p,ids,plans,roles,digest,export,sha,R
import pandas as pd
from scipy import linalg
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from sklearn.metrics import average_precision_score
cfg=json.loads((D/'protocol.json').read_text(encoding='utf-8-sig'))
H=Path(os.environ['BY_OUT']).resolve()
assert H!=D.parents[2] and D.parents[2] not in H.parents and H!=gm.out and H!=root
H.mkdir(parents=True,exist_ok=True)
def emit(name,rows):
    df=pd.DataFrame(rows)
    assert len(df)>0
    df.to_csv(D/(name+'.csv'),index=False)
def save(name,**data):
    path=H/(name+'.npz')
    tmp=path.with_suffix('.temp')
    with tmp.open('wb') as f:np.savez_compressed(f,**data)
    tmp.replace(path)
def get(name):
    with np.load(H/(name+'.npz'),allow_pickle=False) as f:return dict(f)
def priv(path):
    with (root/'rsay'/path).open('rb') as f:sig,data=R(f).load()
    assert sig==gm.audit['protocol_sha256']
    return data
def prefix(k,i):return k+'-'+str(i)
def band(t):return (t>30).astype(int)+(t>=80).astype(int)
def splits(k):
    tr,c,te,g,banks=plans[k]
    for i,(a,b) in enumerate(banks,1):
        u,v=priv('p3/indices/'+prefix(k,i)+'.pkl')
        assert not (set(g[u])&set(g[v])) and set(u)|set(v)==set(a) and len(u)+len(v)==len(a)
        yield i+10,u,v
        yield i+20,v,u
        yield i,a,b
    yield 0,tr,te
@lru_cache(None)
def mat(code):
    v=np.load(root/'rsay/scratch'/(code+'.npy'),mmap_mode='r')
    assert v.shape==(len(y),len(y)) and v.dtype==np.float32
    return v
def anchors():
    q=json.loads((D.parent/'paired_geometry_v1/quality.json').read_text())
    assert digest(gm.out/'features.npz')==q['features_sha256']
    with np.load(gm.out/'features.npz') as f:
        assert np.array_equal(f['ids'],ids)
        return tuple(f[k] for k in ('feat','original','common','unique','status'))
feat,orig,common,unique,st=anchors()
# Numeric cache ids intentionally stay outside git.
keys=sorted({s for row in p for s in row})
codes={s:i for i,s in enumerate(keys)}
pair=np.array([[codes[s] for s in row] for row in p])
def audit():
    a=gm.boundaries()
    assert digest(root/'suzuki1/input/suzuki1.csv')==gm.audit['input_sha256']['suzuki1.csv']
    checks=json.loads((gm.out/'reference_checksums.json').read_text())
    from integrity import fingerprint
    for s in keys:
        t,r,m,k=gm.data(s)
        assert checks[k]==fingerprint(r)
    qarr=np.full((len(y),2,7),np.nan)
    for j in np.flatnonzero(orig):
        for d,s in enumerate(p[j]):
            t,r,m,k=gm.data(s)
            h=int(gm.ce[j,d,0])
            assert h>=0 and t>=0
            n=[a.GetIdx() for a in m.GetAtomWithIdx(h).GetNeighbors() if a.GetAtomicNum()>1]
            val=np.array(r['q'])[n]
            qarr[j,d]=[r['q'][h],val.mean(),val.std(),*r['global_values']]
    assert np.isfinite(qarr[orig]).all()
    save('electronic',q=qarr.reshape(len(y),-1),ids=ids)
    logs=[];sig={}
    for key,(dev,cal,test,groups,_) in plans.items():
        for i,t,b in splits(key):
            assert set(t)<=set(dev) and not(set(t)&set(b)) and not(set(groups[t])&set(groups[b]))
            assert set(b)<=(set(dev) if i else set(test))
            flag=roles(key,i,t,b)
            sig[prefix(key,i)]=[sha(ids[t]),sha(ids[b])]
            z=priv('replay/pred/'+prefix(key,i)+'.pkl')
            w=z['weights']
            assert w.shape==(len(b),len(t)) and np.allclose(w@y[t],z['Qmean'],atol=1e-4)
            assert w.data.min()>=0 and np.allclose(w.sum(1),1,atol=1e-5)
            if i:continue
            elig=flag & unique
            logs.append(dict(key=key,n=len(b),groups=len(set(groups[b])),low=int((y[b]<=30).sum()),high=int((y[b]>=80).sum()),site=int(elig[b].sum()),geom=int((elig&common)[b].sum()),original_q=int((elig&orig)[b].sum()),strict_q=int((elig&orig&(st==0).all(1))[b].sum())))
    from structures_verify import check
    a.update(check())
    a.update(n=len(y),unique_molecules=len(keys),bands=np.bincount(band(y)).tolist(),equal30=int(sum(y==30)),equal80=int(sum(y==80)),
        trained_banks=len(sig),reference_checks=len(checks),source=gm.audit['input_sha256']['suzuki1.csv'],protocol=digest(D/'protocol.json'),
        private_Q=digest(H/'electronic.npz'),other_settings='No calibration or test rows in training. Nested train x validation hashes in split_hashes.json.')
    export(D/'audit.json',a);export(D/'split_hashes.json',sig);emit('cohorts',logs);print(a,flush=True)
if __name__=='__main__':audit()
