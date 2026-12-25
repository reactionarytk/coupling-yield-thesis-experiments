"""Independent readback of the submitted aggregate results and serialized estimators."""
from pathlib import Path
import hashlib,os,json
import numpy as np,pandas as pd
import xgboost as xgb
H=Path(os.environ['BENCH']);D=Path(__file__).parent
spl=json.loads((D/'splits.json').read_text())
assert len(spl)==40
audit=json.loads((D/'audit.json').read_text())
y=np.load(H/'data.npz')['y']
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
stat={}
# No fitting. Check 999 from serialized estimator itself, not just metadata.
for name in ['DRFP','RXNFP']:
    maxerr=0;cnt=0
    x=np.load(H/(name+'.npy'),mmap_mode='r')
    for prefix,k in [('',j) for j in spl if not j.startswith('B80')]+[('sub_',j) for j in spl if j.startswith(('recipe_','R90_'))]:
        with np.load(H/(prefix+name+'_'+k+'.npz')) as z:
            m=xgb.Booster(params={'nthread':1});m.load_model(bytearray(z['model'].tobytes()))
            m.set_param({'nthread':1})
            assert m.num_boosted_rounds()==999 and np.array_equal(z['b'],np.load(H/(('RF023_' if prefix else 'part_')+k+'.npz'))['b'])
            test=xgb.DMatrix(x[z['b']],nthread=1)
            maxerr=max(maxerr,float(abs(z['p']-m.predict(test)).max()));cnt+=1
    assert maxerr<1e-4 and cnt==45
    stat[name]=dict(reloaded=cnt,rounds=999,version=xgb.__version__,max_abs_error=maxerr)
    print(name,stat[name],flush=True)
# Re-evaluate all serialized feedforward weights independently using NumPy.
X=np.load(H/'features.npy')
one=lambda j:np.eye([7,13,6][j])[X[:,j].astype(int)-1]
errs=[];signals=[]
for n in ['fine','fineLig','coarse','coarseLig']:
    x=np.hstack([one(1 if n.startswith('fine') else 2),one(0),X[:,4:1028],(X[:,3:4]-90)/100,X[:,1028:] if n.endswith('Lig') else X[:,:0]]).astype('f')
    for p in ['','paper','legacy','loop_']:
        for k in spl:
            if k.startswith('R90') or (p in ['legacy','loop_'] and not k.startswith('B80')):continue
            part=np.load(H/('part_'+k+'.npz'))
            with np.load(H/(p+n+'_'+k+'.npz')) as z:
                assert np.array_equal(z['b'],part['b']) and z['epochs']==30
                assert z['updates']==30*((len(part['a'])+19)//20) and len(z['history'])==30
                if p in ['','paper']:assert z['optimizer_start']==0
                u,v,w,a,b,c=[z['weights_'+str(i)] for i in range(6)]
                assert u.shape==(x.shape[1],40) and w.shape==(40,10) and b.shape==(10,1)
                h=x[z['b']]@u+v
                h=np.where(h>0,h,np.expm1(np.minimum(h,0)))@w+a
                if p!='paper':h=1/(1+np.exp(-h))
                pred=np.maximum(0,h@b+c).ravel()*100
                err=abs(pred-z['p']).max()
                assert np.isfinite(err) and err<.002,(p,n,k,err)
                errs.append(float(err))
                signal=z['p']
                signals.append(dict(split=k,input=n,mode=p or 'isolated',rounds=len(z['history']),updates=int(z['updates']),sd=float(np.std(signal)),span=float(np.ptp(signal)),all_zero=int((signal==0).all()),max_reload_error=float(err)))
assert len(errs)==320
pd.DataFrame(signals).to_csv(D/'feedforward_signal.csv',index=False,float_format='%.8f')
stat['feedforward']=dict(weights_reloaded=320,isolated=280,optimizer_diagnostics=40,epochs_per_fit=30,max_abs_error=max(errs))
print(stat['feedforward'],flush=True)
m=pd.read_csv(D/'metrics.csv');f=pd.read_csv(D/'fold_metrics.csv');t=pd.read_csv(D/'paired.csv')
ctrl={'K','Kadd','ST','single','equal','Xridge','Xadd','Xjoint','Xmean'}
beker={'fine','fineLig','coarse','coarseLig'}
beker|={'paper'+s for s in beker}
fps={'DRFP','RXNFP'}
full=ctrl|beker|fps|{'Klinear','RF','J','Kmean','NW1','NWcv','NWmean'}
common={'Q9','Q9mean','K','Kadd','Rea','Rea43','Rea161','Rea43_161'}
for (sample,pr),df in m.groupby(['sample','protocol']):
    expect=(common|fps if pr in ['recipe','R90'] else common) if sample=='common' else ctrl|beker if pr=='B80' else ctrl|fps if pr=='R90' else full
    assert set(df.model)==expect,(sample,pr,set(df.model)^expect)
assert len(m)==len(full)*6+len(common)*7+4+len(ctrl|beker)+len(ctrl|fps) and len(f)==5*len(m)
for _,r in m.iterrows():
    d=f[(f.model==r.model)&(f['sample']==r['sample'])&(f.protocol==r.protocol)]
    assert set(d.fold)==set(range(1,6))
    expected=d.mae.mean() if r.protocol=='R90' else np.average(d.mae,weights=d.n)
    assert abs(expected-r.mae)<2e-6
for _,r in t.iterrows():
    q=m[(m['sample']==r['sample'])&(m.protocol==r.protocol)].set_index('model')
    assert abs(q.mae[r.reference]-q.mae[r.target]-r.gain)<2e-6
ch=pd.read_csv(D/'checks.csv')
assert len(ch)==75 and not ch.duplicated(['sample','split']).any()
rows=pd.read_csv(D/'greedy_choices.csv')
assert len(rows)==480 and (rows.groupby('split')['round'].count()==12).all()
sv=pd.read_csv(D/'solver_oof.csv')
assert len(sv)==30 and float(sv.Kmaxdiff.max())<1e-4
stat.update(rf='35 pools x 2 feature sets x 2 versions; 500 per fit, stored predictions, not serialized forests',formal_splits=30,auxiliary_splits=10,common_masks=35,
        models_per_formal_split=len(full),aggregate_rows=len(m),fold_rows=len(f),paired_comparisons=len(t),greedy_steps=len(rows),
        solver_max_error=float(sv.Kmaxdiff.max()),evaluation='paired by test group; 3000 draws; R90 separately averaged',sha256={p.name:sha(p) for p in sorted(D.glob('*.csv'))+sorted(D.glob('*.py'))+sorted(D.glob('*.json')) if p.name!='verification.json'})
(D/'verification.json').write_text(json.dumps(stat,indent=2)+'\n')
print('OK',len(m),len(f),len(t))
