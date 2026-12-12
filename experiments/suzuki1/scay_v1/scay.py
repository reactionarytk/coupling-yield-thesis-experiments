"""Paths outside the public repository. Never trust third-party pickle files."""
from gate import *
from nested import archived
from phase2_calibration import predictor
from retrieval import choose_weights
from sklearn.metrics import average_precision_score
S=Path(os.environ['SCAY']).resolve()
ROOT=Path(__file__).resolve().parent
spec=json.loads((ROOT/'protocol.json').read_text())
sig=sha(spec)
names=spec['baselines']
selectors=spec['selectors']
def save(path,obj):
    f=S/path
    f.parent.mkdir(exist_ok=True,parents=True)
    tmp=f.with_suffix('.pending')
    with tmp.open('wb') as h:pickle.dump((sig,obj),h,protocol=5)
    tmp.replace(f)
def read(path):
    code,obj=pickle.loads((S/path).read_bytes())
    assert code==sig
    return obj
def dump(file,z):
    (ROOT/file).write_text(json.dumps(z,indent=2,ensure_ascii=False,default=lambda x:x.item())+'\n')
def setup():
    db.setup()
    if not db.sim:
        path=Path(os.environ['SIM_DIR'])
        db.sim={f.stem:np.load(f,mmap_mode='r') for f in path.glob('*.npy')}
    return db.plans
def matrix(a,b):
    t,v,_=condition_matrices(db.rows,a,b,True)
    x=sp.hstack([db.whole[np.r_[a,b]],sp.vstack([t,v])],format='csr')
    return x[:len(a)],x[len(a):]
def seed(key,i):
    return 524+100*int(key[-1])+i
def mask(d,selector='RF',budget=.1):
    return candidate_mask(ranks(d[selector if selector=='RF' else 'p'+selector],d.id)[0],budget)
def pick(d,selector='RF',budget=.1):
    score=d[selector if selector=='RF' else 'p'+selector]
    r,p=ranks(score,d.id)
    t=d.copy()
    t['pct']=p
    return t.loc[candidate_mask(r,budget)].reset_index(drop=True)
def stack(tables):
    return pd.concat(list(tables),ignore_index=True)
def rf_dev(task):
    k,i,a,b=task
    path=f'base/{k}-{i}.pkl'
    if (S/path).exists():return
    u,v=matrix(a,b)
    rf=predictor('rf',seed(k,i)).set_params(n_jobs=1).fit(u,db.y[a])
    z={'idx':b,'RF':rf.predict(v)}
    if i<=4:
        cls=RandomForestClassifier(n_estimators=64,min_samples_leaf=4,max_features='sqrt',random_state=seed(k,i),n_jobs=1)
        xgb=XGBClassifier(n_estimators=150,max_depth=5,learning_rate=.1,max_bin=32,colsample_bytree=.65,n_jobs=1,random_state=seed(k,i),tree_method='hist')
        for tag,m in [('RFclass',cls),('XGBclass',xgb)]:
            z['p'+tag]=m.fit(u,(db.y[a]>=80).astype(int)).predict_proba(v)[:,1]
    save(path,z)
    print(k,i,flush=True)
if __name__=='__main__':
    plans=setup()
    parallel(rf_dev,[t for t in archived(plans) if 1<=t[1]<=4])
