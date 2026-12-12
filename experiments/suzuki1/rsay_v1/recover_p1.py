from nested import archived
"""Optional fallback for unavailable prediction archive. Never overwrites P1."""
from restore_check import *
from concurrent.futures import ThreadPoolExecutor

def rebuild(task):
    key,i,a,b=task
    name=f'replay/pred/{key}-{i}.pkl'
    if (P/name).exists() or (P/f'p1/pred/{key}-{i}.pkl').exists():return
    if not i:
        pred=replay(task,(P/'p1/drfp.pkl').exists())
    else:
        # Strict gate training only needs the fixed first global expert.
        x,_,_=design(task)
        seed=524+100*int(key[-1])+i
        nt,mf,m=CFG['p1']['rf_grid'][0]
        model=RandomForestRegressor(n_estimators=nt,min_samples_leaf=mf,max_features=m,n_jobs=1,random_state=seed)
        model.fit(x[:len(a)],db.y[a])
        w=forest_weights(model,x[:len(a)],x[len(a):])
        pred=dict(weights=w.astype('f'),Qmean=w@db.y[a],Qmed=quant(*distribution(w,db.y[a]),.5))
    put(name,pred)
    if not i:print(key,flush=True)

def main():
    plans=db.setup()
    with ThreadPoolExecutor(max_workers=int(os.environ.get('WORKERS',2))) as pool:
        list(pool.map(rebuild,archived(plans)))
    frozen=pd.read_csv('p1_tuning.csv')
    for key,(_,_,_,_,banks) in plans.items():
        dev=frozen[frozen.key==key].set_index('model')
        for col in ['Qmean','Qmed']:
            vals=[]
            for i,(_,b) in enumerate(banks,1):
                vals.extend(abs(get(f'replay/pred/{key}-{i}.pkl')[col]-db.y[b]))
            assert np.isclose(np.mean(vals),dev.loc[col,'dev_MAE'],atol=1e-9,rtol=0),key
        choice={name.upper()+suf:min([name+str(i)+suf for i in (0,1)],key=lambda k:dev.loc[k,'dev_MAE'])
                for name in ('rf','xgb','drfp') for suf in ([''] if name=='drfp' else ['','L'])}
        assert set(choice.values())==set(dev[dev.selected].index)
        put('replay/choice/'+key+'.pkl',choice)
if __name__=='__main__':main()
