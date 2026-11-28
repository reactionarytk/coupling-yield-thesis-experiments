"""Per-outer-fold train-only model/epoch selection, matched ablations, raw outputs."""
from graph_core import *
import argparse,pandas as pd,joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
sys.path.insert(0,str(ROOT/'chapter5_backoff_validation_20261031'))
from run_validation import load_data as load_categories

HERE=Path(__file__).resolve().parent
NAMES=('original','compact','no_aux','no_gate')
def folds(bundle,scope):
    d=bundle.data
    if scope in ('all','official'):
        for j in range(10):
            tr,te=official_split(d,j);yield f'official{j}',tr,te,None
    if scope in ('all','cold'):
        for r in ('b','l'):
            for g in sorted(set(d[r])):
                te=np.flatnonzero(d[r]==g);tr=np.flatnonzero(d[r]!=g)
                yield f'cold_{r}{g}',tr,te,r

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--scope',default='official');ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--max-epochs',type=int,default=900);args=ap.parse_args()
    out=HERE/'results_ch4';out.mkdir(exist_ok=True)
    protocol=dict(candidate_models=['original','compact'],ablations=['no_aux','no_gate'],
                  selection='each outer train is split again; same-role grouped inner split for cold groups; random inner otherwise',
                  max_epochs=args.max_epochs,evaluation_passes=30,training='one full batch includes every fit row',
                  fixed_seed=20261031,optimiser='Adam lr .0008 wd .00001',
                  caveat='Perera has already been explored; this is corrective controlled evaluation, not a new blind dataset',
                  checkpoint='model weights, preprocessing vocabulary, fit/validation IDs, target scale, raw outputs')
    if not (out/'protocol.json').exists():dump(out/'protocol.json',protocol)
    bundle=Bundle();allrows=[];_,cats=load_categories()
    for i,(name,tr,te,role) in enumerate(folds(bundle,args.scope)):
        if args.limit and i>=args.limit:break
        folder=out/name;folder.mkdir(exist_ok=True)
        if (folder/'complete.json').exists():print('CACHED',name,flush=True);continue
        fi,va=inner_split(bundle.data,tr,20261031+i,role)
        assert not(set(tr)&set(te));assert set(fi)|set(va)==set(tr)
        seed=20261031+i*101;preds={};scores=[];records=[];val_predictions={}
        # Module ablations use all ten random outer splits. Cold-group checks
        # compare the original and compact predictors without another search.
        names=NAMES if role is None else ('original','compact')
        for modelname in names:
            m,cond,cp=fit(bundle,fi,modelname,seed,folder/f'{modelname}_inner.pt',val_rows=va,max_epochs=args.max_epochs)
            p=predict(bundle,m,cond,va,cp['mean'],cp['std'],seed=seed+7)
            score=metrics(bundle.data['y'][va],p)['mae'];val_predictions[modelname]=p
            del m;torch.cuda.empty_cache()
            m,cond,cp2=fit(bundle,tr,modelname,seed,folder/f'{modelname}_outer.pt',epochs=cp['epochs'])
            raw=predict(bundle,m,cond,te,cp2['mean'],cp2['std'],seed=seed+9)
            preds[modelname]=raw;s=metrics(bundle.data['y'][te],raw)
            records.append(dict(fold=name,model=modelname,validation_mae=score,epochs=cp['epochs'],
                                parameters=cp2['parameters'],**s))
            print(name,modelname,'epoch',cp['epochs'],'inner',round(score,3),'test',round(s['mae'],3),'sec',round(cp['seconds']+cp2['seconds']),flush=True)
            del m;torch.cuda.empty_cache()
        chosen=min(('original','compact'),key=lambda n:metrics(bundle.data['y'][va],val_predictions[n])['mae'])
        records.append(dict(fold=name,model='inner_selected_graph',chosen=chosen,**metrics(bundle.data['y'][te],preds[chosen])))
        def forest(fit_rows,predict_rows):
            enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(cats[fit_rows])
            rf=RandomForestRegressor(n_estimators=240,min_samples_leaf=1,max_features=1.,random_state=904+i,n_jobs=1)
            rf.fit(enc.transform(cats[fit_rows]),bundle.data['y'][fit_rows])
            return np.clip(rf.predict(enc.transform(cats[predict_rows])),0,1),dict(model=rf,encoder=enc,fit_rows=fit_rows)
        rv,_=forest(fi,va);rp,rf_cp=forest(tr,te)
        alpha=min((0.,.25,.5,.75,1.),key=lambda a:metrics(bundle.data['y'][va],a*np.clip(val_predictions[chosen],0,1)+(1-a)*rv)['mae'])
        preds['RF']=rp;preds['graph_RF']=alpha*np.clip(preds[chosen],0,1)+(1-alpha)*rp
        joblib.dump(rf_cp,folder/'RF_outer.joblib')
        dump(folder/'ensemble.json',dict(graph=chosen,graph_weight=alpha,selection_rows=list(map(int,va)),
             selection='inner validation; alpha grid 0,.25,.5,.75,1; graph and RF clipped before convex combination, matching Chapter 5'))
        for modelname in ('RF','graph_RF'):
            records.append(dict(fold=name,model=modelname,chosen=chosen,graph_weight=alpha,**metrics(bundle.data['y'][te],preds[modelname])))
        np.savez_compressed(folder/'predictions.npz',test=te,fit=fi,validation=va,outer_train=tr,y_true=bundle.data['y'][te],
                            names=np.array(list(preds)),raw=np.stack(list(preds.values())),clipped=np.clip(np.stack(list(preds.values())),0,1))
        pd.DataFrame(records).to_csv(folder/'metrics.csv',index=False,encoding='utf-8-sig')
        # Fresh checkpoint load must reproduce all raw predictions exactly under the same MC seed.
        m,c,cp=fit(bundle,tr,chosen,seed,folder/f'{chosen}_outer.pt',epochs=records[0]['epochs'])
        replay=predict(bundle,m,c,te,cp['mean'],cp['std'],seed=seed+9)
        assert np.max(abs(replay-preds[chosen]))<1e-7
        dump(folder/'complete.json',dict(chosen=chosen,graph_weight=alpha,raw_reload_max_error=float(np.max(abs(replay-preds[chosen]))),
             test_rows=len(te),train_rows=len(tr),inner_fit=len(fi),inner_validation=len(va),outer_test_used_for_selection=False))
        del m;torch.cuda.empty_cache()
    files=list(out.glob('*/metrics.csv'))
    if files:
        table=pd.concat([pd.read_csv(p) for p in files]);table.to_csv(out/'metrics_by_fold.csv',index=False,encoding='utf-8-sig')
        table['scope']=table.fold.str.startswith('official').map({True:'official',False:'cold'})
        table.groupby(['scope','model']).agg(n=('mae','size'),mae=('mae','mean'),mae_sd=('mae','std'),rmse=('rmse','mean'),r2=('r2','mean')).to_csv(out/'summary.csv',encoding='utf-8-sig')
    print('CH4_FINISHED',flush=True)

if __name__=='__main__':main()
