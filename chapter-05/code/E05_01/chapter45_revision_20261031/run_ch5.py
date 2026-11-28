"""Public-only Chapter-4 graph -> frozen public ensemble -> protected calibration."""
from graph_core import *
from private_calibration import server_predictions,choose_on_public_validation
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
import argparse,pandas as pd,secrets,joblib
sys.path.insert(0,str(ROOT/'chapter5_backoff_validation_20261031'))
import run_validation as v

HERE=Path(__file__).resolve().parent

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--scope',default='all');ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--max-epochs',type=int,default=600);args=ap.parse_args()
    out=HERE/'results_ch5';out.mkdir(exist_ok=True)
    dump(out/'protocol.json',dict(models=['RF','graph','graph_RF'],public_fraction=.2,public_train_fraction=.8,
         graph_candidates=['original','compact'],graph_selection='public validation only',
         alpha_grid=[0,.25,.5,.75,1],frozen_before_private_query=True,
         adjacency='add/remove one whole record at a fixed client; public model, catalogue, R and N_ref fixed',
         epsilons=[2,4],delta=1e-5,noise_repetitions=10,local_noise_sd='sigma*sqrt(2)',
         N_ref='public_reference_plan.json fixed reference capacities, never observed private counts',
         allocation='4 clients, solvent preference .7 and .1 to each remaining client',
         caveats='Public benchmark repeated development; alternative models/repeats are separate experimental mechanisms; compose if jointly released'))
    bundle=Bundle();y,cats=v.load_data();assert np.max(abs(y-bundle.data['y']))<1e-7
    ref=json.loads((v.HERE/'public_reference_plan.json').read_text(encoding='utf-8'))['reference_private_capacity']
    solv=cats[:,5];si=np.array([{s:i for i,s in enumerate(sorted(set(solv)))}[s] for s in solv])
    for fi,(fold,kind,seed,tr,test) in enumerate(v.outer_folds(cats,args.scope)):
      if args.limit and fi>=args.limit:break
      for scenario,weight in [('matched',1.),('strong_shift',.05)]:
        folder=out/f'{fold}_{scenario}';folder.mkdir(exist_ok=True)
        if (folder/'complete.json').exists():print('CACHED',folder.name,flush=True);continue
        rng=np.random.default_rng(14310+seed);npublic=round(len(tr)*.2);nv=round(npublic*.2)
        if kind=='random' and scenario=='matched':
            order=np.random.default_rng(20261024+seed).permutation(tr);pv,pt=order[:nv],order[nv:npublic]
        else:
            w=np.where(solv[tr]=='DMF',weight,1.);w/=w.sum()
            public=rng.permutation(rng.choice(tr,npublic,replace=False,p=w));pv,pt=public[:nv],public[nv:]
        private=np.setdiff1d(tr,np.r_[pt,pv]);assert not(set(tr)&set(test))
        enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False);enc.fit(cats[pt]);x=enc.transform(cats)
        rf=RandomForestRegressor(n_estimators=240,min_samples_leaf=1,max_features=1.,random_state=904+seed,n_jobs=1)
        rf.fit(x[pt],y[pt]);rfmu=np.clip(rf.predict(x),0,1)
        joblib.dump(dict(model=rf,encoder=enc,fit_rows=pt),folder/'public_RF.joblib')
        gpred={};gmeta={};gs=20261031+seed*17
        for modelname in ('original','compact'):
            m,c,cp=fit(bundle,pt,modelname,gs,folder/f'public_{modelname}.pt',val_rows=pv,max_epochs=args.max_epochs)
            raw=predict(bundle,m,c,np.arange(len(y)),cp['mean'],cp['std'],seed=gs+19)
            gpred[modelname]=np.clip(raw,0,1);gmeta[modelname]=dict(epochs=cp['epochs'],val_mae=float(np.mean(abs(gpred[modelname][pv]-y[pv]))*100),parameters=cp['parameters'])
            del m;torch.cuda.empty_cache()
        gn=min(gpred,key=lambda n:gmeta[n]['val_mae']);gm=gpred[gn]
        alphas=(0.,.25,.5,.75,1.)
        alpha=min(alphas,key=lambda a:float(np.mean(abs((a*gm+(1-a)*rfmu)[pv]-y[pv]))))
        mus={'RF':rfmu,'graph':gm,'graph_RF':alpha*gm+(1-alpha)*rfmu}
        keys,lookup,leaf,L,parent=v.make_partition(cats,pt)
        public_prob=np.bincount(leaf[pt],minlength=L)/len(pt)
        # Server evaluation input holds only public validation and public test candidates.
        evaluate=np.r_[pv,test];ce=cats[evaluate];npv=len(pv)
        np.savez_compressed(folder/'public_evaluation.npz',pt=pt,pv=pv,test=test,y_public=y[pv],y_test=y[test],
                            cats_evaluation=ce,public_prob=public_prob,keys=np.array(keys),
                            names=np.array(list(mus)),public_predictions=np.stack([mu[evaluate] for mu in mus.values()]))
        probs=np.full((4,4),.1);np.fill_diagonal(probs,.7)
        arng=np.random.default_rng(71630+seed);owner=np.array([arng.choice(4,p=probs[s]) for s in si])
        shards=[private[owner[private]==c] for c in range(4)];rows=[]
        # Common standard Gaussian draws pair alternatives for lower variance;
        # results are separate mechanisms, not jointly budget-free releases.
        noise={}
        for ep in (0,2,4):
          for rep in range(1 if ep==0 else 10):
            noise[(ep,rep)]=np.zeros((4,2*L)) if ep==0 else np.random.default_rng(secrets.randbits(128)).normal(size=(4,2*L))
        for base,mu in mus.items():
            R=float(np.clip(np.quantile(abs(y[pv]-mu[pv]),.9),.05,1))
            q=v.query(y,mu,shards,leaf,L,R,0,np.random.default_rng(1))
            pp0=mu[evaluate];saved=[];saved_names=[]
            for ep in (0,2,4):
              for rep in range(1 if ep==0 else 10):
                sig=0 if ep==0 else v.SIGMA[ep]
                client=q+sig*np.sqrt(2)*noise[(ep,rep)]
                protected=client.sum(0);n=protected[:L];s=protected[L:]
                pp=server_predictions(pp0,ce,n,s,R,keys,parent,public_prob,len(pt),ref[fold],sig,4)
                selected,pselect=choose_on_public_validation(pp,y[pv],npv);pp['public_selected']=pselect
                for method,p in pp.items():
                    e=(p[npv:]-y[test])*100
                    rows.append(dict(fold=fold,kind=kind,scenario=scenario,base=base,method=method,
                                     epsilon=ep,repeat=rep,mae=float(np.mean(abs(e))),rmse=float(np.sqrt(np.mean(e*e))),
                                     selection=selected if method=='public_selected' else '',alpha=alpha,graph_name=gn))
                saved.append(protected);saved_names.append(f'e{ep}_r{rep}')
                if fold=='random6' and scenario=='strong_shift' and base=='graph_RF' and ep==2 and rep==0:
                    np.savez_compressed(out/'secagg_fixture.npz',client_dp_queries=client,public_prediction=pp0,
                        cats_evaluation=ce,R=np.array(R),keys=np.array(keys),public_prob=public_prob,public_train_n=np.array(len(pt)),
                        n_ref_public=np.array(ref[fold]),sigma=np.array(sig),npv=np.array(npv),y_public=y[pv],y_test=y[test])
            np.savez_compressed(folder/f'{base}_protected_sums.npz',names=np.array(saved_names),query=np.stack(saved),R=np.array(R))
        pd.DataFrame(rows).to_csv(folder/'metrics.csv',index=False,encoding='utf-8-sig')
        dump(folder/'complete.json',dict(fold=fold,kind=kind,scenario=scenario,public_train=len(pt),public_validation=len(pv),
             test=len(test),private_for_offline_diagnostics=len(private),public_reference_N=ref[fold],graph_candidates=gmeta,
             selected_graph=gn,graph_weight=alpha,server_postprocessing_has_private_rows=False,
             public_RF_mae=float(np.mean(abs(rfmu[test]-y[test]))*100),public_graph_mae=float(np.mean(abs(gm[test]-y[test]))*100),
             graph_RF_mae=float(np.mean(abs(mus['graph_RF'][test]-y[test]))*100)))
        print('CH5',folder.name,'graph',gn,'alpha',alpha,'RF',round(np.mean(abs(rfmu[test]-y[test]))*100,3),'graph',round(np.mean(abs(gm[test]-y[test]))*100,3),flush=True)
    files=list(out.glob('*/metrics.csv'))
    if files:
        allrows=pd.concat([pd.read_csv(f) for f in files]);allrows.to_csv(out/'metrics_by_repeat.csv',index=False,encoding='utf-8-sig')
        fm=allrows.groupby(['kind','scenario','fold','base','method','epsilon']).mae.mean().reset_index()
        fm.groupby(['kind','scenario','base','method','epsilon']).mae.agg(['mean','std','size']).to_csv(out/'summary.csv',encoding='utf-8-sig')
    print('CH5_FINISHED',flush=True)
if __name__=='__main__':main()
