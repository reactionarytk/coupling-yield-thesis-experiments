from __future__ import annotations
import argparse,hashlib,json,os,sys,time
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder,MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'suzuki_evidence_completion_20261016'))
import feature_experiments as fe
BASE_ARMS={'B':'F1_cheap','X':'F2_xTB','D':'F3_DFT','XD':'F4_joint'}
ARMS=['B','G0','G1','G2','G3','G4','G5','G6','G7','G4_seed2','G4_warm','G3_newmin','R16_11','R16_23','R16_37','R32_11','R32_23','R32_37','P16','X','D','XD','X+G4','D+G4','XD+G4']
CHOICES=['B','G6','G2','G3','G4','G5']

def dump(p,o):p.write_text(json.dumps(o,ensure_ascii=False,indent=2),encoding='utf-8')
def inputs(dataset):
    df,blocks,c,z,audit=fe.make_features(dataset)
    tab=pd.read_csv(HERE/'geometry/component_features.csv');tab=tab[tab.dataset==dataset].set_index('component_id')
    for name in ['G0','G1','G2','G3','G4','G5','G6','G7','G4_seed2','G4_warm','G3_newmin']:
        cols=sorted([x for x in tab.columns if x.startswith(name+'_') and x[len(name)+1:].isdigit()],key=lambda x:int(x[len(name)+1:]))
        if not cols:raise RuntimeError(name)
        blocks[name]=np.hstack([tab.loc[df[f'{role}_component_id'],cols].to_numpy(float) for role in ['boryl','leaving']]).astype(np.float32)
    for dim in [16,32]:
        for seed in [11,23,37]:
            parts=[]
            for j,role in enumerate(['boryl','leaving']):
                ids=sorted(df[f'{role}_component_id'].unique());rng=np.random.default_rng(20261017+seed+1000*j);vals=rng.normal(size=(len(ids),dim//2));lookup=dict(zip(ids,vals));parts.append(np.vstack([lookup[x] for x in df[f'{role}_component_id']]))
            blocks[f'R{dim}_{seed}']=np.hstack(parts).astype(np.float32)
    parts=[]
    for j,role in enumerate(['boryl','leaving']):
        ids=sorted(df[f'{role}_component_id'].unique());rng=np.random.default_rng(20261017+1000*j);order=rng.permutation(len(ids));replacement={ids[order[k]]:ids[order[(k+1)%len(ids)]] for k in range(len(ids))}
        cols=[f'G4_{i}' for i in range(8)];parts.append(tab.loc[[replacement[x] for x in df[f'{role}_component_id']],cols].to_numpy(float))
    blocks['P16']=np.hstack(parts).astype(np.float32)
    return df,blocks,c,z,audit
def build(blocks,c,z,tr,te,arm):
    enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False,dtype=np.float32);a=[enc.fit_transform(c.iloc[tr]),blocks['fp'][tr]];b=[enc.transform(c.iloc[te]),blocks['fp'][te]]
    keys=['cheap'];prefix=arm.split('+')[0]
    if prefix in ['X','D','XD']:keys+=dict(X=['x'],D=['d'],XD=['x','d'])[prefix]
    if '+' in arm:keys+=arm.split('+')[1:]
    elif arm not in ['B','X','D','XD']:keys.append(arm)
    nt=[z[tr]] if z.shape[1] else [];ne=[z[te]] if z.shape[1] else []
    for k in keys:nt.append(blocks[k][tr]);ne.append(blocks[k][te])
    imp=SimpleImputer(strategy='median');sc=MinMaxScaler();a.append(sc.fit_transform(imp.fit_transform(np.hstack(nt))).astype(np.float32));b.append(sc.transform(imp.transform(np.hstack(ne))).astype(np.float32))
    aa,bb=np.hstack(a),np.hstack(b);keep=np.ptp(aa,axis=0)>0
    return aa[:,keep],bb[:,keep]
def reuse_path(dataset,model,scheme,fid,arm):
    if arm not in BASE_ARMS:return None
    p=ROOT/'suzuki_evidence_completion_20261016/feature_results_v2'/dataset/f'cache_{model}_{scheme}_{fid}_{BASE_ARMS[arm]}.npz'
    return p if p.exists() else None
def fit(blocks,c,z,y,tr,te,arm,model):
    a,b=build(blocks,c,z,tr,te,arm);est=fe.estimator(model);tick=time.time();est.fit(a,y[tr]);pred=np.clip(est.predict(b),0,100)
    return pred,time.time()-tick,a.shape[1]
def summarize(out,m,p):
    m.to_csv(out/'metrics_by_split.csv',index=False,encoding='utf-8-sig');p.to_csv(out/'predictions.csv.gz',index=False,compression='gzip')
    m.groupby(['model','scheme','arm']).agg(n_splits=('fold','size'),mae_mean=('mae','mean'),mae_sd=('mae','std'),rmse_mean=('rmse','mean'),fit_seconds=('fit_seconds','sum')).reset_index().to_csv(out/'summary.csv',index=False,encoding='utf-8-sig')
    pooled=[];effects=[]
    for (model,scheme),g in p.groupby(['model','scheme']):
        for arm,cur in g.groupby('arm'):
            pooled.append(dict(model=model,scheme=scheme,arm=arm,**fe.score(cur.y_true,cur.y_pred)))
            for reference in ['B','G2','G3','G6','X','D','XD']:
                ref=g[g.arm==reference].set_index(['fold','row_id'])
                if ref.empty:continue
                cc=cur.set_index(['fold','row_id'])
                if len(cc)!=len(ref) or not cc.index.isin(ref.index).all():continue
                cc=cc.loc[ref.index];delta=np.abs(cc.y_true.to_numpy()-cc.y_pred.to_numpy())-np.abs(ref.y_true.to_numpy()-ref.y_pred.to_numpy())
                units=ref.index.get_level_values('fold') if ('leave_' in scheme or 'group5_' in scheme) else ref.pair_key.to_numpy()
                cluster=pd.DataFrame(dict(unit=units,delta=delta)).groupby('unit').delta.mean().to_numpy();rng=np.random.default_rng(20261017);boot=rng.choice(cluster,size=(10000,len(cluster)),replace=True).mean(1)
                effects.append(dict(model=model,scheme=scheme,arm=arm,reference=reference,delta_row=float(delta.mean()),delta_macro=float(cluster.mean()),low=float(np.quantile(boot,.025)),high=float(np.quantile(boot,.975)),n_units=len(cluster),winning_units=int((cluster<0).sum()),note='descriptive cluster interval; previously observed data and shared structures; not independent confirmation'))
    pd.DataFrame(pooled).to_csv(out/'pooled_metrics.csv',index=False,encoding='utf-8-sig');pd.DataFrame(effects).to_csv(out/'paired_effects.csv',index=False,encoding='utf-8-sig')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',required=True);ap.add_argument('--models',default='xgboost,random_forest');ap.add_argument('--nested',action='store_true');args=ap.parse_args()
    df,blocks,c,z,audit=inputs(args.dataset);y=df.yield_pct.to_numpy(float);out=HERE/'prediction'/args.dataset;out.mkdir(parents=True,exist_ok=True);dump(out/'input_audit.json',audit);start=time.time();splits=list(fe.splits(args.dataset,df));dump(out/'split_manifest.json',[dict(scheme=s,fold=f,train=tr.tolist(),test=te.tolist()) for s,f,tr,te in splits])
    if args.nested:
        choices=[];predrows=[];innerrows=[]
        for scheme,fid,tr,te in splits:
            cache=out/f'nested_{scheme}_{fid}.json'
            if cache.exists():rec=json.loads(cache.read_text(encoding='utf-8'))
            else:
                role='boryl' if 'boryl' in scheme else ('leaving' if 'leaving' in scheme else None);groups=df.iloc[tr][f'{role}_component_id' if role else 'pair_key'].astype(str).to_numpy();n=min(3,len(set(groups)))
                if n<2:raise ValueError('No inner groups')
                scores={arm:[] for arm in CHOICES}
                for j,(itr,iva) in enumerate(GroupKFold(n).split(tr,groups=groups)):
                    for arm in CHOICES:
                        innercache=out/f'inner_{scheme}_{fid}_{arm}_{j}.npz'
                        oldinner=ROOT/'suzuki_evidence_completion_20261016/feature_results_v2'/args.dataset/'nested_selection'/f'{scheme}_{fid}_F1_cheap_inner{j}.npz'
                        if innercache.exists():pred=np.load(innercache)['pred']
                        elif arm=='B' and oldinner.exists():
                            pred=np.load(oldinner)['pred']
                            if len(pred)!=len(iva):raise ValueError('Inner cache shape mismatch')
                        else:pred,seconds,dim=fit(blocks,c,z,y,tr[itr],tr[iva],arm,'xgboost')
                        if not innercache.exists():np.savez_compressed(innercache,pred=pred,test_rows=tr[iva])
                        scores[arm].append(fe.score(y[tr[iva]],pred)['mae'])
                best=min(CHOICES,key=lambda arm:np.mean(scores[arm]));threshold=float(np.mean(scores[best])+np.std(scores[best],ddof=1)/np.sqrt(n));chosen=next(arm for arm in CHOICES if np.mean(scores[arm])<=threshold)
                outercache=out/f'cache_xgboost_{scheme}_{fid}_{chosen}.npz';previous=reuse_path(args.dataset,'xgboost',scheme,fid,chosen)
                if outercache.exists():pred=np.load(outercache)['pred']
                elif previous:pred=np.load(previous)['pred']
                else:pred,seconds,dim=fit(blocks,c,z,y,tr,te,chosen,'xgboost')
                rec=dict(scheme=scheme,fold=fid,chosen=chosen,inner=scores,threshold=threshold,pred=pred.tolist(),test=te.tolist(),**fe.score(y[te],pred));dump(cache,rec)
            choices.append({k:rec[k] for k in ['scheme','fold','chosen','threshold','mae','rmse','r2']})
            predrows.extend(dict(scheme=scheme,fold=fid,row_id=int(i),chosen=rec['chosen'],y_true=float(y[i]),y_pred=float(v),pair_key=df.iloc[i].pair_key) for i,v in zip(te,rec['pred']))
            innerrows.extend(dict(scheme=scheme,fold=fid,arm=a,inner_fold=j,mae=v) for a,values in rec['inner'].items() for j,v in enumerate(values))
            pd.DataFrame(choices).to_csv(out/'nested_choices.csv',index=False,encoding='utf-8-sig');print(args.dataset,'nested',scheme,fid,rec['chosen'],flush=True)
        pd.DataFrame(predrows).to_csv(out/'nested_predictions.csv',index=False,encoding='utf-8-sig');pd.DataFrame(innerrows).to_csv(out/'nested_inner_scores.csv',index=False,encoding='utf-8-sig');dump(out/'nested_complete.json',dict(status='completed',n_outer=len(splits),elapsed_seconds=time.time()-start));return
    metrics=[];predrows=[];parity=[]
    for model in args.models.split(','):
        # One replay per dataset/model verifies cache equivalence before reuse.
        scheme,fid,tr,te=splits[0];previous=reuse_path(args.dataset,model,scheme,fid,'B')
        if previous:
            saved=np.load(previous);fresh,seconds,dim=fit(blocks,c,z,y,tr,te,'B',model);maxerr=float(np.max(np.abs(saved['pred']-fresh)))
            if not np.array_equal(saved['test_rows'],te) or maxerr>1e-4:raise ValueError('Old cache parity failed: '+str(maxerr))
            parity.append(dict(model=model,source=str(previous),max_prediction_difference=maxerr,replay_seconds=seconds))
        for scheme,fid,tr,te in splits:
            for arm in ARMS:
                if arm=='P16' and not all(set(df.iloc[te][f'{r}_component_id']).issubset(set(df.iloc[tr][f'{r}_component_id'])) for r in ['boryl','leaving']):continue
                cache=out/f'cache_{model}_{scheme}_{fid}_{arm.replace("+","_")}.npz';source=reuse_path(args.dataset,model,scheme,fid,arm)
                if cache.exists():a=np.load(cache);pred=a['pred'];seconds=0.;dim=int(a['dim'])
                elif source:
                    a=np.load(source)
                    if not np.array_equal(a['test_rows'],te):raise ValueError('Cached test mismatch')
                    pred=a['pred'];seconds=0.;dim=build(blocks,c,z,tr,te,arm)[0].shape[1]
                else:
                    pred,seconds,dim=fit(blocks,c,z,y,tr,te,arm,model)
                if not cache.exists():np.savez_compressed(cache,pred=pred,test_rows=te,dim=dim)
                metrics.append(dict(model=model,scheme=scheme,fold=fid,arm=arm,n_train=len(tr),n_test=len(te),retained_columns=dim,fit_seconds=seconds,reused_old=bool(source),**fe.score(y[te],pred)))
                predrows.extend(dict(model=model,scheme=scheme,fold=fid,arm=arm,row_id=int(i),pair_key=df.iloc[i].pair_key,y_true=float(y[i]),y_pred=float(v)) for i,v in zip(te,pred))
            pd.DataFrame(metrics).to_csv(out/'metrics_by_split.csv',index=False,encoding='utf-8-sig');print(args.dataset,model,scheme,fid,'done',round(time.time()-start,1),flush=True)
    summarize(out,pd.DataFrame(metrics),pd.DataFrame(predrows));dump(out/'cache_parity.json',parity);dump(out/'complete.json',dict(status='completed',n_evaluations=len(metrics),n_old_reused=sum(m['reused_old'] for m in metrics),elapsed_seconds=time.time()-start));print('COMPLETED',args.dataset,flush=True)
if __name__=='__main__':main()
