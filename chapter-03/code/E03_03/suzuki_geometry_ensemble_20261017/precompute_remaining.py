"""Precompute later, disjoint RF folds while the collector visits earlier folds.

No candidate, split, predictor, or seed changes. Each worker owns disjoint
late folds, writes atomically, and reuses old/current cached predictions.
"""
import argparse,os,time,json
import numpy as np
from prediction_experiments import HERE,inputs,fe,ARMS,reuse_path,build,fit
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--worker',type=int,required=True);args=ap.parse_args();dataset='perera';model='random_forest'
    df,blocks,c,z,_=inputs(dataset);y=df.yield_pct.to_numpy(float);out=HERE/'prediction'/dataset;records=[]
    for i,(scheme,fid,tr,te) in enumerate(fe.splits(dataset,df)):
        if i<9 or (i-9)%4!=args.worker:continue
        for arm in ARMS:
            if arm=='P16' and not all(set(df.iloc[te][f'{r}_component_id']).issubset(set(df.iloc[tr][f'{r}_component_id'])) for r in ['boryl','leaving']):continue
            cache=out/f'cache_{model}_{scheme}_{fid}_{arm.replace("+","_")}.npz'
            if cache.exists():continue
            source=reuse_path(dataset,model,scheme,fid,arm)
            if source:
                pred=np.load(source)['pred'];seconds=0.;dim=build(blocks,c,z,tr,te,arm)[0].shape[1]
            else:pred,seconds,dim=fit(blocks,c,z,y,tr,te,arm,model)
            temp=cache.with_suffix(f'.worker{args.worker}.tmp')
            with temp.open('wb') as h:np.savez_compressed(h,pred=pred,test_rows=te,dim=dim)
            os.replace(temp,cache);records.append(dict(scheme=scheme,fold=fid,arm=arm,fit_seconds=seconds,reused_old=bool(source)))
        print('worker',args.worker,'completed fold index',i,scheme,fid,flush=True)
        (HERE/f'precompute_worker_{args.worker}.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
if __name__=='__main__':main()
