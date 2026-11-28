from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from prediction_experiments import inputs,fe,HERE,CHOICES
def main():
    totals=[];max_metric_error=0.
    for ds in ['perera','angello','aircp']:
        out=HERE/'prediction'/ds
        assert json.loads((out/'complete.json').read_text())['status']=='completed'
        assert json.loads((out/'nested_complete.json').read_text())['status']=='completed'
        df,_,_,_,_=inputs(ds);truth=df.yield_pct.to_numpy(float);m=pd.read_csv(out/'metrics_by_split.csv');rows=0
        assert not m.duplicated(['model','scheme','fold','arm']).any()
        split={(s,str(f)):(tr,te) for s,f,tr,te in fe.splits(ds,df)}
        for r in m.itertuples():
            tr,te=split[(r.scheme,str(r.fold))];assert not set(tr)&set(te)
            cache=out/f'cache_{r.model}_{r.scheme}_{r.fold}_{r.arm.replace("+","_")}.npz';v=np.load(cache)
            assert np.array_equal(v['test_rows'],te)
            pred=v['pred'];assert len(pred)==len(te) and np.isfinite(pred).all() and ((pred>=0)&(pred<=100)).all()
            metrics=fe.score(truth[te],pred)
            max_metric_error=max(max_metric_error,abs(metrics['mae']-r.mae),abs(metrics['rmse']-r.rmse))
            rows+=len(pred)
        for file in out.glob('nested_*.json'):
            if file.name=='nested_complete.json':continue
            r=json.loads(file.read_text(encoding='utf-8'));scores=r['inner'];best=min(CHOICES,key=lambda a:np.mean(scores[a]));n=len(scores[best]);limit=np.mean(scores[best])+np.std(scores[best],ddof=1)/np.sqrt(n)
            assert r['chosen']==next(a for a in CHOICES if np.mean(scores[a])<=limit)
            tr,te=split[(r['scheme'],str(r['fold']))];assert r['test']==te.tolist()
        parity=json.loads((out/'cache_parity.json').read_text());assert max(r['max_prediction_difference'] for r in parity)<1e-4
        totals.append(dict(dataset=ds,n_evaluations=len(m),n_prediction_rows=rows,n_reused_old=int(m.reused_old.sum())))
    assert max_metric_error<1e-10
    original=HERE.parent/'00_当前论文/01_完整论文/黄程远_硕士学位论文完整版初稿_信息增量对照与量化融合验证版_20261017.docx'
    sha=hashlib.sha256(original.read_bytes()).hexdigest();assert sha=='79120681d60249a272a89c75a5ed60dae31653f7bb59ffffac69ffdddc4997b3'
    result=dict(status='passed',datasets=totals,total_evaluations=sum(r['n_evaluations'] for r in totals),n_reused_old=sum(r['n_reused_old'] for r in totals),max_recomputed_metric_difference=max_metric_error,original_thesis_unchanged=True,original_thesis_sha256=sha,meaning='All cached predictions finite and on exact frozen test rows; metrics independently recomputed; nested choices reconstructed without outer outcomes; existing thesis preserved')
    (HERE/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
