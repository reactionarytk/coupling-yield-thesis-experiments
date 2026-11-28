"""Uniform ten-split refit stability repair; outer labels never choose checkpoint."""
from graph_core import *
import pandas as pd
HERE=Path(__file__).resolve().parent
def main():
    b=Bundle();records=[]
    for folder in sorted((HERE/'results_ch4').glob('official*')):
        z=dict(np.load(folder/'predictions.npz'));meta=json.loads((folder/'complete.json').read_text());chosen=meta['chosen']
        inner=torch.load(folder/f'{chosen}_inner.pt',map_location='cpu',weights_only=False)
        m,c,cp=fit(b,z['outer_train'],chosen,inner['seed'],folder/'stable_outer.pt',epochs=inner['epochs'],train_guard=True)
        raw=predict(b,m,c,z['test'],cp['mean'],cp['std'],seed=inner['seed']+9)
        names=list(z['names']);preds={n:p for n,p in zip(names,z['raw'])}
        preds['stable_graph']=raw
        alpha=float(json.loads((folder/'ensemble.json').read_text())['graph_weight'])
        preds['stable_graph_RF']=alpha*np.clip(raw,0,1)+(1-alpha)*preds['RF']
        np.savez_compressed(folder/'predictions.npz',**{k:v for k,v in z.items() if k not in ('names','raw','clipped')},
             names=np.array(list(preds)),raw=np.stack(list(preds.values())),clipped=np.clip(np.stack(list(preds.values())),0,1))
        d=pd.read_csv(folder/'metrics.csv');d=d[~d.model.isin(['stable_graph','stable_graph_RF'])]
        rr=[]
        for modelname in ('stable_graph','stable_graph_RF'):
            rr.append(dict(fold=folder.name,model=modelname,chosen=chosen,graph_weight=alpha,**metrics(z['y_true'],preds[modelname])))
        pd.concat([d,pd.DataFrame(rr)],ignore_index=True).to_csv(folder/'metrics.csv',index=False,encoding='utf-8-sig')
        reloaded,rc,rp=fit(b,z['outer_train'],chosen,inner['seed'],folder/'stable_outer.pt',epochs=inner['epochs'],train_guard=True)
        replay=predict(b,reloaded,rc,z['test'],rp['mean'],rp['std'],seed=inner['seed']+9)
        error=float(np.max(abs(replay-raw)));assert error<1e-7
        del reloaded
        records.append(dict(fold=folder.name,model=chosen,training_budget=inner['epochs'],saved_training_epoch=cp['epochs'],
            minimum_training_mse=min(h['training_mse'] for h in cp['history']),last_training_mse=cp['history'][-1]['training_mse'],
            checkpoint_selection='training MSE only; no outer labels',seed=inner['seed'],test_mae=rr[0]['mae'],
            ensemble_test_mae=rr[1]['mae'],checkpoint_reload_max_error=error))
        print('STABLE',folder.name,'budget',inner['epochs'],'save',cp['epochs'],'test',round(rr[0]['mae'],3),flush=True)
        del m;torch.cuda.empty_cache()
    dump(HERE/'stability_guard_checks.json',records)
if __name__=='__main__':main()
