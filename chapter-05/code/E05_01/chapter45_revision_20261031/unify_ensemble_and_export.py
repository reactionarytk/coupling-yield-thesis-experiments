"""Unify clipping order and export a label-free frozen public predictor."""
from graph_core import *
import pandas as pd,joblib,argparse
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from run_ch4 import load_categories
HERE=Path(__file__).resolve().parent

def repair_ch4(bundle,cats):
    records=[]
    for folder in sorted((HERE/'results_ch4').iterdir()):
        if not folder.is_dir() or not (folder/'complete.json').exists():continue
        z=dict(np.load(folder/'predictions.npz'));meta=json.loads((folder/'complete.json').read_text());chosen=meta['chosen']
        cp=torch.load(folder/f'{chosen}_inner.pt',map_location='cpu',weights_only=False)
        m,c,cp=fit(bundle,z['fit'],chosen,cp['seed'],folder/f'{chosen}_inner.pt')
        vp=predict(bundle,m,c,z['validation'],cp['mean'],cp['std'],seed=cp['seed']+7)
        outer=joblib.load(folder/'RF_outer.joblib');params=outer['model'].get_params()
        enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(cats[z['fit']])
        rf=RandomForestRegressor(**params).fit(enc.transform(cats[z['fit']]),bundle.data['y'][z['fit']])
        rv=rf.predict(enc.transform(cats[z['validation']]))
        alpha=min((0.,.25,.5,.75,1.),key=lambda a:metrics(bundle.data['y'][z['validation']],a*np.clip(vp,0,1)+(1-a)*rv)['mae'])
        names=list(z['names']);raw=z['raw'].copy()
        pred=alpha*np.clip(raw[names.index(chosen)],0,1)+(1-alpha)*raw[names.index('RF')]
        old=raw[names.index('graph_RF')].copy();raw[names.index('graph_RF')]=pred
        z['raw']=raw;z['clipped']=np.clip(raw,0,1);np.savez_compressed(folder/'predictions.npz',**z)
        df=pd.read_csv(folder/'metrics.csv');score=metrics(z['y_true'],pred)
        for key,value in score.items():df.loc[df.model=='graph_RF',key]=value
        df.loc[df.model.isin(['RF','graph_RF']),'graph_weight']=alpha
        df.to_csv(folder/'metrics.csv',index=False,encoding='utf-8-sig')
        em=json.loads((folder/'ensemble.json').read_text());em.update(graph_weight=alpha,
            selection='inner validation alpha grid 0,.25,.5,.75,1; component predictions clipped before convex combination, same as Chapter 5')
        dump(folder/'ensemble.json',em);meta['graph_weight']=alpha;dump(folder/'complete.json',meta)
        records.append(dict(fold=folder.name,old_graph_weight=em.get('old_weight',None),graph_weight=alpha,
            max_prediction_change=float(np.max(abs(old-pred))),reason='unify component clipping order across Chapters 4 and 5; no outer-label selection'))
        del m;torch.cuda.empty_cache()
    dump(HERE/'ensemble_output_order_checks.json',records)

def export_ch5(bundle,cats):
    checks=[]
    for folder in sorted((HERE/'results_ch5').iterdir()):
        if not folder.is_dir() or not (folder/'complete.json').exists():continue
        meta=json.loads((folder/'complete.json').read_text());gn=meta['selected_graph'];alpha=meta['graph_weight']
        cp=torch.load(folder/f'public_{gn}.pt',map_location='cpu',weights_only=False)
        m,c,cp=fit(bundle,np.array(cp['fit_rows']),gn,cp['seed'],folder/f'public_{gn}.pt')
        gm=np.clip(predict(bundle,m,c,np.arange(len(cats)),cp['mean'],cp['std'],seed=cp['seed']+19),0,1)
        r=joblib.load(folder/'public_RF.joblib');rm=np.clip(r['model'].predict(r['encoder'].transform(cats)),0,1)
        p=np.stack([rm,gm,alpha*gm+(1-alpha)*rm]);z=dict(np.load(folder/'public_evaluation.npz'));ev=np.r_[z['pv'],z['test']]
        err=float(np.max(abs(p[:,ev]-z['public_predictions'])));assert err<1e-6,(folder.name,err)
        np.savez_compressed(folder/'public_catalog.npz',categories=cats,names=np.array(['RF','graph','graph_RF']),predictions=p)
        checks.append(dict(setting=folder.name,reload_max_prediction_difference=err,catalog_rows=len(cats),
                           fields=['categories','names','predictions'],private_labels_or_membership_in_catalog=False))
        del m;torch.cuda.empty_cache()
    dump(HERE/'public_predictor_export_checks.json',checks)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--part',choices=['ch4','ch5','all'],default='all');args=ap.parse_args()
    b=Bundle();_,cats=load_categories()
    if args.part in ('ch4','all'):repair_ch4(b,cats)
    if args.part in ('ch5','all'):export_ch5(b,cats)
if __name__=='__main__':main()
