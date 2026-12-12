import experiment as t
from experiment import *
def check_dev():
    out=[];key='product_scaffold_1'
    for i,(a,b) in enumerate(t.plans[key][-1],1):
        code,base=pickle.loads((Path(os.environ['SCAY'])/f'base/{key}-{i}.pkl').read_bytes())
        assert code==sha(json.loads((HERE.parent/'scay_v1/protocol.json').read_text()))
        assert np.array_equal(base['idx'],b)
        preds=dict(RF=base['RF'],XGB=get(f'p1/pred/{key}-{i}.pkl')['xgb0'])
        for m in ['M3','M4']:
            z=torch.load(folder('dev')/f'{key}_{i}_{m}_524.pt',weights_only=False)
            assert np.array_equal(z['indices'],b)
            preds[m]=z['pred']
        for name,p in preds.items():
            out.append(dict(model=name,bank=i,n=len(b),MAE=np.abs(p-t.y[b]).mean(),training_hash=sha(t.ids[a].tolist()),validation_hash=sha(t.ids[b].tolist())))
    df=pd.DataFrame(out);df.to_csv('development.csv',index=False)
    s=df.groupby('model').apply(lambda x:np.average(x.MAE,weights=x.n))
    extra=s.M4+.2<=min(s.M3,s.RF)
    print(s,extra)
    pd.DataFrame([dict(stage='P2',criterion='M4 at least 0.2 better than both M3 and RF',gain_M3=s.M3-s.M4,gain_RF=s.RF-s.M4,
                    matched_secondary=extra,next_step='15 outer folds x 3 seeds + primary ablations, no tuning')]).to_csv('decisions.csv',index=False)
if __name__=='__main__':init();check_dev()
