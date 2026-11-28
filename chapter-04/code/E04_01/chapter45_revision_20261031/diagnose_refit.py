from graph_core import *
HERE=Path(__file__).resolve().parent
def main():
    b=Bundle();rows=[]
    for folder in sorted((HERE/'results_ch4').glob('official*')):
        cp_path=folder/'original_outer.pt'
        if not cp_path.exists():continue
        cp=torch.load(cp_path,map_location='cpu',weights_only=False);z=dict(np.load(folder/'predictions.npz'))
        m,c,cp=fit(b,np.array(cp['fit_rows']),'original',cp['seed'],cp_path)
        train=np.array(cp['fit_rows']);pd=predict(b,m,c,train,cp['mean'],cp['std'],passes=1)
        td=predict(b,m,c,z['test'],cp['mean'],cp['std'],passes=1)
        mc=z['raw'][list(z['names']).index('original')]
        rows.append(dict(fold=folder.name,train_deterministic=metrics(b.data['y'][train],pd),
                         test_deterministic=metrics(z['y_true'],td),test_MC=metrics(z['y_true'],mc)))
        print(folder.name,'train',round(rows[-1]['train_deterministic']['mae'],3),'test_eval',round(rows[-1]['test_deterministic']['mae'],3),'test_MC',round(rows[-1]['test_MC']['mae'],3),flush=True)
        del m;torch.cuda.empty_cache()
    dump(HERE/'refit_diagnostics.json',rows)
if __name__=='__main__':main()
