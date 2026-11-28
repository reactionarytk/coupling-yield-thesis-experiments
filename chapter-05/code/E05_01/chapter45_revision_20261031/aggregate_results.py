from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent

def main():
    dirs4=[p.parent for p in (HERE/'results_ch4').glob('*/complete.json')]
    dirs5=[p.parent for p in (HERE/'results_ch5').glob('*/complete.json')]
    assert len(dirs4)==21,len(dirs4)
    assert len(dirs5)==60,len(dirs5)
    guard=json.loads((HERE/'stability_guard_checks.json').read_text(encoding='utf-8'));assert len(guard)==10
    df4=pd.concat([pd.read_csv(p/'metrics.csv') for p in dirs4],ignore_index=True)
    df4['scope']=df4.fold.map(lambda s:'official' if s.startswith('official') else ('boryl' if s.startswith('cold_b') else 'leaving'))
    # Metrics are independently recomputed from saved raw predictions.
    maxerr=0.
    for p in dirs4:
        z=dict(np.load(p/'predictions.npz'));names=list(z['names']);m=pd.read_csv(p/'metrics.csv').set_index('model')
        for i,name in enumerate(names):
            mae=float(np.mean(abs(np.clip(z['raw'][i],0,1)-z['y_true']))*100)
            maxerr=max(maxerr,abs(mae-float(m.loc[name,'mae'])))
    assert maxerr<1e-6,maxerr
    rows4=[]
    for (scope,model),g in df4.groupby(['scope','model']):
        rows4.append(dict(scope=scope,model=model,n=len(g),mae=float(g.mae.mean()),mae_sd=float(g.mae.std()),
                          rmse=float(g.rmse.mean())))
    df4.to_csv(HERE/'results_ch4/metrics_by_fold.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(rows4).to_csv(HERE/'results_ch4/summary_checked.csv',index=False,encoding='utf-8-sig')
    df5=pd.concat([pd.read_csv(p/'metrics.csv') for p in dirs5],ignore_index=True)
    fm=df5.groupby(['kind','scenario','fold','base','method','epsilon']).agg(mae=('mae','mean'),rmse=('rmse','mean')).reset_index()
    rows5=[]
    for fields,g in fm.groupby(['kind','scenario','base','method','epsilon']):
        rows5.append(dict(zip(['kind','scenario','base','method','epsilon'],fields),mae=float(g.mae.mean()),
                          mae_sd=float(g.mae.std()),rmse=float(g.rmse.mean()),n=len(g)))
    df5.to_csv(HERE/'results_ch5/metrics_by_repeat.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(rows5).to_csv(HERE/'results_ch5/summary_checked.csv',index=False,encoding='utf-8-sig')
    decisions=[dict(setting=p.name,**json.loads((p/'complete.json').read_text())) for p in dirs5]
    selected=pd.DataFrame(decisions)
    selected[['setting','kind','scenario','selected_graph','graph_weight','public_RF_mae','public_graph_mae','graph_RF_mae']].to_csv(HERE/'public_model_choices.csv',index=False,encoding='utf-8-sig')
    manifests={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')}
    summary=dict(chapter4=rows4,chapter5=rows5,checked_official_splits=10,checked_role_holdouts=11,
        ch5_settings=60,noise_repeats=10,chapter4_metric_replay_max_error=maxerr,
        graph_choice_counts=selected.selected_graph.value_counts().to_dict(),
        graph_weight_zero_settings=int((selected.graph_weight==0).sum()),
        graph_weight_positive_settings=int((selected.graph_weight>0).sum()),
        code_sha256=manifests,stability_guard=guard,
        scope='Corrective development on an already-explored public benchmark; no new blinded external dataset')
    (HERE/'checked_results.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,default=lambda x:x.item()),encoding='utf-8')
    print(pd.DataFrame(rows4).to_string(index=False))
    print(pd.DataFrame(rows5).query("kind == 'random' and method == 'adaptive'").to_string(index=False))
    print('ALL_CHECKED',len(dirs4),len(dirs5),'max replay error',maxerr)
if __name__=='__main__':main()
