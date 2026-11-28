"""Frozen official-split evaluation of the inner-selected three-branch blend."""
from pathlib import Path
import json
import time

import dgl
import numpy as np
import pandas as pd
import torch

from data import SOURCE, load_dataset, official_split, metrics, group_arrays
from model import centered_loss, weight_at
from han_gin_from_scratch import reaction_graph_data
from role_graph_model import RoleGraphYieldModel, mc_predict
from run_role_graph_inner import build_role_inputs

torch.set_num_threads(1)
BATCH_SIZE = 512
WEIGHTS = {'gin': .35, 'role': .20, 'role_graph': .45}
EPOCHS = [200, 480, 460]  # frozen from the development-only early-stopping runs


def main():
    root = Path(__file__).absolute().parent
    out = root / 'runs' / 'role_graph_blend_official10_v1'
    if out.exists(): raise FileExistsError(out)
    out.mkdir(parents=True)
    data = load_dataset()
    graphs, incidence_np, product_ids_np, rxns = reaction_graph_data(data, SOURCE)
    b_np, l_np, cond_np, cond_sizes = build_role_inputs(data, rxns, len(graphs))
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    graph = dgl.batch(graphs).to(device)
    incidence = torch.tensor(incidence_np, dtype=torch.float32, device=device)
    product_ids = torch.tensor(product_ids_np, dtype=torch.long, device=device)
    b_ids = torch.tensor(b_np, dtype=torch.long, device=device)
    l_ids = torch.tensor(l_np, dtype=torch.long, device=device)
    condition_ids = torch.tensor(cond_np, dtype=torch.long, device=device)

    prior_path = root / 'runs' / 'hybrid_official10_v1' / 'predictions.csv.gz'
    prior = pd.read_csv(prior_path)
    prior_map = {(int(r.split_id), int(r.original_index), r.family): float(r.y_pred)/100.
                 for r in prior.itertuples() if r.family in ('gin','role')}
    metrics_rows, prediction_rows = [], []
    started = time.perf_counter()
    for split_id in range(10):
        train, test = official_split(data, split_id)
        target = torch.tensor(data['y'], dtype=torch.float32, device=device)
        mean, std = float(data['y'][train].mean()), float(data['y'][train].std())
        fit_groups = [group_arrays(data, train, role) for role in ['b','l']]
        position = {int(row): i for i, row in enumerate(train)}
        member_predictions, member_times = [], []
        fold_start = time.perf_counter()
        for member, epochs in enumerate(EPOCHS):
            seed = 20261009 + split_id*100000 + member*1009
            torch.manual_seed(seed); np.random.seed(seed)
            model = RoleGraphYieldModel(len(graphs), cond_sizes).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-5)
            scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[400,450], gamma=.1)
            train_start = time.perf_counter()
            for epoch in range(1, epochs+1):
                model.train(); order=np.random.permutation(train)
                for k in range(len(train)//BATCH_SIZE):
                    batch_np=order[k*BATCH_SIZE:(k+1)*BATCH_SIZE]
                    rows=torch.tensor(batch_np,dtype=torch.long,device=device)
                    labels=(target[rows]-mean)/std
                    mu,logvar=model(graph,incidence,product_ids,b_ids,l_ids,condition_ids,rows)
                    err=mu-labels;mse=err.square()
                    loss=.9*mse.mean()+.1*(mse*torch.exp(-logvar)+logvar).mean()
                    pos=np.asarray([position[int(row)] for row in batch_np],dtype=np.int64)
                    groups=[torch.tensor(g[pos],dtype=torch.long,device=device) for g in fit_groups]
                    loss=loss+weight_at(epoch,500,.05)*sum(centered_loss(err,g) for g in groups)
                    optimizer.zero_grad(set_to_none=True);loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
                scheduler.step()
            test_t=torch.tensor(test,dtype=torch.long,device=device)
            pred=mc_predict(model,graph,incidence,product_ids,b_ids,l_ids,condition_ids,
                            test_t,passes=30)*std+mean
            member_predictions.append(pred)
            member_times.append(time.perf_counter()-train_start)
            print(json.dumps(dict(split=split_id,member=member+1,epochs=epochs,
                                  seconds=member_times[-1])),flush=True)
            del model,optimizer,scheduler
            if torch.cuda.is_available():torch.cuda.empty_cache()

        graph_pred=np.mean(member_predictions,axis=0)
        old_gin=np.asarray([prior_map[(split_id,int(data['original_index'][i]),'gin')] for i in test])
        old_role=np.asarray([prior_map[(split_id,int(data['original_index'][i]),'role')] for i in test])
        blend_pred=WEIGHTS['gin']*old_gin+WEIGHTS['role']*old_role+WEIGHTS['role_graph']*graph_pred
        record=dict(split_id=split_id,n_train=len(train),n_test=len(test),
                    gin=metrics(data['y'][test],old_gin),role=metrics(data['y'][test],old_role),
                    role_graph=metrics(data['y'][test],graph_pred),
                    blend=metrics(data['y'][test],blend_pred),
                    role_graph_fit_seconds_mean=float(np.mean(member_times)),
                    fold_seconds=time.perf_counter()-fold_start)
        metrics_rows.append(record)
        for family,pred in [('role_graph',graph_pred),('blend',blend_pred)]:
            for idx,ytrue,ypred in zip(test,data['y'][test]*100,np.clip(pred,0,1)*100):
                prediction_rows.append(dict(split_id=split_id,family=family,
                                             original_index=int(data['original_index'][idx]),
                                             y_true=float(ytrue),y_pred=float(ypred)))
        pd.DataFrame(metrics_rows).to_csv(out/'metrics_by_split.csv',index=False,encoding='utf-8-sig')
        pd.DataFrame(prediction_rows).to_csv(out/'predictions.csv.gz',index=False,compression='gzip')
        print('FOLD_COMPLETE',json.dumps(record),flush=True)

    summary=[]
    for family in ['role_graph','blend']:
        summary.append(dict(family=family,n=10,
            mae_mean=float(np.mean([x[family]['mae'] for x in metrics_rows])),
            mae_sd=float(np.std([x[family]['mae'] for x in metrics_rows],ddof=1)),
            rmse_mean=float(np.mean([x[family]['rmse'] for x in metrics_rows])),
            rmse_sd=float(np.std([x[family]['rmse'] for x in metrics_rows],ddof=1)),
            r2_mean=float(np.mean([x[family]['r2'] for x in metrics_rows])),
            r2_sd=float(np.std([x[family]['r2'] for x in metrics_rows],ddof=1))))
    payload=dict(completed=True,n_outer_folds=10,total_seconds=time.perf_counter()-started,
                 protocol='Weights and epochs selected on split0 outer-train inner validation; frozen before all official outer tests',
                 weights=WEIGHTS,member_epochs=EPOCHS,summary=summary,folds=metrics_rows)
    (out/'complete.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'manifest.json').write_text(json.dumps(dict(dataset='Suzuki HTE 5760; official 10 random 70/30 splits',
        architecture='from-scratch role-aware GIN; explicit boryl/leaving/context/product pooling; condition FiLM',
        weights=WEIGHTS,member_epochs=EPOCHS,batch_size=BATCH_SIZE,device=str(device),status='complete'),
        ensure_ascii=False,indent=2),encoding='utf-8')
    print('ROLE_GRAPH_BLEND_OFFICIAL10_COMPLETE',json.dumps(payload,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
