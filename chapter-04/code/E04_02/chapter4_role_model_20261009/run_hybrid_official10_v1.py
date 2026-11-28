"""Frozen 10-split centralized hybrid benchmark for the Suzuki HTE dataset."""
from pathlib import Path
import csv
import json
import time
import numpy as np
import pandas as pd
import torch
import dgl

from data import SOURCE, load_dataset, official_split, metrics, preprocessing, group_arrays, sha256
from model import RoleModel, centered_loss, weight_at
from han_gin_from_scratch import HanReactionGIN, reaction_graph_data, mc_predict

torch.set_num_threads(1)


def role_arrays(data, rows):
    return [torch.tensor(data[k][rows], dtype=torch.long) for k in ['b', 'l', 'c', 'pair']]


def main():
    root = Path(__file__).absolute().parent
    out = root / 'runs' / 'hybrid_official10_v1'
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    data = load_dataset()
    graphs, incidence_np, product_ids_np, _ = reaction_graph_data(data, SOURCE)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    graph = dgl.batch(graphs).to(device)
    incidence = torch.tensor(incidence_np, dtype=torch.float32, device=device)
    product_ids = torch.tensor(product_ids_np, dtype=torch.long, device=device)
    predictions=[]; rows_out=[]
    manifest = dict(dataset='Suzuki HTE 5760; official 10 random 70/30 splits',
                    model='Han-style GIN from scratch, 3 members, matched-role auxiliary weight .05; '
                          'role-conditioned model, 5 members; fixed GIN blend weight .60',
                    training='GIN Adam 5e-4, wd 1e-5, batch128, 500 epochs, LR milestones 400/450; '
                             'role model AdamW lr.003 wd.001, 430 epochs; MC dropout 30 passes for GIN',
                    device=str(device), gin_members=3, role_members=5, fixed_gin_weight=.60,
                    source_hashes=data['source_hashes'],
                    code_hashes={p.name:sha256(p) for p in root.glob('*.py')},
                    split_hashes={str(SOURCE/f'data/random_split_{n}.tsv'):
                                  sha256(SOURCE/f'data/random_split_{n}.tsv') for n in range(10)},
                    status='running')
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    total_start=time.perf_counter()

    for split_id in range(10):
        train,test=official_split(data,split_id)
        target_all=torch.tensor(data['y'],dtype=torch.float32,device=device)
        mean,std=float(data['y'][train].mean()),float(data['y'][train].std())
        fit_groups=[group_arrays(data,train,role) for role in ['b','l']]
        position={int(row):i for i,row in enumerate(train)}
        gin_predictions=[];gin_member_times=[]
        fold_start=time.perf_counter()
        for member in range(3):
            seed=20261009+split_id*100000+member*1009
            torch.manual_seed(seed);np.random.seed(seed)
            model=HanReactionGIN(len(graphs)).to(device)
            optimizer=torch.optim.Adam(model.parameters(),lr=5e-4,weight_decay=1e-5)
            scheduler=torch.optim.lr_scheduler.MultiStepLR(optimizer,milestones=[400,450],gamma=.1)
            member_start=time.perf_counter()
            for epoch in range(1,501):
                model.train();order=np.random.permutation(train)
                for k in range(len(train)//128):
                    batch_np=order[k*128:(k+1)*128]
                    batch=torch.tensor(batch_np,dtype=torch.long,device=device)
                    labels=(target_all[batch]-mean)/std
                    mu,logvar=model(graph,incidence,product_ids,batch)
                    err=mu-labels;mse=err.square()
                    loss=.9*mse.mean()+.1*(mse*torch.exp(-logvar)+logvar).mean()
                    pos=np.asarray([position[int(row)] for row in batch_np],dtype=np.int64)
                    groups=[torch.tensor(g[pos],dtype=torch.long,device=device) for g in fit_groups]
                    loss=loss+weight_at(epoch,500,.05)*sum(centered_loss(err,g) for g in groups)
                    optimizer.zero_grad(set_to_none=True);loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
                scheduler.step()
                if epoch%100==0:
                    print(json.dumps(dict(split=split_id,model='GIN',member=member+1,epoch=epoch,
                                          elapsed_fold=time.perf_counter()-fold_start)),flush=True)
            test_t=torch.tensor(test,dtype=torch.long,device=device)
            gin_predictions.append(mc_predict(model,graph,incidence,product_ids,test_t,passes=30)*std+mean)
            gin_member_times.append(time.perf_counter()-member_start)
            del model,optimizer,scheduler
            if torch.cuda.is_available():torch.cuda.empty_cache()
        gin_pred=np.mean(gin_predictions,axis=0)

        prep=preprocessing(data,train,feature='geometry',pair_conditions=False)
        train_ids=role_arrays(data,train);test_ids=role_arrays(data,test)
        yfit=torch.tensor(data['y'][train],dtype=torch.float32)
        role_groups=[torch.tensor(group_arrays(data,train,r),dtype=torch.long) for r in ['b','l']]
        role_predictions=[];role_times=[]
        for member in range(5):
            seed=20261009+split_id*100000+member*1009
            torch.manual_seed(seed);np.random.seed(seed)
            model=RoleModel(prep,dict(dim=32,rank=8,hidden=64,gated=True,
                                     feature='geometry',center_fp=True))
            optimizer=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.001)
            member_start=time.perf_counter()
            for epoch in range(1,431):
                model.train();optimizer.zero_grad(set_to_none=True)
                pred=model(*train_ids);err=pred-yfit
                loss=err.abs().mean()+weight_at(epoch,600,.05)*sum(
                    centered_loss(err,g) for g in role_groups)
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
            model.eval()
            with torch.no_grad():role_predictions.append(model(*test_ids).numpy())
            role_times.append(time.perf_counter()-member_start)
        role_pred=np.mean(role_predictions,axis=0)
        hybrid_pred=.60*gin_pred+.40*role_pred
        fold_metrics=dict(split_id=split_id,n_train=len(train),n_test=len(test),
                          gin=metrics(data['y'][test],gin_pred),
                          role=metrics(data['y'][test],role_pred),
                          hybrid=metrics(data['y'][test],hybrid_pred),
                          gin_fit_seconds_mean=float(np.mean(gin_member_times)),
                          role_fit_seconds_mean=float(np.mean(role_times)),
                          fold_seconds=time.perf_counter()-fold_start)
        rows_out.append(fold_metrics)
        with (out/'metrics_by_split.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(fold_metrics)+'\n')
        for family,pred in [('gin',gin_pred),('role',role_pred),('hybrid',hybrid_pred)]:
            for idx,ytrue,ypred in zip(test,data['y'][test]*100,np.clip(pred,0,1)*100):
                predictions.append(dict(split_id=split_id,family=family,
                                        original_index=int(data['original_index'][idx]),
                                        y_true=float(ytrue),y_pred=float(ypred)))
        pd.DataFrame(rows_out).to_csv(out/'metrics_by_split.csv',index=False,encoding='utf-8-sig')
        pd.DataFrame(predictions).to_csv(out/'predictions.csv.gz',index=False,compression='gzip')
        print('FOLD_COMPLETE',json.dumps(fold_metrics),flush=True)

    summary=[]
    for family in ['gin','role','hybrid']:
        summary.append(dict(family=family,n=10,
            mae_mean=float(np.mean([x[family]['mae'] for x in rows_out])),
            mae_sd=float(np.std([x[family]['mae'] for x in rows_out],ddof=1)),
            rmse_mean=float(np.mean([x[family]['rmse'] for x in rows_out])),
            rmse_sd=float(np.std([x[family]['rmse'] for x in rows_out],ddof=1)),
            r2_mean=float(np.mean([x[family]['r2'] for x in rows_out])),
            r2_sd=float(np.std([x[family]['r2'] for x in rows_out],ddof=1)),
            fit_seconds_mean=float(np.mean([x['gin_fit_seconds_mean'] if family=='gin' else
                                           x['role_fit_seconds_mean'] if family=='role' else
                                           x['gin_fit_seconds_mean']+x['role_fit_seconds_mean']
                                           for x in rows_out]))))
    payload=dict(completed=True,n_outer_folds=10,total_seconds=time.perf_counter()-total_start,
                 protocol='frozen hyperparameters and blend weight; no outer-test selection',
                 summary=summary,folds=rows_out)
    (out/'complete.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    manifest['status']='complete'
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print('HYBRID_OFFICIAL10_COMPLETE',json.dumps(payload,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
