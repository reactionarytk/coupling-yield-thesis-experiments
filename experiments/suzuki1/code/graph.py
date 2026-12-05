"""Train the original role GINE head and matched site-readout variants on Suzuki1."""

import argparse
from functools import lru_cache
import importlib.util
import json
import sys
import time

import dgl
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from sklearn.model_selection import GroupKFold
import torch
import torch.nn as nn

from config import GNAN_CODE, GRAPH_CODE
from cohort import RESULTS, load_rows, splits, yield_band, role_output, fit as fit_roles

sys.path.insert(0, str(GRAPH_CODE))
from han_gin_from_scratch import molecule_graph
from role_graph_model import RoleGraphYieldModel

MODES = ("original","symmetric","fixed_role","site","wrong_site","global_control","fixed_site","gnan")


@lru_cache(None)
def graph_data(smiles):
    return molecule_graph(smiles)


@lru_cache(None)
def shell(smiles, center):
    if center is None:
        return ()
    mol = Chem.RemoveHs(Chem.MolFromSmiles(smiles))
    return tuple(int(i) for i in np.flatnonzero(Chem.GetDistanceMatrix(mol)[center] <= 1))


def load_gnan():
    archive = GNAN_CODE
    sys.path.insert(0,str(archive))
    spec = importlib.util.spec_from_file_location("author_gnan",archive/"model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.reactionMPNN


class LiteratureGNAN(nn.Module):
    """Use author MPNN and additive networks with matching condition information."""
    def __init__(self, sizes):
        super().__init__()
        self.network = load_gnan()(155,8,n_cat=2)
        self.condition = nn.ModuleList(nn.Embedding(n,16) for n in sizes)
        self.condition_link = nn.Linear(16*len(sizes),self.network.feats)

    def forward(self, g, indices, conditions, neighbors, masks, verified):
        with g.local_scope():
            g.ndata["node_feats"] = g.ndata["attr"]
            g.edata["edge_feats"] = g.edata["edge_attr"]
            h = self.network.mpnn(g)[indices]
        cond = torch.cat([e(conditions[:,i]) for i,e in enumerate(self.condition)],dim=-1)
        rxn = self.network.embed(torch.cat([h[:,:2].mean(1),h[:,2]],dim=-1))+self.condition_link(cond)
        kinds = torch.eye(2,device=h.device).expand(len(h),-1,-1)
        contributions = self.network.predict(torch.cat([h[:,:2]-rxn[:,None],kinds],dim=-1))
        mu = contributions[:,:,0].sum(1)
        logvar = torch.logsumexp(contributions[:,:,1],dim=1)
        return mu,logvar,contributions[:,:,0]


class RoleGraph(RoleGraphYieldModel):
    def __init__(self,sizes,mode):
        super().__init__(0,sizes)
        self.mode = mode
        if mode in ("site","wrong_site","global_control","fixed_site"):
            self.local_b = nn.Linear(256,128,bias=False)
            self.local_l = nn.Linear(256,128,bias=False)

    def forward(self,g,indices,conditions,neighbors,masks,verified):
        enc = self.encoder
        if self.mode in ("site","wrong_site","global_control","fixed_site"):
            h = enc.project_node(g.ndata["attr"])
            e = enc.project_edge(g.edata["edge_attr"])
            for j, layer in enumerate(enc.layers):
                h = layer(g,h,e)
                h = enc.dropout(torch.relu(h) if j < len(enc.layers)-1 else h)
            pooled = enc.readout(enc.pool(g,h))
            if self.mode == "global_control":
                local = pooled[indices[:,:2]] * verified[:,None,None]
            else:
                local = enc.readout((h[neighbors]*masks[...,None]).sum(2)/masks.sum(2).clamp(min=1)[...,None])
                local = local * verified[:,None,None]
        else:
            pooled = enc(g)
        a,b,p = pooled[indices].unbind(1)
        if self.mode == "symmetric":
            a,b = (a+b)/2, torch.abs(a-b)
        a,b,p = self.project_b(a),self.project_l(b),self.project_p(p)
        if self.mode in ("site","wrong_site","global_control","fixed_site"):
            a = a+self.local_b(local[:,0])
            b = b+self.local_l(local[:,1])
        ctx = self.project_ctx(torch.zeros(len(a),256,device=a.device))
        cond = torch.cat([e(conditions[:,i]) for i,e in enumerate(self.condition_embeddings)],dim=-1)
        a = a*(1+.25*torch.tanh(self.film_b(cond)))
        b = b*(1+.25*torch.tanh(self.film_l(cond)))
        out = self.predictor(torch.cat([a,b,ctx,p,a*b,cond],dim=-1))
        return out[:,0],out[:,1],None


FIELDS = ("Reagent","CatalystSMILES","SolventSMILES","Temperature")


def strings(row):
    return tuple(";".join(sorted(k for k in row["cond"] if k.startswith(f+"="))) for f in FIELDS)


def vocabulary(rows,fit_indices):
    return [{s:i+1 for i,s in enumerate(sorted({strings(rows[j])[k] for j in fit_indices}))}
            for k in range(len(FIELDS))]


def make_batch(rows,ids,roles,mode,vocab,device):
    graphs, offsets, graph_ids = [],[],{}
    index, nodes, conditions, site_flags = [],[],[],[]
    total = 0
    for i in ids:
        row, r = rows[i],roles[str(i)]
        pair = tuple(r["pair"])
        centers = r["wrong"] if mode == "wrong_site" else r["correct"]
        if mode in ("fixed_role","fixed_site","gnan","symmetric"):
            centers = [centers[pair.index(s)] for s in row["role_pair"]]
            pair = row["role_pair"]
        all_mols = (*pair,row["product"])
        for smiles in all_mols:
            if smiles not in graph_ids:
                graph = graph_data(smiles)
                graph_ids[smiles] = len(graphs)
                graphs.append(graph)
                offsets.append(total)
                total += graph.num_nodes()
        index.append([graph_ids[s] for s in all_mols])
        local_nodes = [tuple(offsets[graph_ids[s]]+k for k in shell(s,c)) for s,c in zip(pair,centers)]
        site_flags.append(r["site_status"]=="matched_control")
        nodes.append(local_nodes if site_flags[-1] else [(),()])
        conditions.append([tokens.get(key,0) for tokens,key in zip(vocab,strings(row))])
    width = max(1,max(len(neighbor) for pair in nodes for neighbor in pair))
    padded = np.zeros((len(ids),2,width),dtype=np.int64)
    mask = np.zeros_like(padded,dtype=np.float32)
    for i,pair in enumerate(nodes):
        for j,part in enumerate(pair):
            padded[i,j,:len(part)],mask[i,j,:len(part)] = part,1
    return (dgl.batch(graphs).to(device),torch.as_tensor(index,device=device),
            torch.as_tensor(conditions,device=device),torch.as_tensor(padded,device=device),
            torch.as_tensor(mask,device=device),torch.as_tensor(site_flags,device=device))


def fit_model(rows,y,train,test,group,roles,mode,fold,budget,batch_size,device,refit):
    a,b = next(GroupKFold(5).split(train,groups=group[train]))
    fit, val = train[a], train[b]
    outer_roles = roles
    if refit and mode not in ("fixed_role","gnan","symmetric"):
        package = fit_roles([rows[i]["prepared"] for i in fit],family="Suzuki")
        roles = {str(i):role_output(rows[i],package) for i in train}
    vocab = vocabulary(rows,fit)
    def reset():
        torch.manual_seed(524+fold)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(524+fold)
        factory = LiteratureGNAN if mode=="gnan" else lambda sizes: RoleGraph(sizes,mode)
        network = factory([len(x)+1 for x in vocab]).to(device)
        return network,torch.optim.AdamW(network.parameters(),lr=.0008,weight_decay=1e-5)
    model,optimizer = reset()
    mean,std = float(y[fit].mean()),float(y[fit].std())
    # Two fixed batched permutations keep the training budgets equal and avoid graph batching inside each epoch.
    rng = np.random.default_rng(524+fold)
    chunks = lambda idx: np.array_split(idx,int(np.ceil(len(idx)/batch_size)))
    def prepare_chunks(indices):
        return [(idx,make_batch(rows,idx,roles,mode,vocab,device)) for idx in indices]
    def batches(indices):
        return [prepare_chunks(chunks(rng.permutation(indices))) for _ in range(2)]
    train_batches = batches(fit)
    validation_batches = prepare_chunks(chunks(val))
    def predict(prepared):
        model.eval()
        with torch.no_grad():
            return np.concatenate([(model(*batch)[0]*std+mean).clamp(0,100).cpu().numpy() for _,batch in prepared])
    best, checkpoint, chosen = float("inf"),None,0
    def step(epoch):
        model.train()
        for idx,batch in train_batches[epoch%2]:
            label = torch.tensor((y[idx]-mean)/std,dtype=torch.float32,device=device)
            mu,logvar,contributions = model(*batch)
            logvar = logvar.clamp(-5,5)
            err = (mu-label).square()
            loss = .9*err.mean()+.1*(err*torch.exp(-logvar)+logvar).mean()
            if contributions is not None:
                loss = loss+contributions.mean(0).square().sum()
                centered = contributions-contributions.mean(0)
                cov = (centered[:,0]*centered[:,1]).mean()
                var = centered.square().mean(0)
                loss = loss+.01*cov.square()/(var.prod()+1e-8)
                loss = loss+.01*(label.square()*contributions.square().sum(1) /
                                 contributions.var(dim=1,unbiased=False).clamp(min=1e-3)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5)
            optimizer.step()
    for epoch in range(1,budget+1):
        step(epoch)
        if epoch % 2 == 0 or epoch == budget:
            loss = float(np.mean(np.abs(predict(validation_batches)-y[val])))
            if loss < best:
                best,chosen = loss,epoch
                checkpoint = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if checkpoint is None:
        raise RuntimeError(f"nonfinite training for {mode}, fold {fold}")
    del train_batches,validation_batches
    if refit:
        roles = outer_roles
        vocab = vocabulary(rows,train)
        mean,std = float(y[train].mean()),float(y[train].std())
        model,optimizer = reset()
        train_batches = batches(train)
        for epoch in range(1,chosen+1):
            step(epoch)
        del train_batches
    else:
        model.load_state_dict(checkpoint)
    pred = predict(prepare_chunks(chunks(test)))
    return pred,best,chosen,sum(p.numel() for p in model.parameters()),len(fit),len(val)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol",default="product_scaffold",choices=("product_scaffold","boryl_unseen"))
    ap.add_argument("--models",nargs="+",choices=MODES,default=MODES)
    ap.add_argument("--epochs",type=int,default=18)
    ap.add_argument("--batch",type=int,default=160)
    ap.add_argument("--fold",type=int,default=0)
    ap.add_argument("--tag",choices=("graph","graph_long"),default="graph")
    ap.add_argument("--refit",action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    RDLogger.DisableLog("rdApp.*")
    rows = load_rows()
    y = np.array([r["y"] for r in rows])
    for fold,train,test,group in splits(rows,args.protocol):
        if args.fold and fold!=args.fold:
            continue
        source = RESULTS/f"roles_{args.protocol}_{fold}.json"
        deadline = time.monotonic()+600
        while not source.exists() and time.monotonic()<deadline:
            time.sleep(1)
        roles = json.loads(source.read_text(encoding="utf-8"))
        for name in args.models:
            output = RESULTS/f"{args.tag}_{args.protocol}_{name}_{fold}.csv"
            if output.exists():
                continue
            start = time.monotonic()
            pred,score,chosen,params,n_fit,n_val = fit_model(rows,y,train,test,group,roles,name,fold,args.epochs,args.batch,device,args.refit)
            pd.DataFrame(dict(protocol=args.protocol,fold=fold,model=name,budget_epochs=args.epochs,
                              reaction_id=[rows[i]["reaction_id"] for i in test],
                              old_csv_row_index=[rows[i]["index"] for i in test],group=group[test],
                              scaffold=[rows[i]["scaffold"] for i in test],y=y[test],yield_band=yield_band(y[test]),
                              prediction=pred,inner_mae=score,selected_epoch=chosen,parameters=params,
                              n_fit=n_fit,n_val=n_val,refit=args.refit,n_final_fit=len(train) if args.refit else n_fit,
                              site_status=[roles[str(i)]["site_status"] for i in test],
                              role_status=[roles[str(i)]["role_status"] for i in test])).to_csv(output,index=False)
            print("graph",args.protocol,fold,name,chosen,round(np.mean(np.abs(pred-y[test])),4),
                  round(time.monotonic()-start,1),"s",flush=True)


if __name__=="__main__":
    main()
