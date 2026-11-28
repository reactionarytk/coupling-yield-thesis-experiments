"""Development-only inner validation for the role-aware graph model.

Uses only official split 0's outer-training rows. The 1728-row official test
portion is excluded; no federated training or aggregation is performed.
"""
from pathlib import Path
import json
import time

import dgl
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from sklearn.model_selection import train_test_split

from data import SOURCE, load_dataset, official_split, metrics, group_arrays
from model import centered_loss, weight_at
from han_gin_from_scratch import reaction_graph_data
from role_graph_model import RoleGraphYieldModel, mc_predict

torch.set_num_threads(1)
BATCH_SIZE = 512


def build_role_inputs(data, rxns, n_molecules):
    """Map known boryl/leaving structures to graph IDs; encode 3 condition roles."""
    mapping_path = SOURCE / 'results/substrate_component_mapping.csv'
    mapping = pd.read_csv(mapping_path)
    smiles_by_id = dict(zip(mapping.component_id.astype(str), mapping.molecule_smiles.astype(str)))

    molecule_id = {}
    for rxn in rxns:
        left, right = rxn.split('>>', 1)
        for smi in [x for x in left.split('.') if x] + [x for x in right.split('.') if x]:
            mol = Chem.MolFromSmiles(smi.replace('~', '-'))
            key = Chem.MolToSmiles(mol, isomericSmiles=True)
            if key not in molecule_id:
                molecule_id[key] = len(molecule_id)
    if len(molecule_id) != n_molecules:
        raise ValueError(f'Molecule order contract mismatch: {len(molecule_id)} != {n_molecules}')

    graph_id_by_component = {}
    for component_id in data['ids']:
        mol = Chem.MolFromSmiles(smiles_by_id[component_id].replace('~', '-'))
        key = Chem.MolToSmiles(mol, isomericSmiles=True)
        if key not in molecule_id:
            raise ValueError(f'Mapped substrate not found in reaction graphs: {component_id} {key}')
        graph_id_by_component[component_id] = molecule_id[key]

    b_ids = np.asarray([graph_id_by_component[data['ids'][i]] for i in data['b']], dtype=np.int64)
    l_ids = np.asarray([graph_id_by_component[data['ids'][i]] for i in data['l']], dtype=np.int64)
    condition_values = data['cond'][data['c']]
    condition_ids = np.zeros((len(data['y']), condition_values.shape[1]), dtype=np.int64)
    sizes = []
    for j in range(condition_values.shape[1]):
        values = sorted(set(map(str, condition_values[:, j])))
        lookup = {v: i for i, v in enumerate(values)}
        condition_ids[:, j] = [lookup[str(v)] for v in condition_values[:, j]]
        sizes.append(len(values))
    return b_ids, l_ids, condition_ids, sizes


def role_tensors(data, rows):
    return [torch.tensor(data[k][rows], dtype=torch.long) for k in ['b', 'l', 'c']]


def main():
    root = Path(__file__).absolute().parent
    out = root / 'runs' / 'role_graph_inner_v1.json'
    if out.exists():
        raise FileExistsError(out)

    data = load_dataset()
    outer_train, outer_test = official_split(data, 0)
    fit, val = train_test_split(outer_train, test_size=.2, random_state=20261009)
    graphs, incidence_np, product_ids_np, rxns = reaction_graph_data(data, SOURCE)
    b_ids_np, l_ids_np, cond_ids_np, cond_sizes = build_role_inputs(data, rxns, len(graphs))
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    graph = dgl.batch(graphs).to(device)
    incidence = torch.tensor(incidence_np, dtype=torch.float32, device=device)
    product_ids = torch.tensor(product_ids_np, dtype=torch.long, device=device)
    b_graph_ids = torch.tensor(b_ids_np, dtype=torch.long, device=device)
    l_graph_ids = torch.tensor(l_ids_np, dtype=torch.long, device=device)
    condition_ids = torch.tensor(cond_ids_np, dtype=torch.long, device=device)
    target = torch.tensor(data['y'], dtype=torch.float32, device=device)
    val_t = torch.tensor(val, dtype=torch.long, device=device)
    mean, std = float(data['y'][fit].mean()), float(data['y'][fit].std())
    position = {int(row): i for i, row in enumerate(fit)}
    fit_groups = [group_arrays(data, fit, role) for role in ['b', 'l']]
    predictions, member_rows = [], []
    started = time.perf_counter()

    for member in range(3):
        seed = 20261009 + member * 1009
        torch.manual_seed(seed); np.random.seed(seed)
        model = RoleGraphYieldModel(len(graphs), cond_sizes).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[400, 450], gamma=.1)
        best_mae = float('inf'); best_state = None; best_epoch = 0; stale = 0
        train_start = time.perf_counter()
        for epoch in range(1, 501):
            model.train()
            order = np.random.permutation(fit)
            for k in range(len(fit) // BATCH_SIZE):
                batch_np = order[k*BATCH_SIZE:(k+1)*BATCH_SIZE]
                rows = torch.tensor(batch_np, dtype=torch.long, device=device)
                labels = (target[rows] - mean) / std
                mu, logvar = model(graph, incidence, product_ids, b_graph_ids,
                                   l_graph_ids, condition_ids, rows)
                err = mu - labels
                mse = err.square()
                loss = .9*mse.mean() + .1*(mse*torch.exp(-logvar) + logvar).mean()
                positions = np.asarray([position[int(row)] for row in batch_np], dtype=np.int64)
                local_groups = [torch.tensor(g[positions], dtype=torch.long, device=device)
                                for g in fit_groups]
                loss = loss + weight_at(epoch, 500, .05)*sum(
                    centered_loss(err, g) for g in local_groups)
                optimizer.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.); optimizer.step()
            scheduler.step()
            if epoch % 10 == 0:
                pred = mc_predict(model, graph, incidence, product_ids, b_graph_ids,
                                  l_graph_ids, condition_ids, val_t, passes=5)*std+mean
                score = metrics(data['y'][val], pred)
                if score['mae'] < best_mae - 1e-4:
                    best_mae = score['mae']
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    best_epoch = epoch; best_score = score; stale = 0
                else:
                    stale += 1
                print(json.dumps(dict(member=member+1, epoch=epoch, best_epoch=best_epoch,
                                      best_mae=best_mae, elapsed=time.perf_counter()-train_start)),
                      flush=True)
                if stale >= 20:
                    break
        model.load_state_dict(best_state)
        pred = mc_predict(model, graph, incidence, product_ids, b_graph_ids,
                          l_graph_ids, condition_ids, val_t, passes=30)*std+mean
        predictions.append(pred)
        member_rows.append(dict(member=member+1, seed=seed, best_epoch=best_epoch,
                                best_validation=best_score,
                                fit_seconds=time.perf_counter()-train_start,
                                parameters=sum(p.numel() for p in model.parameters())))
        del model, optimizer, scheduler
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    graph_pred = np.mean(predictions, axis=0)
    # Compare a small, predeclared blend grid with the same role branch used in
    # hybrid_official10_v1. This remains development-only model selection.
    prep_rows = role_tensors(data, fit)
    val_rows = role_tensors(data, val)
    from data import preprocessing
    from model import RoleModel
    prep = preprocessing(data, fit, feature='geometry', pair_conditions=False)
    role_pred_members = []
    groups = [torch.tensor(group_arrays(data, fit, role), dtype=torch.long) for role in ['b','l']]
    yfit = torch.tensor(data['y'][fit], dtype=torch.float32)
    for member in range(5):
        seed = 20261009 + member * 1009
        torch.manual_seed(seed); np.random.seed(seed)
        net = RoleModel(prep, dict(dim=32, rank=8, hidden=64, gated=True,
                                   feature='geometry', center_fp=True))
        opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.001)
        for epoch in range(1, 431):
            net.train(); opt.zero_grad(set_to_none=True)
            err = net(*prep_rows) - yfit
            loss = err.abs().mean() + weight_at(epoch, 600, .05)*sum(
                centered_loss(err, group) for group in groups)
            loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.); opt.step()
        net.eval()
        with torch.no_grad(): role_pred_members.append(net(*val_rows).numpy())
    role_pred = np.mean(role_pred_members, axis=0)
    blend = [dict(graph_weight=float(w), **metrics(data['y'][val], w*graph_pred+(1-w)*role_pred))
             for w in np.linspace(0, 1, 21)]
    result = dict(dataset='Perera Suzuki HTE 5760',
                  split='official split 0 outer-train rows only; inner 80/20 seed 20261009',
                  outer_test_rows_excluded=outer_test.tolist(), train_rows=len(fit), val_rows=len(val),
                  architecture='GIN molecule encoder; explicit boryl/leaving/product/context pooling; '
                               'condition-wise FiLM gates; matched-role residual centering',
                  condition_vocab_sizes=cond_sizes, graph_members=member_rows,
                  graph_ensemble_validation=metrics(data['y'][val], graph_pred),
                  role_ensemble_validation=metrics(data['y'][val], role_pred),
                  blend=blend, best_blend=min(blend, key=lambda x: x['mae']),
                  total_seconds=time.perf_counter()-started,
                  graph_predictions=graph_pred.tolist(), role_predictions=role_pred.tolist(),
                  y_val=data['y'][val].tolist())
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print('ROLE_GRAPH_INNER_COMPLETE', json.dumps({k:v for k,v in result.items()
          if k not in ['outer_test_rows_excluded','graph_predictions','role_predictions','y_val']},
          ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
