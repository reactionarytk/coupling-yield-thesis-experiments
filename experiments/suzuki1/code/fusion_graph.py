"""Fit the historical Han-style and role GINE branch structures on grouped Suzuki1."""

import argparse
import time

import dgl
import numpy as np
import pandas as pd
from rdkit import RDLogger
import torch
from torch import nn

from graph import RoleGraph, graph_data, shell
from han_gin_from_scratch import HanReactionGIN
from fusion_splits import plans
from phase2_inputs import PROTOCOLS, condition_matrices, inputs
from quantum_descriptors import OUTPUT
from quantum_features import get_roles

MODES = ("gin", "gine", "gine_site")


class HanBranch(HanReactionGIN):
    def __init__(self):
        super().__init__(0)

    def forward(self, graph, indices, conditions, neighbors, mask, verified):
        encoded = self.gin(graph)[indices]
        return self.head(torch.cat((encoded[:, :2].sum(1), encoded[:, 2]), dim=1))


class TypedRoleBranch(RoleGraph):
    def __init__(self, condition_dim, site):
        super().__init__([1, 1, 1], "site" if site else "original")
        del self.condition_embeddings
        self.condition = nn.Linear(condition_dim, 48)

    def forward(self, graph, indices, conditions, neighbors, mask, verified):
        enc = self.encoder
        if self.mode == "site":
            nodes = enc.project_node(graph.ndata["attr"])
            edges = enc.project_edge(graph.edata["edge_attr"])
            for i, layer in enumerate(enc.layers):
                nodes = layer(graph, nodes, edges)
                nodes = enc.dropout(torch.relu(nodes) if i < len(enc.layers) - 1 else nodes)
            pooled = enc.readout(enc.pool(graph, nodes))
            local = enc.readout((nodes[neighbors] * mask[..., None]).sum(2)
                                / mask.sum(2).clamp(min=1)[..., None])
        else:
            pooled = enc(graph)
        boryl, leaving, product = pooled[indices].unbind(1)
        boryl, leaving, product = self.project_b(boryl), self.project_l(leaving), self.project_p(product)
        if self.mode == "site":
            boryl = boryl + self.local_b(local[:, 0]) * verified[:, None]
            leaving = leaving + self.local_l(local[:, 1]) * verified[:, None]
        context = self.project_ctx(pooled.new_zeros((len(indices), 256)))
        cond = self.condition(conditions)
        boryl = boryl * (1 + .25 * torch.tanh(self.film_b(cond)))
        leaving = leaving * (1 + .25 * torch.tanh(self.film_l(cond)))
        return self.predictor(torch.cat((boryl, leaving, context, product, boryl * leaving, cond), dim=1))


def graph_batch(rows, ids, roles, condition, label, device):
    graphs, offset, seen, size = [], {}, {}, 0
    reactants, neighborhoods, verified = [], [], []
    for i in ids:
        info = roles[i]
        species = (*info["pair"], rows[i]["product"])
        for s in species:
            if s not in seen:
                seen[s], offset[s] = len(graphs), size
                g = graph_data(s)
                size += g.num_nodes()
                graphs.append(g)
        reactants.append([seen[s] for s in species])
        ready = None not in info["correct"]
        verified.append(ready)
        neighborhoods.append([tuple(offset[s] + j for j in shell(s, c))
                              for s, c in zip(species, info["correct"])] if ready else [(), ()])
    width = max(1, max(len(part) for pair in neighborhoods for part in pair))
    padding = np.zeros((len(ids), 2, width), dtype=np.int64)
    mask = np.zeros(padding.shape, dtype=np.float32)
    for i, pair in enumerate(neighborhoods):
        for side, values in enumerate(pair):
            padding[i, side, :len(values)] = values
            mask[i, side, :len(values)] = 1
    args = (dgl.batch(graphs).to(device), *[torch.as_tensor(x, device=device) for x in
            (reactants, condition, padding, mask, verified)])
    return args, torch.as_tensor(label, device=device)


def prepare_batches(rows, train, test, roles, target, batch_size, seed, device):
    tc, vc, _ = condition_matrices(rows, train, test, typed=True)
    # Unseen categories already become zero in the one-hot block.
    tc, vc = tc[:, :-3].toarray(), vc[:, :-3].toarray()
    mean, scale = float(target[train].mean()), max(float(target[train].std()), 1e-6)
    y = ((target - mean) / scale).astype(np.float32)
    rng = np.random.default_rng(seed)

    def split(ids, condition, order):
        pieces = np.array_split(order, int(np.ceil(len(ids) / batch_size)))
        return [graph_batch(rows, ids[p], roles, condition[p], y[ids[p]], device) for p in pieces]

    batches = [split(train, tc, rng.permutation(len(train))) for _ in range(2)]
    return batches, split(test, vc, np.arange(len(test))), mean, scale, tc.shape[1]


def train_branch(mode, train, test, mean, scale, input_dim, epochs, seed, device, mc):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = (HanBranch() if mode == "gin" else TypedRoleBranch(input_dim, mode == "gine_site")).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=1e-5)
    model.train()
    for epoch in range(epochs):
        for args, target in train[epoch % 2]:
            mu, logvar = model(*args).unbind(1)
            var = logvar.clamp(-5, 5)
            err = (mu - target).square()
            loss = (.9 * err + .1 * (err * torch.exp(-var) + var)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
    model.eval()
    if mc > 1:
        for layer in model.modules():
            if isinstance(layer, nn.Dropout):
                layer.train()
    with torch.no_grad():
        pred = [torch.stack([model(*p)[..., 0] for _ in range(mc)]).mean(0) for p, _ in test]
        observed = (torch.cat(pred) * scale + mean).clamp(0, 100).cpu().numpy()
    if not np.isfinite(observed).all():
        raise ValueError(f"nonfinite predictions: {mode}")
    return observed, sum(p.numel() for p in model.parameters())


def prediction_dir(epochs, batch, mc):
    return OUTPUT / f"graph_e{epochs}_b{batch}_mc{mc}"


def run(args):
    RDLogger.DisableLog("rdApp.*")
    rows = inputs()
    y = np.asarray([r["y"] for r in rows])
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = prediction_dir(args.epochs, args.batch, args.mc)
    out.mkdir(parents=True, exist_ok=True)
    for protocol in args.protocols:
        for fold, group, tasks in plans(rows, protocol):
            if args.fold and fold != args.fold:
                continue
            for task, fit, test in tasks:
                if args.evaluate_only and task != "evaluate":
                    continue
                prefix = f"{protocol}_{fold}_{task}_{args.seed}"
                pieces = [mode for mode in args.branches if not (out / f"{prefix}_{mode}.csv").exists()]
                if not pieces:
                    continue
                # Role preparation can run separately. Reuse its fold-specific cached outputs.
                roles = get_roles(rows, protocol, fold, fit, test, task)
                seed = args.seed + 100 * fold + (int(task[-1]) if task.startswith("bank") else 0)
                batches = prepare_batches(rows, fit, test, roles, y, args.batch, seed, device)
                for mode in pieces:
                    start = time.perf_counter()
                    prediction, parameters = train_branch(mode, *batches, args.epochs, seed, device, args.mc)
                    elapsed = time.perf_counter() - start
                    temp = out / f"{prefix}_{mode}.tmp"
                    pd.DataFrame(dict(row_index=[rows[i]["index"] for i in test], prediction=prediction,
                                      n_fit=len(fit), parameters=parameters, seconds=elapsed)).to_csv(temp, index=False)
                    temp.replace(out / f"{prefix}_{mode}.csv")
                    print(protocol, fold, task, mode, round(elapsed, 1), "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocols", nargs="+", choices=PROTOCOLS)
    parser.add_argument("--branches", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch", type=int, default=384)
    parser.add_argument("--seed", type=int, default=524)
    parser.add_argument("--mc", type=int, default=1)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--evaluate-only", action="store_true")
    run(parser.parse_args())
