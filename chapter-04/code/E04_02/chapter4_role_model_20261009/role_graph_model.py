"""Role-aware molecular graph model for centralized Chapter 4 experiments.

The molecule encoder is trained from scratch. Reaction components are separated
by chemical role before fusion; this module has no client or federated logic.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from han_gin_from_scratch import HanGIN


class RoleGraphYieldModel(nn.Module):
    def __init__(self, n_molecules: int, condition_sizes, hidden=128):
        super().__init__()
        self.encoder = HanGIN(readout_dim=256)
        self.condition_embeddings = nn.ModuleList(
            [nn.Embedding(int(n), 16) for n in condition_sizes]
        )
        self.project_b = nn.Sequential(nn.Linear(256, hidden), nn.LayerNorm(hidden), nn.ReLU())
        self.project_l = nn.Sequential(nn.Linear(256, hidden), nn.LayerNorm(hidden), nn.ReLU())
        self.project_ctx = nn.Sequential(nn.Linear(256, hidden), nn.LayerNorm(hidden), nn.ReLU())
        self.project_p = nn.Sequential(nn.Linear(256, hidden), nn.LayerNorm(hidden), nn.ReLU())
        cond_dim = 16 * len(condition_sizes)
        self.film_b = nn.Linear(cond_dim, hidden)
        self.film_l = nn.Linear(cond_dim, hidden)
        self.predictor = nn.Sequential(
            nn.Linear(hidden * 5 + cond_dim, 256), nn.PReLU(), nn.Dropout(.15),
            nn.Linear(256, 128), nn.PReLU(), nn.Dropout(.10), nn.Linear(128, 2)
        )

    def forward(self, graph, incidence, product_ids, b_graph_ids, l_graph_ids,
                condition_ids, rows):
        molecule = self.encoder(graph)
        b = self.project_b(molecule[b_graph_ids[rows]])
        l = self.project_l(molecule[l_graph_ids[rows]])
        ctx = self.project_ctx(incidence[rows] @ molecule
                               - molecule[b_graph_ids[rows]]
                               - molecule[l_graph_ids[rows]])
        p = self.project_p(molecule[product_ids[rows]])
        cond = torch.cat([embed(condition_ids[rows, j])
                          for j, embed in enumerate(self.condition_embeddings)], dim=-1)
        b_mod = b * (1. + .25 * torch.tanh(self.film_b(cond)))
        l_mod = l * (1. + .25 * torch.tanh(self.film_l(cond)))
        pair = b_mod * l_mod
        out = self.predictor(torch.cat([b_mod, l_mod, ctx, p, pair, cond], dim=-1))
        return out[:, 0], out[:, 1]


def set_mc_dropout(model):
    model.eval()
    for layer in model.modules():
        if isinstance(layer, nn.Dropout):
            layer.train()


def mc_predict(model, graph, incidence, product_ids, b_graph_ids, l_graph_ids,
               condition_ids, rows, passes=30):
    set_mc_dropout(model)
    with torch.no_grad():
        outputs = [model(graph, incidence, product_ids, b_graph_ids, l_graph_ids,
                         condition_ids, rows)[0].cpu().numpy() for _ in range(passes)]
    model.eval()
    import numpy as np
    return np.mean(outputs, axis=0)
