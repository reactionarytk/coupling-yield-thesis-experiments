"""From-scratch GIN reaction model inspired by Han et al. (2024).

This implementation is a centralized Chapter 4 baseline/feature branch. It
does not load a pretrained checkpoint and contains no federated logic.
"""
from __future__ import annotations

import os
import numpy as np
import torch
import torch.nn as nn
import dgl
from dgl.nn.pytorch import GINEConv
from dgl.nn.pytorch.glob import AvgPooling
from rdkit import Chem


def _one_hot(value, choices):
    return [value == x for x in choices]


def _potential_stereo(mol):
    # Match the reference feature contract: only specified stereochemistry is
    # encoded as a node/bond feature.
    for item in Chem.FindPotentialStereo(mol):
        if str(item.specified) != 'Specified':
            continue
        if str(item.type) == 'Atom_Tetrahedral':
            mol.GetAtomWithIdx(item.centeredOn).SetProp('Chirality', str(item.descriptor))
        elif str(item.type) == 'Bond_Double':
            mol.GetBondWithIdx(item.centeredOn).SetProp('Stereochemistry', str(item.descriptor))


def _donor_acceptor_atoms(mol):
    donors, acceptors = set(), set()
    for feature in _ensure_feature_factory().GetFeaturesForMol(mol):
        atoms = feature.GetAtomIds()
        if not atoms:
            continue
        if feature.GetFamily() == 'Donor':
            donors.add(atoms[0])
        elif feature.GetFamily() == 'Acceptor':
            acceptors.add(atoms[0])
    return donors, acceptors


def _atom_attr(atom, donors, acceptors):
    charge_choices = [1, 2, 3, 4, 5, -1, -2, -3, -4, -5, 0]
    degree_choices = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0]
    valence_choices = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0]
    hybrid_choices = ['SP', 'SP2', 'SP3', 'SP3D', 'SP3D2', 'S', 'UNSPECIFIED']
    hydrogen_choices = [1, 2, 3, 4, 5, 6, 0]
    z = np.asarray(_one_hot(atom.GetAtomicNum(), list(range(1, 119))), dtype=np.float32)
    charge = np.asarray(_one_hot(atom.GetFormalCharge(), charge_choices[:-1]), dtype=np.float32)
    charge[1:5] = charge[1:5].max()
    charge[6:10] = charge[6:10].max()
    charge = np.delete(charge, [2, 3, 4, 7, 8, 9])
    degree = np.asarray(_one_hot(atom.GetDegree(), degree_choices[:-1]), dtype=np.float32)
    degree[5:] = degree[5:].max()
    degree = np.delete(degree, [6, 7, 8, 9])
    hybrid = np.asarray(_one_hot(str(atom.GetHybridization()), hybrid_choices[:-2]), dtype=np.float32)
    hydrogen = np.asarray(_one_hot(atom.GetTotalNumHs(includeNeighbors=True), hydrogen_choices[:-1]),
                          dtype=np.float32)
    hydrogen[3:] = hydrogen[3:].max()
    hydrogen = np.delete(hydrogen, [4, 5])
    valence = np.asarray(_one_hot(atom.GetTotalValence(), valence_choices[:-1]), dtype=np.float32)
    valence[5:] = valence[5:].max()
    valence = np.delete(valence, [6, 7, 8, 9, 10, 11])
    chirality = [float(atom.HasProp('Chirality') and atom.GetProp('Chirality') == 'Tet_CW'),
                 float(atom.HasProp('Chirality') and atom.GetProp('Chirality') == 'Tet_CCW')]
    rings = [float(atom.IsInRingSize(s)) for s in range(3, 9)]
    tail = [float(atom.GetIdx() in donors), float(atom.GetIdx() in acceptors), *chirality, *rings,
            float(atom.GetIsAromatic()), float(atom.IsInRing())]
    result = np.concatenate([z, charge, degree, hybrid, hydrogen, valence,
                             np.asarray(tail, dtype=np.float32)])
    if result.size != 155:
        raise ValueError(f'Expected 155 atom features, got {result.size}')
    return result


def _bond_attr(bond):
    bt = str(bond.GetBondType())
    bond_type = [float(bt == x) for x in ['SINGLE', 'DOUBLE', 'TRIPLE', 'AROMATIC']]
    stereo = [float(bond.HasProp('Stereochemistry') and bond.GetProp('Stereochemistry') == x)
              for x in ['Bond_Cis', 'Bond_Trans']]
    return np.asarray(bond_type + stereo + [float(bond.IsInRing()), float(bond.GetIsConjugated())],
                      dtype=np.float32)


def molecule_graph(smiles):
    mol = Chem.MolFromSmiles(smiles.replace('~', '-'))
    if mol is None:
        raise ValueError(f'Invalid reaction molecule: {smiles}')
    _potential_stereo(mol)
    mol = Chem.RemoveHs(mol)
    donors, acceptors = _donor_acceptor_atoms(mol)
    src, dst, edges = [], [], []
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        feat = _bond_attr(bond)
        src.extend([a, b]); dst.extend([b, a]); edges.extend([feat, feat])
    g = dgl.graph((src, dst), num_nodes=mol.GetNumAtoms())
    g.ndata['attr'] = torch.tensor(np.stack([_atom_attr(a, donors, acceptors)
                                             for a in mol.GetAtoms()]), dtype=torch.float32)
    g.edata['edge_attr'] = (torch.tensor(np.stack(edges), dtype=torch.float32)
                            if edges else torch.zeros((0, 8), dtype=torch.float32))
    return g


def reaction_graph_data(data, source):
    import pandas as pd
    split = pd.read_csv(source / 'data/random_split_0.tsv', sep='\t', index_col=0)
    rxn_by_index = split.rxn.to_dict()
    rxns = [rxn_by_index[int(i)] for i in data['original_index']]
    mol_to_id, smiles_all, reactants, products = {}, [], [], []
    for rxn in rxns:
        left, right = rxn.split('>>', 1)
        row = []
        for smi in [x for x in left.split('.') if x] + [x for x in right.split('.') if x]:
            mol = Chem.MolFromSmiles(smi.replace('~', '-'))
            if mol is None:
                raise ValueError(f'Invalid reaction molecule: {smi}')
            key = Chem.MolToSmiles(mol, isomericSmiles=True)
            if key not in mol_to_id:
                mol_to_id[key] = len(smiles_all); smiles_all.append(key)
            row.append(mol_to_id[key])
        reactants.append(row[:-1]); products.append(row[-1])
    incidence = np.zeros((len(rxns), len(smiles_all)), dtype=np.float32)
    for i, row in enumerate(reactants):
        np.add.at(incidence[i], row, 1.)
    graphs = [molecule_graph(s) for s in smiles_all]
    return graphs, incidence, np.asarray(products, dtype=np.int64), rxns


_FEATURE_FACTORY = None


def _ensure_feature_factory():
    global _FEATURE_FACTORY
    if _FEATURE_FACTORY is None:
        from rdkit import RDConfig
        from rdkit.Chem import ChemicalFeatures
        _FEATURE_FACTORY = ChemicalFeatures.BuildFeatureFactory(
            os.path.join(RDConfig.RDDataDir, 'BaseFeatures.fdef'))
    return _FEATURE_FACTORY


# Initialize lazily so callers may import this module before RDKit paths are
# available in a spawned process.
class HanGIN(nn.Module):
    def __init__(self, node_dim=155, edge_dim=8, depth=3, hidden=300,
                 readout_dim=1024, dropout=.1):
        super().__init__()
        self.project_node = nn.Sequential(nn.Linear(node_dim, hidden), nn.ReLU())
        self.project_edge = nn.Linear(edge_dim, hidden)
        self.layers = nn.ModuleList([
            GINEConv(nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                   nn.Linear(hidden, hidden)))
            for _ in range(depth)])
        self.dropout = nn.Dropout(dropout)
        self.pool = AvgPooling()
        self.readout = nn.Sequential(nn.Linear(hidden, readout_dim), nn.PReLU())

    def forward(self, graph):
        h = self.project_node(graph.ndata['attr'])
        edge = self.project_edge(graph.edata['edge_attr'])
        for i, conv in enumerate(self.layers):
            h = conv(graph, h, edge)
            if i < len(self.layers) - 1:
                h = torch.relu(h)
            h = self.dropout(h)
        return self.readout(self.pool(graph, h))


class HanReactionGIN(nn.Module):
    def __init__(self, n_molecules):
        super().__init__()
        self.gin = HanGIN()
        self.head = nn.Sequential(nn.Linear(2048, 512), nn.PReLU(), nn.Dropout(.1),
                                  nn.Linear(512, 512), nn.PReLU(), nn.Dropout(.1),
                                  nn.Linear(512, 2))

    def forward(self, graph, incidence, product_ids, rows):
        mol = self.gin(graph)
        reactants = incidence[rows] @ mol
        products = mol[product_ids[rows]]
        out = self.head(torch.cat([reactants, products], dim=1))
        return out[:, 0], out[:, 1]


def _set_dropout_train(model):
    model.eval()
    for layer in model.modules():
        if isinstance(layer, nn.Dropout):
            layer.train()


def mc_predict(model, graph, incidence, product_ids, rows, passes=30):
    _set_dropout_train(model)
    with torch.no_grad():
        values = [model(graph, incidence, product_ids, rows)[0].detach().cpu().numpy()
                  for _ in range(passes)]
    model.eval()
    return np.mean(values, axis=0)
