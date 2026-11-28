"""Client-side role normalization and residual query against a frozen public catalogue."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from catalog_service import PublicPredictor


ROOT = Path(__file__).resolve().parents[6]
ROLE_TOOL = ROOT / 'reaction-center-platform/experiments/family_conditioned_parent_validation'
sys.path.insert(0, str(ROLE_TOOL))
from role_alignment import apply, parse_molecule, prepare, structure_key


def component_catalogue(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as source:
        lookup = {}
        for row in csv.DictReader(source):
            key = structure_key(parse_molecule(row['molecule_smiles']))
            identifier = row['component_id']
            if key in lookup and lookup[key] != identifier:
                raise ValueError('A public structure has conflicting component IDs.')
            lookup[key] = identifier
    return lookup


class ClientPreprocessor:
    def __init__(self, package, components, predictor, keys, public_targets, mapper=None):
        self.package = package
        self.components = components
        self.predictor = predictor
        self.public_targets = public_targets
        self.leaves = {tuple(key): i for i, key in enumerate(keys)}
        if len(self.leaves) != len(keys):
            raise ValueError('Repeated public group key.')
        self.width = len(keys) + 1
        self.mapper = mapper

    def roles(self, reaction):
        return apply(prepare(reaction, self.mapper), self.package, verify_parent=False)

    def encode(self, roles, ligand, reagent, solvent):
        if roles['status'] != 'aligned':
            return dict(status='role_review', reason=roles['reason'])
        a, b = (self.components.get(roles[side]['canonical_smiles']) for side in ('A', 'B'))
        if a is None or b is None:
            return dict(status='outside_catalogue', reason='unknown_substrate')
        pair = f'{a}|{b}'
        categories = (a, b, pair, ligand, reagent, solvent)
        if categories not in self.predictor.values:
            return dict(status='outside_catalogue', reason='unknown_public_combination')
        if self.public_targets.get(pair) != roles['target_smiles']:
            return dict(status='outside_catalogue', reason='target_not_in_public_catalogue')
        return dict(status='encoded', categories=categories, prediction=self.predictor.values[categories],
                    leaf=self.leaves.get((pair, solvent), self.width - 1))

    def query(self, observations, radius):
        """Return one count and one bounded residual contribution per encoded row."""
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError('Public residual clipping radius must be positive.')
        leaves, residuals = [], []
        for item, yield_fraction in observations:
            if item['status'] != 'encoded':
                continue
            if not np.isfinite(yield_fraction) or not 0 <= yield_fraction <= 1:
                continue
            leaves.append(item['leaf'])
            residuals.append(np.clip((yield_fraction - item['prediction']) / radius, -1, 1))
        counts = np.bincount(leaves, minlength=self.width)
        sums = np.bincount(leaves, weights=residuals, minlength=self.width)
        return np.concatenate((counts, sums)).astype(float)


def main():
    from collections import Counter
    from role_alignment import AtomMapperService

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='Local CSV with reaction or mapped_reaction, ligand, reagent, solvent, yield_pct')
    parser.add_argument('--role-package', type=Path, required=True)
    parser.add_argument('--components', type=Path, required=True)
    parser.add_argument('--catalogue', type=Path, required=True)
    parser.add_argument('--public-evaluation', type=Path, required=True, help='Public NPZ with group keys')
    parser.add_argument('--radius', type=float, required=True)
    parser.add_argument('--sigma', type=float, required=True, help='Public Chapter 5 noise multiplier')
    parser.add_argument('--out', type=Path, required=True, help='Protected vector in NPY format')
    parser.add_argument('--base', choices=('RF', 'graph', 'graph_RF'), default='graph_RF')
    args = parser.parse_args()
    if not np.isfinite(args.sigma) or args.sigma <= 0:
        parser.error('--sigma must be positive')
    package = json.loads(args.role_package.read_text(encoding='utf-8'))
    with np.load(args.public_evaluation) as evaluation:
        keys = evaluation['keys']
    client = ClientPreprocessor(package, component_catalogue(args.components),
                                PublicPredictor(args.catalogue, args.base), keys, package['public_targets'],
                                mapper=AtomMapperService())
    statuses = Counter()
    observations = []
    with args.input.open(encoding='utf-8-sig', newline='') as source:
        for row in csv.DictReader(source):
            reaction = row.get('mapped_reaction') or row.get('reaction') or ''
            result = client.encode(client.roles(reaction), *(row[k].strip() for k in ('ligand', 'reagent', 'solvent')))
            try:
                value = float(row['yield_pct']) / 100
            except ValueError:
                value = float('nan')
            statuses[result['status'] if 0 <= value <= 1 else 'invalid_yield'] += 1
            observations.append((result, value))
    vector = client.query(observations, args.radius)
    vector += np.random.default_rng().normal(scale=args.sigma * np.sqrt(2), size=len(vector))
    with args.out.open('wb') as target:
        np.save(target, vector, allow_pickle=False)
    print('本地处理统计', dict(statuses))


if __name__ == '__main__':
    main()
