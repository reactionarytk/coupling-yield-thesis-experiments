"""Group-disjoint development, calibration and test plans shared by all branches."""

import argparse
import numpy as np
from sklearn.model_selection import GroupKFold
from rdkit import RDLogger

from phase2_inputs import PROTOCOLS, folds, inputs
from quantum_features import get_roles


def fold_plan(rows, protocol):
    for fold, outer_train, test, group in folds(rows, protocol):
        a, b = next(GroupKFold(5).split(outer_train, groups=group[outer_train]))
        develop, calibration = outer_train[a], outer_train[b]
        assert set(group[develop]).isdisjoint(group[calibration])
        assert set(group[np.r_[develop, calibration]]).isdisjoint(group[test])
        bank = []
        for k, (a, b) in enumerate(GroupKFold(4).split(develop, groups=group[develop]), 1):
            fit, validation = develop[a], develop[b]
            assert set(group[fit]).isdisjoint(group[validation])
            bank.append((f"bank{k}", fit, validation))
        assert np.array_equal(np.sort(np.concatenate([v for _, _, v in bank])), np.sort(develop))
        yield fold, develop, calibration, test, group, bank


def plans(rows, protocol):
    for fold, develop, cal, test, group, bank in fold_plan(rows, protocol):
        yield fold, group, bank + [("evaluate", develop, np.r_[cal, test])]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", choices=PROTOCOLS)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    rows = inputs()
    for fold, _, tasks in plans(rows, args.protocol):
        for tag, train, test in tasks:
            get_roles(rows, args.protocol, fold, train, test, tag)
        print(args.protocol, fold, "fusion roles", flush=True)
