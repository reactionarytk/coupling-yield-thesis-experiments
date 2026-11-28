from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prototype_alignment import assign_endpoint_pair, fit_prototypes
from role_alignment import apply, fit, prepare
from semantic_adapter import reference_roles
from common import split_reaction


SUZUKI = [
    "[CH3:10]Br.[CH3:1]B(O)O>>[CH3:10][CH3:1]",
    "[CH3:3]B(O)O.[CH3:9]Cl>>[CH3:3][CH3:9]",
    "[CH3:4]I.[CH3:7]B(O)O>>[CH3:4][CH3:7]",
]


class RoleFirstTests(unittest.TestCase):
    def test_dative_bond_is_not_a_reaction_separator(self):
        self.assertEqual(split_reaction("N->[Pd].CC>O>CN"), ("N->[Pd].CC", "O", "CN"))

    def test_fitting_is_invariant_to_pair_and_record_order(self):
        rows = [{**prepare(reaction), "support_count": 1} for reaction in SUZUKI]
        reversed_rows = [{**row, "endpoints": row["endpoints"][::-1]} for row in rows[::-1]]
        original = fit_prototypes(rows)
        reversed_model = fit_prototypes(reversed_rows)
        self.assertEqual(original["prototype_probabilities"], reversed_model["prototype_probabilities"])
        self.assertEqual(original["training_objective"], reversed_model["training_objective"])
        tokens = [token for prototype in original["prototype_probabilities"] for token in prototype]
        self.assertFalse(any(token.startswith(("MAP=", "COMPONENT=")) for token in tokens))

    def test_symmetric_pair_is_rejected(self):
        identical = [{"token": "C"}, {"token": "C"}]
        model = fit_prototypes([{"endpoints": identical, "support_count": 1}])
        self.assertEqual(assign_endpoint_pair(identical, model), (None, 0.0, "role_margin_low"))
        self.assertEqual(model["training_objective"], 1.0)

    def test_selected_prototypes_are_updated_from_training_pairs(self):
        rows = [{**prepare(reaction), "support_count": weight}
                for reaction, weight in zip(SUZUKI, (10, 2, 1))]
        model = fit_prototypes(rows, initialization="max_distance")
        probabilities = model["prototype_probabilities"]
        self.assertAlmostEqual(max(p.get("LOST=Cl:SINGLE", 0.0) for p in probabilities), 2 / 13)

    def test_semantic_order_is_applied_without_changing_prototypes(self):
        rows = list(map(prepare, SUZUKI))
        neutral = fit(rows)
        named = json.loads(json.dumps(fit(rows, family="Suzuki")))
        self.assertEqual(neutral["model"], named["model"])
        for reaction, row in zip(SUZUKI, rows):
            result = apply(row, named)
            self.assertEqual(result["role_labels"], ["boryl", "leaving"])
            self.assertTrue(result["feature_ready"])
            self.assertEqual(tuple(result[role]["map"] for role in ("A", "B")), reference_roles(reaction, "Suzuki"))

    def test_same_family_parent_is_derived_after_role_training(self):
        rows = list(map(prepare, SUZUKI))
        isolated_edit = prepare("[CH3:110]Br.[CH3:11]B(O)O>>[CH3:110][CH3:11]")
        isolated_edit["formed_bond"] = "DOUBLE"
        package = fit([*rows, isolated_edit], family="Suzuki")
        self.assertEqual(package["training_unique_edits"], 4)
        self.assertEqual(package["model"]["training_weight"], 4)
        self.assertEqual(package["template_training_edits"], 3)


if __name__ == "__main__":
    unittest.main()
