from __future__ import annotations

import sys
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from common import (  # noqa: E402
    align_endpoint_pair,
    fit_role_model,
    grouped_split,
    technical_profile,
)


def endpoint(atom_map: int, lost: str | None, context: str | None = None) -> dict:
    return {
        "map": atom_map,
        "token": "c",
        "lost_neighbors": [{"element": lost, "bond": "SINGLE"}] if lost else [],
        "context": {"map": atom_map + 100, "token": context, "bond": "DOUBLE"} if context else None,
    }


class GenericFamilyConditionedTests(unittest.TestCase):
    def test_unordered_role_alignment_does_not_use_map_order(self) -> None:
        rows = [
            {"support_count": 10, "endpoints": [endpoint(99, "B"), endpoint(1, "Br")]},
            {"support_count": 8, "endpoints": [endpoint(2, "Cl"), endpoint(100, "B")]},
            {"support_count": 6, "endpoints": [endpoint(50, "B"), endpoint(3, "I")]},
        ]
        model, aligned = fit_role_model(rows)
        role0_lost = [row["endpoints"][0]["lost_neighbors"][0]["element"] for row in aligned]
        role1_lost = [row["endpoints"][1]["lost_neighbors"][0]["element"] for row in aligned]
        self.assertTrue(set(role0_lost) == {"B"} or set(role1_lost) == {"B"})
        self.assertFalse(model["family_chemistry_rules_used"])
        ordered, _margin, _ambiguous = align_endpoint_pair(
            [endpoint(700, "Cl"), endpoint(4, "B")], model
        )
        expected_role0_lost = role0_lost[0]
        self.assertEqual(ordered[0]["lost_neighbors"][0]["element"], expected_role0_lost)
        self.assertEqual(ordered[0]["map"], 4 if expected_role0_lost == "B" else 700)

    def test_heck_like_role_alignment_is_learned_from_context(self) -> None:
        rows = [
            {"support_count": 9, "endpoints": [endpoint(1, "Br"), endpoint(9, None, "C")]},
            {"support_count": 7, "endpoints": [endpoint(20, None, "C"), endpoint(2, "I")]},
        ]
        model, aligned = fit_role_model(rows)
        patterns = [
            (
                bool(row["endpoints"][0]["lost_neighbors"]),
                bool(row["endpoints"][1]["lost_neighbors"]),
            )
            for row in aligned
        ]
        self.assertEqual(len(set(patterns)), 1)
        self.assertNotEqual(patterns[0][0], patterns[0][1])

    def test_technical_profile_uses_generic_graph_differences(self) -> None:
        record = {
            "index": 1,
            "mapped_reaction": "[CH3:1]Br.[CH3:2]B(O)O>>[CH3:1][CH3:2]",
            "reaction": "CBr.CB(O)O>>CC",
        }
        profile = technical_profile(record)
        self.assertTrue(profile["parse_ok"], profile["reason"])
        self.assertTrue(profile["single_form"], profile["reason"])
        self.assertEqual(profile["formed_pairs"], [[1, 2]])
        lost_sets = [
            {item["element"] for item in endpoint_row["lost_neighbors"]}
            for endpoint_row in profile["canonical_endpoints"]
        ]
        self.assertIn({"Br"}, lost_sets)
        self.assertIn({"B"}, lost_sets)

    def test_grouped_split_has_zero_primary_scaffold_overlap(self) -> None:
        records = [{"index": index} for index in range(12)]
        profiles = {
            index: {
                "canonical_role0_scaffold_key": f"group:{index // 2}",
                "single_form": True,
            }
            for index in range(12)
        }
        train, test, train_groups, test_groups = grouped_split(records, profiles, 0.25, 7)
        self.assertFalse(train & test)
        self.assertFalse(train_groups & test_groups)
        self.assertEqual(train | test, set(range(12)))


if __name__ == "__main__":
    unittest.main()
