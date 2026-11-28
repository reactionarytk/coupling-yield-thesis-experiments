"""Compare Suzuki role outputs with the saved Chapter 3 Perera atom indices."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from role_alignment import apply, prepare


def verify(catalog, package):
    counts = dict(pairs=0, assigned=0, agreed_with_saved_role_maps=0,
                  agreed_with_saved_local_indices=0, parent_feature_ready=0)
    roles = {"A": "Organoboron_C", "B": "Electrophile_C"}
    with catalog.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            counts["pairs"] += 1
            prepared = prepare(row["mapped_reaction"])
            result = apply(prepared, package, verify_parent=False)
            if result["status"] != "aligned":
                continue
            counts["assigned"] += 1
            counts["agreed_with_saved_role_maps"] += all(
                result[side]["map"] == int(row[f"{role}_mapnum"]) for side, role in roles.items()
            )
            counts["agreed_with_saved_local_indices"] += all(
                result[side]["source_center_index_0b"] == int(row[f"{role}_center_index_0b"])
                for side, role in roles.items()
            )
            counts["parent_feature_ready"] += apply(prepared, package).get("feature_ready", False)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path, help="Saved template_role_reaction_map.csv")
    parser.add_argument("benchmark", type=Path, help="Saved suzuki_role_first.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    benchmark = json.loads(args.benchmark.read_text(encoding="utf-8"))
    counts = verify(args.catalog, benchmark["protocols"]["historic_scaffold"]["package"])
    output = json.dumps(counts, indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
