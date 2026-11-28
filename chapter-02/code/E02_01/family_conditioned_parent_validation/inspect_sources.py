from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
PLATFORM_ROOT = HERE.parents[1]
ADDON_ROOT = PLATFORM_ROOT / "parent-template-distillation-addon"
sys.path.insert(0, str(ADDON_ROOT))

from parent_distiller.rdchiral_group_distiller import (  # noqa: E402
    analyze_rdchiral_smarts_group,
    build_weighted_rdchiral_groups,
)


SOURCES = {
    "Heck": ADDON_ROOT
    / "workspace/distillations/rdchiral__RDChiral_Group_Weighted_20260803_094048_b2085e/source_extraction_evidence.json",
    "Suzuki": PLATFORM_ROOT
    / "experiments/suzuki_parent_validation/results/source_extraction_evidence.json",
}


def main() -> None:
    for family, path in SOURCES.items():
        report = json.loads(path.read_text(encoding="utf-8"))
        records = [
            row
            for row in report.get("records", [])
            if row.get("status") == "succeeded"
            and row.get("mapped_reaction")
            and row.get("diagnostics", {}).get("rdchiral", {}).get("forward_smarts")
        ]
        groups = build_weighted_rdchiral_groups(records)
        analyzed = []
        rejected = []
        for group in groups:
            try:
                analyzed.append(analyze_rdchiral_smarts_group(group))
            except Exception as exc:
                rejected.append((group, str(exc)))
        signatures = Counter()
        exact = Counter()
        for row in analyzed:
            signatures[str(row["generic_edit_signature"])] += int(row["support_count"])
            exact[str(row["exact_edit_signature"])] += int(row["support_count"])
        print(f"\n{family}")
        print(
            json.dumps(
                {
                    "records": len(records),
                    "groups": len(groups),
                    "parsed_groups": len(analyzed),
                    "parsed_weight": sum(int(row["support_count"]) for row in analyzed),
                    "rejected_groups": len(rejected),
                    "rejected_weight": sum(int(row[0]["support_count"]) for row in rejected),
                    "generic_signatures": signatures.most_common(12),
                    "exact_signatures": exact.most_common(12),
                },
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
