# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

from rdkit import Chem


HERE = Path(__file__).resolve().parent
PLATFORM_ROOT = HERE.parents[1]
WORKSPACE_ROOT = PLATFORM_ROOT.parent
BACKEND_ROOT = PLATFORM_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.schemas.reaction import ReactionCenterExtractRequest  # noqa: E402
from app.services.auto_center_extractor import extract_reaction_center  # noqa: E402
from app.services.rdchiral_template_extractor import (  # noqa: E402
    extract_single_rdchiral_template,
    load_rdchiral_extractor,
)


DEFAULT_INPUT = WORKSPACE_ROOT / "data" / "suzuki1.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch-map data/suzuki1.csv and freeze per-reaction RDChiral source evidence."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-records", type=int, default=0, help="0 means all structurally unique reactions.")
    parser.add_argument("--rebuild-cache", action="store_true")
    return parser.parse_args()


def canonical_component(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles.strip()
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def canonical_reaction(reaction: str) -> str:
    text = str(reaction or "").strip()
    if ">>" not in text:
        return text
    left, right = text.split(">>", 1)
    reactants = sorted(canonical_component(part) for part in left.split(".") if part.strip())
    products = sorted(canonical_component(part) for part in right.split(".") if part.strip())
    return ".".join(reactants) + ">>" + ".".join(products)


def load_unique_rows(path: Path, max_records: int = 0) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        raw_rows = list(csv.DictReader(handle))
    if not raw_rows:
        raise ValueError(f"No rows found in {path}")
    required = {"Reaction", "Reactant1", "Reactant2", "Product1", "Yield (numerical)"}
    missing = required - set(raw_rows[0])
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    unique: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    duplicate_rows: list[dict[str, Any]] = []
    for source_index, raw in enumerate(raw_rows, start=1):
        reaction = str(raw.get("Reaction") or "").strip()
        key = canonical_reaction(reaction)
        if key in seen:
            duplicate_rows.append(
                {
                    "source_index": source_index,
                    "duplicate_of_source_index": seen[key],
                    "canonical_reaction": key,
                }
            )
            continue
        seen[key] = source_index
        unique.append(
            {
                "index": source_index,
                "reaction": reaction,
                "canonical_reaction": key,
                "source_row": raw,
            }
        )
    selected = unique[:max_records] if max_records > 0 else unique
    accounting = {
        "input_path": str(path.resolve()),
        "raw_rows": len(raw_rows),
        "unique_canonical_reactions": len(unique),
        "duplicate_structure_rows": len(duplicate_rows),
        "selected_unique_reactions": len(selected),
        "truncated": len(selected) < len(unique),
        "duplicate_examples": duplicate_rows[:20],
    }
    return selected, accounting


def load_cache(path: Path) -> dict[str, dict[str, Any]]:
    cached: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return cached
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = str(row.get("canonical_reaction") or "")
            if key:
                cached[key] = row
    return cached


def compact_mapping_diagnostics(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        key: payload.get(key)
        for key in ("H_number", "confidence", "confident", "template", "error")
        if payload.get(key) is not None
    }


def map_batch_resilient(mapper: Any, batch: list[dict[str, Any]]) -> list[Any]:
    """Map a batch, recursively isolating the source row that breaks LocalMapper."""
    if not batch:
        return []
    try:
        payload = mapper.get_atom_map(
            [item["reaction"] for item in batch],
            return_dict=True,
        )
        if not isinstance(payload, list) or len(payload) != len(batch):
            raise RuntimeError(
                f"LocalMapper returned {len(payload) if isinstance(payload, list) else type(payload).__name__} "
                f"for a batch of {len(batch)}"
            )
        return payload
    except Exception as exc:
        if len(batch) == 1:
            return [{"error": str(exc)}]
        midpoint = len(batch) // 2
        return [
            *map_batch_resilient(mapper, batch[:midpoint]),
            *map_batch_resilient(mapper, batch[midpoint:]),
        ]


def response_record(item: dict[str, Any], mapped_payload: Any, extractor: Any) -> dict[str, Any]:
    base = {
        "index": int(item["index"]),
        "reaction": item["reaction"],
        "canonical_reaction": item["canonical_reaction"],
        "source_row": item["source_row"],
        "mapped_reaction": None,
        "status": "failed",
        "reason": "",
        "exact_edit_signature": "",
        "atom_class_signature": "",
        "generic_edit_signature": "",
        "event_types": {},
        "diagnostics": {"mapping": {}},
    }
    if not isinstance(mapped_payload, dict):
        base["reason"] = "localmapper_unexpected_payload"
        return base
    mapped = str(mapped_payload.get("mapped_rxn") or "").strip()
    base["diagnostics"]["mapping"] = compact_mapping_diagnostics(mapped_payload)
    if not mapped:
        detail = str(mapped_payload.get("error") or "empty_result")
        base["reason"] = f"localmapper_failed:{detail}"
        return base
    base["mapped_reaction"] = mapped
    response = extract_reaction_center(
        ReactionCenterExtractRequest(
            reaction=item["reaction"],
            mapped_reaction=mapped,
            run_mapping=False,
            radius=1,
        )
    )
    base["diagnostics"]["mapping_status"] = response.mapping_status
    base["diagnostics"]["extraction_status"] = response.extraction_status
    summary = response.center_summary or {}
    base["exact_edit_signature"] = str(summary.get("exact_edit_signature") or "")
    base["atom_class_signature"] = str(summary.get("atom_class_signature") or "")
    base["generic_edit_signature"] = str(summary.get("generic_edit_signature") or "")
    base["event_types"] = dict(summary.get("event_types") or {})
    base["diagnostics"]["center_summary"] = summary
    if response.extraction_status != "succeeded" or not response.events:
        base["reason"] = str(
            (response.diagnostics or {}).get("error")
            or (response.diagnostics or {}).get("extraction_error")
            or response.extraction_status
        )
        return base
    try:
        rdchiral = extract_single_rdchiral_template(
            mapped,
            extractor,
            reaction_id=str(item["index"]),
        )
    except Exception as exc:
        base["reason"] = f"rdchiral_extraction_failed:{exc}"
        return base
    base["diagnostics"]["rdchiral"] = rdchiral
    base["status"] = "succeeded"
    return base


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.output_dir / "source_cache.jsonl"
    if args.rebuild_cache and cache_path.exists():
        cache_path.unlink()
    items, accounting = load_unique_rows(args.input, args.max_records)
    cached = load_cache(cache_path)

    extractor, load_error = load_rdchiral_extractor()
    if extractor is None:
        raise RuntimeError(load_error or "RDChiral is unavailable")
    import localmapper

    mapper = localmapper.localmapper()
    pending = [
        item
        for item in items
        if item["canonical_reaction"] not in cached
        or cached[item["canonical_reaction"]].get("status") != "succeeded"
    ]
    started = time.perf_counter()
    with cache_path.open("a", encoding="utf-8") as cache_handle:
        for offset in range(0, len(pending), max(1, args.batch_size)):
            batch = pending[offset : offset + max(1, args.batch_size)]
            mapped_rows = map_batch_resilient(mapper, batch)
            for item, mapped in zip(batch, mapped_rows):
                record = response_record(item, mapped, extractor)
                cache_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                cache_handle.flush()
                cached[item["canonical_reaction"]] = record
            completed = min(offset + len(batch), len(pending))
            elapsed = time.perf_counter() - started
            print(
                f"mapped/extracted new={completed}/{len(pending)} "
                f"total_cached={len(cached)}/{len(items)} elapsed={elapsed:.1f}s",
                flush=True,
            )

    records = [cached[item["canonical_reaction"]] for item in items if item["canonical_reaction"] in cached]
    successful = [row for row in records if row.get("status") == "succeeded"]
    report = {
        "total_input": len(items),
        "analyzed_count": len(successful),
        "failed_count": len(records) - len(successful),
        "status": "succeeded" if len(successful) == len(records) else "succeeded_with_failures",
        "family": "Suzuki",
        "source_metadata": {
            **accounting,
            "input_filename": args.input.name,
            "mapping_backend": "LocalMapper-202403-batch",
            "rdchiral_exact_template_extraction": True,
            "structure_weighting": "one vote per canonical reaction equation",
        },
        "records": records,
        "failures": [row for row in records if row.get("status") != "succeeded"],
    }
    output_path = args.output_dir / "source_extraction_evidence.json"
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"wrote={output_path} succeeded={len(successful)} failed={len(records)-len(successful)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
