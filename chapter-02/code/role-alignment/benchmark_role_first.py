"""Run the role-first workflow on untouched outer splits and save aggregate results."""

from __future__ import annotations

import argparse
import csv
import hashlib
from itertools import product
from pathlib import Path
import random
import re

from rdkit import Chem, RDLogger

from common import (HERE, SOURCE_PATHS, build_technical_profiles, dump_json, grouped_split,
                    clear_atom_maps, induce as legacy_induce, load_json, load_records,
                    split_reaction, write_csv)
from parent_induction import derive_parent, discover, make_package, training_rows
from role_alignment import apply, prepare
from semantic_adapter import freeze_adapter, reference_roles
from template_validation import evaluate


SEEDS = {"Heck": 20260824, "Suzuki": 20260825}
MARGINS = (0.025, 0.05, 0.10)
MIN_SIDES = (0.20, 0.25, 0.35)


def rows_from(records, family):
    output = {}
    for record in records:
        reaction = str(record["mapped_reaction"])
        row = prepare(reaction)
        output[int(record["index"])] = {
            **row, "mapped_reaction": reaction, "reference": reference_roles(reaction, family)
        }
    return output


def reaction_key(reaction):
    """Use map-free reactant and product structures for the external overlap check."""
    left, _, right = split_reaction(reaction)
    def side(text):
        mols = [Chem.MolFromSmiles(part) for part in text.split(".")]
        if any(mol is None for mol in mols):
            raise ValueError("invalid component in reaction key")
        return ".".join(sorted(Chem.MolToSmiles(clear_atom_maps(mol)) for mol in mols))
    return (side(left), side(right))


def external_evaluation(path, source_records, family, package):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        inputs = list(csv.DictReader(handle))
    if not inputs or not ({"mapped_reaction", "Reaction", "reaction"} & inputs[0].keys()):
        raise ValueError("external CSV needs a mapped_reaction, Reaction or reaction column")
    source_keys = set()
    for row in source_records:
        try:
            source_keys.add(reaction_key(row["mapped_reaction"]))
        except ValueError:
            continue
    samples, seen = [], set()
    overlaps = duplicates = failed_mapping = invalid = 0
    mapper = None
    for row in inputs:
        reaction = row.get("mapped_reaction") or row.get("Reaction") or row.get("reaction") or ""
        try:
            key = reaction_key(reaction)
        except ValueError:
            invalid += 1
            continue
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        if key in source_keys:
            overlaps += 1
            continue
        prepared = prepare(reaction)
        if prepared.get("reason") == "product_atom_mapping_required":
            if mapper is None:
                from app.services.atom_mapper import AtomMapperService
                mapper = AtomMapperService()
            prepared = prepare(reaction, mapper)
            failed_mapping += prepared["status"] != "prepared"
        mapped = prepared.get("mapped_reaction", reaction)
        samples.append({**prepared, "mapped_reaction": mapped, "reference": reference_roles(mapped, family)})
    return {"raw_rows": len(inputs), "invalid_rows": invalid, "source_exact_overlaps_excluded": overlaps,
            "duplicates_excluded": duplicates, "unmapped_inputs_not_prepared": failed_mapping,
            "metrics": evaluate(samples, package["model"], package["semantic_adapter"],
                                smarts=package["parent_smarts"])}


def fitted(rows, family, *, version="v2", feature_mode="base", **options):
    unique = training_rows(rows)
    model = discover(unique, version=version, feature_mode=feature_mode, **options)
    adapter = freeze_adapter(unique, model, family=family)
    return unique, model, adapter


def select_workflow(fit, val, family, version):
    unique, model, adapter = fitted(fit, family, version=version)
    assessments = []
    for margin, side in product(MARGINS, MIN_SIDES):
        configured = {**model, "ambiguity_margin_threshold": margin, "minimum_side_similarity": side}
        metrics = evaluate(val, configured, adapter)
        assessments.append((margin, side, metrics))
    # Independent labels tune the confidence gate only after fitting/naming the prototypes.
    margin, side, _ = max(
        assessments, key=lambda x: (x[2]["correct_role"] - x[2]["wrong_role"],
                                     -x[2]["wrong_role"], x[0], x[1])
    )
    model.update(ambiguity_margin_threshold=margin, minimum_side_similarity=side)
    derived = derive_parent(unique, model, adapter)
    candidates = []
    for name, candidate in derived["candidates"].items():
        metrics = evaluate(val, model, adapter, smarts=candidate["smarts"])
        candidates.append((name, candidate, metrics))
    best = max(candidates, key=lambda item: item[2]["strict"])
    lower = best[2]["strict_wilson_95_all"][0]
    selected = max(
        (item for item in candidates if item[2]["strict_wilson_95_all"][1] >= lower),
        key=lambda item: (item[1]["evidence_retention"], item[2]["strict"],
                          item[2]["template_role_correct"], -item[1]["broadness_risk"])
    )
    report = {"threshold_grid": [{"margin": a, "minimum_side_similarity": b, **m}
                                 for a, b, m in assessments],
              "candidate_scores": [{"name": name, "smarts": candidate["smarts"], **metrics}
                                   for name, candidate, metrics in candidates]}
    return selected[0], margin, side, report


def fit_frozen(train, inner_fit, inner_val, family, version):
    selected, margin, side, audit = select_workflow(inner_fit, inner_val, family, version)
    unique, model, adapter = fitted(train, family, version=version)
    model.update(ambiguity_margin_threshold=margin, minimum_side_similarity=side)
    # Keep the orientation learned on this fit set. The gate now follows the inner validation choice.
    return make_package(model, adapter, derive_parent(unique, model, adapter), selected, version=version), audit


def describe_model(model):
    starts = model.get("starts", ())
    return {"objective": model.get("training_objective"),
            "prototype_separation": model.get("prototype_separation"), "starts": len(starts),
            "prototype_similarity_min": min((s["similarity_to_selected_up_to_swap"] for s in starts), default=None),
            "prototype_similarity_mean": round(sum(s["similarity_to_selected_up_to_swap"] for s in starts) /
                                                len(starts), 8) if starts else None}


def output_signature(result, remap=None):
    if result["status"] != "aligned":
        return result["status"], result["reason"]
    maps = tuple(result[role]["map"] for role in ("A", "B"))
    if remap is not None:
        maps = tuple(remap[map_id] for map_id in maps)
    return result["status"], maps, result["feature_ready"]


def mapped_index_is_valid(prepared, result):
    if result["status"] != "aligned":
        return False
    for role in ("A", "B"):
        side = result[role]
        component = prepared["source_components"][side["source_component_index_0b"]]
        mol = Chem.MolFromSmiles(component)
        if mol.GetAtomWithIdx(side["source_center_index_0b"]).GetAtomMapNum() != side["map"]:
            return False
    return True


def robustness(samples, package, seed):
    counts = {"total": len(samples), "swapped_invariant": 0, "map_invariant": 0,
              "random_smiles_invariant": 0, "source_indices_ok": 0,
              "swapped_source_indices_ok": 0, "map_source_indices_ok": 0, "random_smiles_source_indices_ok": 0,
              "accepted": 0, "transformable": 0,
              "swapped_accepted": 0, "map_accepted": 0, "random_smiles_accepted": 0}
    rng = random.Random(seed)
    map_pattern = re.compile(r":([0-9]+)\]")
    parser = Chem.SmilesParserParams()
    parser.removeHs = False
    for i, row in enumerate(samples):
        reaction = row["mapped_reaction"]
        baseline = apply(row, package)
        signature = output_signature(baseline)
        counts["accepted"] += baseline["status"] == "aligned"
        counts["source_indices_ok"] += mapped_index_is_valid(row, baseline)
        try:
            left, agents, right = split_reaction(reaction)
        except ValueError:
            continue
        counts["transformable"] += 1
        swapped = prepare(f"{'.'.join(left.split('.')[::-1])}>{agents}>{right}")
        swapped_result = apply(swapped, package)
        counts["swapped_accepted"] += swapped_result["status"] == "aligned"
        counts["swapped_invariant"] += output_signature(swapped_result) == signature
        indices_ok = mapped_index_is_valid(swapped, swapped_result)
        if baseline["status"] == swapped_result["status"] == "aligned":
            indices_ok &= all(
                swapped_result[role]["source_component_index_0b"] ==
                len(left.split(".")) - 1 - baseline[role]["source_component_index_0b"]
                for role in ("A", "B")
            )
        counts["swapped_source_indices_ok"] += indices_ok
        maps = sorted({int(value) for value in map_pattern.findall(reaction)})
        new_maps = [value + max(maps) for value in maps] if maps else []
        rng.shuffle(new_maps)
        forward, inverse = dict(zip(maps, new_maps)), dict(zip(new_maps, maps))
        renamed = prepare(map_pattern.sub(lambda m: f":{forward[int(m[1])]}]", reaction))
        renamed_result = apply(renamed, package)
        counts["map_accepted"] += renamed_result["status"] == "aligned"
        counts["map_invariant"] += output_signature(renamed_result, inverse) == signature
        counts["map_source_indices_ok"] += mapped_index_is_valid(renamed, renamed_result)

        def random_smiles(smiles, salt):
            mol = Chem.MolFromSmiles(smiles, parser)
            return (Chem.MolToRandomSmilesVect(mol, 1, randomSeed=seed + i * 100 + salt)[0]
                    if mol is not None else smiles)

        varied_left = ".".join(random_smiles(s, j) for j, s in enumerate(left.split(".")))
        varied = prepare(f"{varied_left}>{agents}>{random_smiles(right, 99)}")
        varied_result = apply(varied, package)
        counts["random_smiles_accepted"] += varied_result["status"] == "aligned"
        counts["random_smiles_invariant"] += output_signature(varied_result) == signature
        counts["random_smiles_source_indices_ok"] += mapped_index_is_valid(varied, varied_result)
    return counts


def benchmark(family, report_path, output, external=None, only_scaffold=False):
    if report_path is None:
        _, records = load_records(family)
        source = SOURCE_PATHS[family]
    else:
        source = report_path
        report = load_json(source)
        records = [row for row in report["records"] if row.get("status") == "succeeded" and
                   row.get("mapped_reaction") and row.get("diagnostics", {}).get("rdchiral", {}).get("forward_smarts")]
    parsed = rows_from(records, family)
    profiles = {row["index"]: row for row in build_technical_profiles(records)}
    for profile in profiles.values():
        ends = profile["canonical_endpoints"]
        profile["unordered_scaffold"] = min((e["scaffold_key"] for e in ends), default=None)

    print(f"{family}: loaded {len(records)} technical records", flush=True)
    seed = SEEDS[family]
    historic_train, historic_test, _, _ = grouped_split(records, profiles, 0.20, seed)
    saved = HERE / "results" / family.lower() / "split_assignments.csv"
    if saved.is_file():
        with saved.open(encoding="utf-8-sig", newline="") as f:
            frozen = {int(r["index"]): r["split"] for r in csv.DictReader(f)}
        assert historic_test == {i for i, split in frozen.items() if split == "test"}
        assert historic_train == {i for i, split in frozen.items() if split == "train"}

    def choose_rows(indices):
        return [parsed[int(row["index"])] for row in records if int(row["index"]) in indices]

    protocols = {}
    for split_kind in ("historic_scaffold", "neutral_scaffold", "random"):
        if only_scaffold and split_kind != "historic_scaffold":
            continue
        field = "unordered_scaffold" if split_kind == "neutral_scaffold" else "canonical_role0_scaffold_key"
        overlap = None
        if split_kind != "random":
            train, test, left_groups, right_groups = grouped_split(records, profiles, 0.20, seed, scaffold_field=field)
            grouped = [r for r in records if r["index"] in train]
            inner_fit, inner_val, inner_left, inner_right = grouped_split(
                grouped, profiles, 0.20, seed + 1, scaffold_field=field)
            overlap = len(left_groups & right_groups)
            assert not (inner_left & inner_right)
        else:
            def split_random(indices, s):
                ordered = sorted(indices)
                random.Random(s).shuffle(ordered)
                n = round(len(ordered) * 0.20)
                return set(ordered[n:]), set(ordered[:n])

            train, test = split_random(parsed, seed)
            inner_fit, inner_val = split_random(train, seed + 1)
        assert not (train & test or inner_fit & inner_val) and inner_fit | inner_val == train
        training, inner_training, validation, testing = map(choose_rows, (train, inner_fit, inner_val, test))
        package, tuning = fit_frozen(training, inner_training, validation, family, "v2")
        model, adapter = package["model"], package["semantic_adapter"]
        metrics = evaluate(testing, model, adapter, smarts=package["parent_smarts"])
        print(f"{family} {split_kind}: {metrics['strict']}/{metrics['total']}, "
              f"role {metrics['correct_role']}/{metrics['assigned_with_reference']}, "
              f"{package['candidate']}", flush=True)
        digest = lambda ids: hashlib.sha256(",".join(map(str, sorted(ids))).encode("ascii")).hexdigest()
        evidence = {"train": len(train), "test": len(test), "inner_fit": len(inner_fit),
                    "inner_validation": len(inner_val), "outer_test_index_digest": digest(test),
                    "group_key_overlap": overlap, "package": package, "metrics": metrics, "selection": tuning}
        if split_kind == "historic_scaffold":
            v1, v1_tuning = fit_frozen(training, inner_training, validation, family, "v1")
            evidence["role_first_v1"] = {"metrics": evaluate(testing, v1["model"], v1["semantic_adapter"],
                                                   smarts=v1["parent_smarts"]), "package": v1, "selection": v1_tuning}
            legacy_records = [r for r in records if r["index"] in train]
            legacy = legacy_induce(legacy_records)
            unique = training_rows(training)
            legacy_model = {**legacy["role_model"], "feature_mode": "legacy", "minimum_side_similarity": 0.25}
            legacy_adapter = freeze_adapter(unique, legacy_model, family=family)
            if legacy_adapter["order"] == [1, 0]:
                # The historical SMARTS follows its original axes; keep an audit of any mismatch.
                legacy_smarts = None
            else:
                legacy_smarts = legacy["candidates"]["balanced"]["smarts"]
            evidence["legacy"] = {"metrics": evaluate(testing, legacy_model, legacy_adapter, smarts=legacy_smarts),
                                  "smarts": legacy_smarts, "chemical_axis_permutation": legacy_adapter["order"]}
            for name in ("input", "map"):
                evidence[f"{name}_order"] = evaluate(testing, model, adapter, order=name)
            unordered_parent = derive_parent(unique, model, adapter, order="input")["candidates"]["balanced"]["smarts"]
            evidence["unaligned_parent_balanced"] = evaluate(testing, model, adapter, smarts=unordered_parent, order="input")
            balanced = derive_parent(unique, model, adapter)["candidates"]["balanced"]["smarts"]
            evidence["role_first_balanced"] = evaluate(testing, model, adapter, smarts=balanced)
            evidence["robustness"] = robustness(testing, package, seed % 100_000)
            evidence["initialization"] = {}
            for strategy in ("canonical", "position", "random", "max_distance", "multi_start"):
                initial = discover(unique, initialization=strategy, seed=seed)
                initial.update(ambiguity_margin_threshold=model["ambiguity_margin_threshold"],
                               minimum_side_similarity=model["minimum_side_similarity"])
                try:
                    names = freeze_adapter(unique, initial, family=family)
                except ValueError as exc:
                    evidence["initialization"][strategy] = {"status": str(exc), **describe_model(initial)}
                    continue
                evidence["initialization"][strategy] = {**describe_model(initial),
                                                           **evaluate(testing, initial, names)}
            evidence["features"] = {}
            for feature_mode in ("center", "lost", "edit", "edit_keep", "rich"):
                trial = discover(unique, feature_mode=feature_mode)
                trial.update(ambiguity_margin_threshold=model["ambiguity_margin_threshold"],
                             minimum_side_similarity=model["minimum_side_similarity"])
                try:
                    names = freeze_adapter(unique, trial, family=family)
                except ValueError as exc:
                    evidence["features"][feature_mode] = {"status": str(exc), **describe_model(trial)}
                    continue
                evidence["features"][feature_mode] = {**describe_model(trial), **evaluate(testing, trial, names)}
            if external is not None:
                evidence["external"] = external_evaluation(external, records, family, package)
        protocols[split_kind] = evidence
        result = {"family": family, "source_digest": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "technical_records": len(records), "protocols": protocols}
        dump_json(output / f"{family.lower()}_role_first.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=tuple(SEEDS), action="append")
    parser.add_argument("--heck-evidence", type=Path)
    parser.add_argument("--suzuki-evidence", type=Path)
    parser.add_argument("--suzuki-external", type=Path, help="External CSV with mapped_reaction or Reaction")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results_role_first")
    parser.add_argument("--only-scaffold", action="store_true")
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.error")
    results = [benchmark(family, getattr(args, f"{family.lower()}_evidence"), args.output_dir,
                         args.suzuki_external if family == "Suzuki" else None, args.only_scaffold)
               for family in (args.family or SEEDS)]
    write_csv(args.output_dir / "summary.csv", [
        {"family": res["family"], "split": split, **entry["metrics"]}
        for res in results for split, entry in res["protocols"].items()
    ])


if __name__ == "__main__":
    main()
