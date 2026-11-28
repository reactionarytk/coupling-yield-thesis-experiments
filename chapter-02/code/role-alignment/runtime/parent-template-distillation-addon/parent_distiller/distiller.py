from __future__ import annotations

import csv
import json
import re
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rdkit import Chem

from .config import DISTILLATION_ROOT, SOURCE_RESULTS_ROOT, safe_id, source_report_path
from .graph_lattice import generate_graph_edit_lattice
from .schemas import DistillRequest

from app.domain.template_models import ReactionTemplate
from app.matchers.generic_smarts import match_generic_smarts_template


ARTIFACT_FILENAMES = {
    "report": "distillation_report.json",
    "source_evidence": "source_extraction_evidence.json",
    "template_package": "parent_template_package.json",
    "candidate_scores": "candidate_scores.csv",
    "residual_records": "residual_records.csv",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def load_source_report(run_id: str) -> tuple[dict[str, Any], Path]:
    path = source_report_path(run_id)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload.get("records"), list):
        raise ValueError("Source report does not contain a records list.")
    return payload, path


def successful_records(report: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        record
        for record in report.get("records", [])
        if record.get("status") == "succeeded" and record.get("mapped_reaction")
    ]


def select_records(records: list[dict[str, Any]], sample_size: int) -> tuple[list[dict[str, Any]], str]:
    if sample_size <= 0 or sample_size >= len(records):
        return list(records), "all successful mapped records"

    selected: list[dict[str, Any]] = []
    seen_groups: set[str] = set()
    for record in records:
        group_id = str(
            record.get("diagnostics", {}).get("rdchiral_smarts_group_id")
            or record.get("atom_class_signature")
            or record.get("generic_edit_signature")
            or ""
        )
        if group_id and group_id not in seen_groups:
            seen_groups.add(group_id)
            selected.append(record)
        if len(selected) >= sample_size:
            break

    if len(selected) < sample_size:
        selected_indices = {int(record["index"]) for record in selected}
        for record in records:
            if int(record["index"]) in selected_indices:
                continue
            selected.append(record)
            if len(selected) >= sample_size:
                break
    return selected, "diverse sample: distinct RDChiral groups or graph-edit signatures first"


def infer_family(report: dict[str, Any], hint: str | None) -> str:
    if hint and hint.strip():
        return hint.strip()
    proposed = report.get("proposed_template")
    if isinstance(proposed, dict) and proposed.get("family"):
        return str(proposed["family"])
    return "Derived_Reaction"


def rdchiral_exact_smarts(record: dict[str, Any]) -> str | None:
    value = record.get("diagnostics", {}).get("rdchiral", {}).get("forward_smarts")
    return str(value) if isinstance(value, str) and ">>" in value else None


def build_template(candidate: dict[str, Any], template_name: str, family: str) -> ReactionTemplate:
    role_spec = candidate.get("role_spec") or {}
    contexts = list(role_spec.get("contexts") or [None, None])
    while len(contexts) < 2:
        contexts.append(None)

    role_groups: dict[str, str] = {
        "Core_A_1": "FragmentA_ReactionCenter",
        "Core_B_1": "FragmentB_ReactionCenter",
        "P_Core_A_1": "P",
        "P_Core_B_1": "P",
    }
    feature_roles = ["Core_A_1", "Core_B_1", "P_Core_A_1", "P_Core_B_1"]
    bond_features: dict[str, list[dict[str, str]]] = {
        "P": [
            {
                "name": "P_Core_A_1-P_Core_B_1",
                "role_a": "P_Core_A_1",
                "role_b": "P_Core_B_1",
            }
        ]
    }
    for position, context in enumerate(contexts):
        if context is None:
            continue
        letter = "A" if position == 0 else "B"
        role = f"Context_{letter}_1"
        core_role = f"Core_{letter}_1"
        group = f"Fragment{letter}_LocalEnvironment"
        role_groups[role] = group
        feature_roles.append(role)
        bond_features.setdefault(f"Fragment{letter}", []).append(
            {
                "name": f"{core_role}-{role}",
                "role_a": core_role,
                "role_b": role,
            }
        )

    left_patterns = list(role_spec.get("left_patterns") or [])
    product_pattern = str(role_spec.get("product_pattern") or candidate["smarts"].split(">>", 1)[-1])
    role_smarts = {
        f"reactant_fragment_{index + 1}": [pattern]
        for index, pattern in enumerate(left_patterns)
    }
    role_smarts["product_formed_core"] = [product_pattern]
    return ReactionTemplate(
        name=template_name,
        family=family,
        superfamily="derived_bond_formation",
        description=(
            "Parent template generated by the isolated graph-edit lattice addon. "
            f"{candidate['principle']}"
        ),
        role_groups=role_groups,
        feature_roles=feature_roles,
        role_smarts=role_smarts,
        reaction_smarts=[candidate["smarts"]],
        required_new_bonds=1,
        tags=[
            "user-added",
            "parent-template",
            "graph-edit-lattice",
            candidate["level"],
        ],
        bond_features=bond_features,
        angle_features={},
        matcher_status="implemented",
    )


def compile_and_check(smarts: str) -> dict[str, bool]:
    if ">>" not in smarts:
        return {"compiled": False}
    left, right = smarts.split(">>", 1)
    left_parts = [part for part in left.split(".") if part]
    right_parts = [part for part in right.split(".") if part]
    molecules = [Chem.MolFromSmarts(part) for part in [*left_parts, *right_parts]]
    compiled = all(molecule is not None for molecule in molecules)
    if not compiled:
        return {"compiled": False}

    left_labels = {
        atom.GetAtomMapNum()
        for molecule in molecules[: len(left_parts)]
        for atom in molecule.GetAtoms()
        if atom.GetAtomMapNum()
    }
    right_labels = {
        atom.GetAtomMapNum()
        for molecule in molecules[len(left_parts) :]
        for atom in molecule.GetAtoms()
        if atom.GetAtomMapNum()
    }
    left_mapped_bonds: set[frozenset[int]] = set()
    right_mapped_bonds: set[frozenset[int]] = set()
    for molecule in molecules[: len(left_parts)]:
        for bond in molecule.GetBonds():
            labels = {
                int(molecule.GetAtomWithIdx(bond.GetBeginAtomIdx()).GetAtomMapNum() or 0),
                int(molecule.GetAtomWithIdx(bond.GetEndAtomIdx()).GetAtomMapNum() or 0),
            }
            labels.discard(0)
            if len(labels) == 2:
                left_mapped_bonds.add(frozenset(labels))
    for molecule in molecules[len(left_parts) :]:
        for bond in molecule.GetBonds():
            labels = {
                int(molecule.GetAtomWithIdx(bond.GetBeginAtomIdx()).GetAtomMapNum() or 0),
                int(molecule.GetAtomWithIdx(bond.GetEndAtomIdx()).GetAtomMapNum() or 0),
            }
            labels.discard(0)
            if len(labels) == 2:
                right_mapped_bonds.add(frozenset(labels))
    return {
        "compiled": True,
        "has_reactant_patterns": len(left_parts) >= 1,
        "has_product_patterns": len(right_parts) >= 1,
        "mapped_labels_preserved": bool(left_labels) and right_labels.issubset(left_labels),
        "has_two_mapped_centers": len(right_labels) >= 2,
        "has_formed_mapped_bond": bool(right_mapped_bonds - left_mapped_bonds),
    }


def candidate_complexity(candidate: dict[str, Any]) -> dict[str, float | int]:
    smarts = str(candidate["smarts"])
    left, right = smarts.split(">>", 1)
    parts = [part for part in [*left.split("."), *right.split(".")] if part]
    molecules = [Chem.MolFromSmarts(part) for part in parts]
    query_atom_count = sum(molecule.GetNumAtoms() for molecule in molecules if molecule is not None)
    decorator_count = smarts.count(";") + smarts.count("#") + smarts.count("+")
    stereo_token_count = smarts.count("/") + smarts.count("\\")
    atom_union_count = sum(1 for body in re.findall(r"\[([^\]]+)\]", smarts) if "," in body)
    wildcard_count = smarts.count("[*")
    raw_complexity = query_atom_count + 0.5 * decorator_count + 0.25 * stereo_token_count
    structural_risk = min(1.0, 0.04 * atom_union_count + 0.5 * wildcard_count)
    broadness_risk = max(structural_risk, float(candidate.get("broadness_risk", 0.0)))
    return {
        "query_atom_count": query_atom_count,
        "decorator_count": decorator_count,
        "stereo_token_count": stereo_token_count,
        "atom_union_count": atom_union_count,
        "raw_complexity": round(raw_complexity, 4),
        "broadness_risk": round(broadness_risk, 4),
    }


def evaluate_candidate(
    candidate: dict[str, Any],
    records: list[dict[str, Any]],
    family: str,
) -> dict[str, Any]:
    template = build_template(candidate, candidate["id"], family)
    matched_indices: set[int] = set()
    role_completions: list[float] = []
    failures: list[dict[str, Any]] = []
    for record in records:
        instance = match_generic_smarts_template(str(record["mapped_reaction"]), template)
        index = int(record["index"])
        if instance.matched:
            matched_indices.add(index)
            filled = sum(value is not None for value in instance.roles.values())
            role_completions.append(filled / max(1, len(instance.roles)))
        elif len(failures) < 5:
            failures.append({"index": index, "reason": instance.diagnostics.get("error", "unmatched")})

    checks = compile_and_check(candidate["smarts"])
    validity = sum(bool(value) for value in checks.values()) / max(1, len(checks))
    complexity = candidate_complexity(candidate)
    coverage = len(matched_indices) / max(1, len(records))
    role_completion = sum(role_completions) / max(1, len(role_completions))
    normalized_complexity = min(1.0, float(complexity["raw_complexity"]) / 30.0)
    score = (
        0.60 * coverage
        + 0.20 * role_completion
        + 0.10 * validity
        - 0.05 * normalized_complexity
        - 0.05 * float(complexity["broadness_risk"])
    )
    return {
        **candidate,
        "matched": len(matched_indices),
        "sample_size": len(records),
        "coverage": round(coverage, 4),
        "mean_role_completion": round(role_completion, 4),
        "chemical_validity": round(validity, 4),
        "chemical_checks": checks,
        "complexity": complexity,
        "score": round(score, 4),
        "failure_examples": failures,
        "_matched_indices": matched_indices,
    }


def select_minimal_candidates(
    results: list[dict[str, Any]],
    universe: set[int],
    request: DistillRequest,
) -> tuple[list[dict[str, Any]], set[int]]:
    eligible = [
        result
        for result in results
        if float(result["complexity"]["broadness_risk"]) <= request.max_broadness_risk
        and float(result["mean_role_completion"]) >= request.min_role_completion
        and float(result["chemical_validity"]) >= 1.0
    ]
    selected: list[dict[str, Any]] = []
    covered: set[int] = set()
    remaining = list(eligible)
    while remaining and len(selected) < request.max_parent_templates:
        best = max(
            remaining,
            key=lambda item: (
                len(set(item["_matched_indices"]) - covered),
                float(item["score"]),
                -float(item["complexity"]["broadness_risk"]),
            ),
        )
        gain = set(best["_matched_indices"]) - covered
        if not gain:
            break
        selected.append(best)
        covered.update(gain)
        remaining = [item for item in remaining if item["id"] != best["id"]]
        if len(covered) / max(1, len(universe)) >= request.target_coverage:
            break
    return selected, covered


def classify_residual(
    record: dict[str, Any],
    broad_match_indices: set[int],
    main_generic_signature: str,
) -> str:
    index = int(record["index"])
    exact_signature = str(record.get("exact_edit_signature") or "")
    if exact_signature.count("CHANGE(") + exact_signature.count("BREAK(") >= 2:
        return "complex_transform_or_tandem_reaction"
    if index in broad_match_indices:
        return "broader_chemical_class_boundary"
    generic_signature = str(record.get("generic_edit_signature") or "")
    if generic_signature and generic_signature != main_generic_signature:
        return "minority_graph_edit_topology"
    if "FORM(" in exact_signature:
        return "main_topology_parent_match_gap"
    return "mapping_or_non_bond_forming_outlier"


def public_candidate(result: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in result.items() if not key.startswith("_")}


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_distillation_from_report(
    report: dict[str, Any],
    request: DistillRequest,
    *,
    source_reference: str | Path | None = None,
) -> dict[str, Any]:
    accepted_strategies = {"graph_edit_lattice_v1", "heck_alkene_coupling_v1"}
    if request.strategy not in accepted_strategies:
        raise ValueError(f"Unsupported distillation strategy: {request.strategy}")

    all_records = successful_records(report)
    if not all_records:
        raise ValueError("Source report has no successful mapped reaction records.")
    records, sampling_method = select_records(all_records, request.sample_size)
    family = infer_family(report, request.family_hint)
    candidates, evidence = generate_graph_edit_lattice(records, family)
    if request.strategy == "heck_alkene_coupling_v1":
        evidence["strategy_alias"] = (
            "heck_alkene_coupling_v1 is retained as a backward-compatible alias; "
            "candidate generation used graph_edit_lattice_v1."
        )
    results = [evaluate_candidate(candidate, records, family) for candidate in candidates]
    universe = {int(record["index"]) for record in records}
    selected, covered = select_minimal_candidates(results, universe, request)
    if not selected:
        raise ValueError("No chemically valid candidate passed the configured risk and role thresholds.")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    distillation_id = safe_id(f"{family}_parent_{timestamp}_{uuid.uuid4().hex[:6]}")
    output_dir = DISTILLATION_ROOT / distillation_id
    output_dir.mkdir(parents=True, exist_ok=False)

    broad_result = max(
        results,
        key=lambda result: float(result["complexity"]["broadness_risk"]),
        default=None,
    )
    broad_indices = set(broad_result["_matched_indices"]) if broad_result else set()
    primary = selected[0]
    residual_records: list[dict[str, Any]] = []
    residual_counter: Counter[str] = Counter()
    primary_matches = set(primary["_matched_indices"])
    for record in records:
        index = int(record["index"])
        if index in primary_matches:
            continue
        category = classify_residual(
            record,
            broad_indices,
            str(evidence.get("main_generic_edit_signature") or ""),
        )
        residual_counter[category] += 1
        residual_records.append(
            {
                "index": index,
                "category": category,
                "reaction": record.get("reaction"),
                "mapped_reaction": record.get("mapped_reaction"),
                "exact_edit_signature": record.get("exact_edit_signature"),
                "atom_class_signature": record.get("atom_class_signature"),
                "generic_edit_signature": record.get("generic_edit_signature"),
                "exact_rdchiral_smarts": rdchiral_exact_smarts(record),
            }
        )

    selected_templates: list[dict[str, Any]] = []
    selected_summaries: list[dict[str, Any]] = []
    for position, candidate in enumerate(selected, start=1):
        template_name = safe_id(f"{family}_Parent_Distilled_{distillation_id}_{position:02d}")
        template = build_template(candidate, template_name, family)
        selected_templates.append(template.model_dump())
        selected_summaries.append(
            {
                "candidate_id": candidate["id"],
                "template_name": template_name,
                "coverage": candidate["coverage"],
                "mean_role_completion": candidate["mean_role_completion"],
                "broadness_risk": candidate["complexity"]["broadness_risk"],
                "score": candidate["score"],
            }
        )

    achieved_coverage = len(covered) / max(1, len(universe))
    status = "completed" if achieved_coverage >= request.target_coverage else "residual_induction_required"
    compatibility = {
        "reaction_template_schema": True,
        "registration_endpoint": "POST /api/templates",
        "generic_matcher_compatible": True,
        "template_registry_compatible": True,
        "batch_feature_pipeline_compatible": True,
        "template_evaluation_compatible": True,
        "xtb_dft_role_contract": {
            "feature_roles": selected_templates[0]["feature_roles"],
            "required_role_count": len(selected_templates[0]["feature_roles"]),
            "validated_mean_role_completion": primary["mean_role_completion"],
        },
    }
    report_payload = {
        "distillation_id": distillation_id,
        "status": status,
        "generated_at": utc_now(),
        "source": {
            "run_id": request.run_id,
            "report_path": str(source_reference) if source_reference is not None else None,
            "input_kind": report.get("source_metadata", {}).get("input_kind", "saved_extraction_report"),
            "input_filename": report.get("source_metadata", {}).get("input_filename"),
            "total_successful_records": len(all_records),
            "evaluated_records": len(records),
            "sampling_method": sampling_method,
        },
        "request": request.model_dump(),
        "family": family,
        "evidence": evidence,
        "candidate_results": [public_candidate(result) for result in results],
        "selection": {
            "target_coverage": request.target_coverage,
            "achieved_coverage": round(achieved_coverage, 4),
            "covered_records": len(covered),
            "total_records": len(universe),
            "selected": selected_summaries,
            "max_broadness_risk": request.max_broadness_risk,
            "decision": (
                "Target reached with risk-constrained parent templates."
                if status == "completed"
                else "Conservative parent retained; analyze residuals before generating a narrower subtype template."
            ),
        },
        "residual_summary": {
            "count": len(residual_records),
            "categories": dict(residual_counter),
            "examples": residual_records[:10],
        },
        "compatibility": compatibility,
    }
    package_payload = {
        "distillation_id": distillation_id,
        "status": status,
        "proposed_template": selected_templates[0],
        "proposed_templates": selected_templates,
        "selection": report_payload["selection"],
        "compatibility": compatibility,
    }

    (output_dir / ARTIFACT_FILENAMES["report"]).write_text(
        json.dumps(report_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / ARTIFACT_FILENAMES["source_evidence"]).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / ARTIFACT_FILENAMES["template_package"]).write_text(
        json.dumps(package_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    score_rows = []
    for result in results:
        score_rows.append(
            {
                "candidate_id": result["id"],
                "level": result["level"],
                "reaction_smarts": result["smarts"],
                "matched": result["matched"],
                "sample_size": result["sample_size"],
                "coverage": result["coverage"],
                "mean_role_completion": result["mean_role_completion"],
                "chemical_validity": result["chemical_validity"],
                "raw_complexity": result["complexity"]["raw_complexity"],
                "broadness_risk": result["complexity"]["broadness_risk"],
                "score": result["score"],
                "selected": result["id"] in {item["id"] for item in selected},
            }
        )
    write_csv(
        output_dir / ARTIFACT_FILENAMES["candidate_scores"],
        score_rows,
        list(score_rows[0]),
    )
    write_csv(
        output_dir / ARTIFACT_FILENAMES["residual_records"],
        residual_records,
        [
            "index",
            "category",
            "reaction",
            "mapped_reaction",
            "exact_edit_signature",
            "atom_class_signature",
            "generic_edit_signature",
            "exact_rdchiral_smarts",
        ],
    )

    artifact_urls = {
        key: f"/api/artifacts/{distillation_id}/{key}" for key in ARTIFACT_FILENAMES
    }
    return {
        **report_payload,
        "output_dir": str(output_dir.resolve()),
        "artifacts": {
            key: str((output_dir / filename).resolve())
            for key, filename in ARTIFACT_FILENAMES.items()
        },
        "download_urls": artifact_urls,
        "selected_templates": selected_templates,
    }


def run_l1_extraction_from_report(
    report: dict[str, Any],
    *,
    family_hint: str | None = None,
    sample_size: int = 0,
    min_role_completion: float = 0.90,
    source_reference: str | Path | None = None,
) -> dict[str, Any]:
    """Build and validate the L1 reaction-core template without selecting broader lattice levels."""
    all_records = successful_records(report)
    if not all_records:
        raise ValueError("Source report has no successful mapped reaction records.")
    records, sampling_method = select_records(all_records, sample_size)
    family = infer_family(report, family_hint)
    candidates, evidence = generate_graph_edit_lattice(records, family, deduplicate=False)
    l1_candidate = next(
        (candidate for candidate in candidates if candidate.get("id") == "L1_reaction_core_specific"),
        None,
    )
    if l1_candidate is None:
        raise ValueError("The graph-edit evidence did not produce an L1 reaction-core candidate.")

    evaluated = evaluate_candidate(l1_candidate, records, family)
    feature_ready = (
        float(evaluated["chemical_validity"]) >= 1.0
        and float(evaluated["mean_role_completion"]) >= float(min_role_completion)
        and int(evaluated["matched"]) > 0
    )
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    extraction_id = safe_id(f"{family}_L1_{timestamp}_{uuid.uuid4().hex[:6]}")
    output_dir = DISTILLATION_ROOT / extraction_id
    output_dir.mkdir(parents=True, exist_ok=False)

    template_name = safe_id(f"{family}_L1_Adaptive_Core_{timestamp}_{uuid.uuid4().hex[:6]}")
    template_payload = build_template(evaluated, template_name, family).model_dump()
    template_payload["description"] = (
        "L1 adaptive reaction-core template reconstructed from mapped graph-edit endpoint evidence. "
        "Each role retains the most-supported concrete atom, leaving-group, and persistent-context pattern."
    )
    template_payload["tags"] = list(
        dict.fromkeys(
            [
                *template_payload.get("tags", []),
                "l1-adaptive-core",
                "mode-supported-roles",
                "feature-ready" if feature_ready else "review-required",
            ]
        )
    )

    matched_indices = set(evaluated["_matched_indices"])
    residual_records = [
        {
            "index": int(record["index"]),
            "category": "l1_template_match_gap",
            "reaction": record.get("reaction"),
            "mapped_reaction": record.get("mapped_reaction"),
            "exact_edit_signature": record.get("exact_edit_signature"),
            "atom_class_signature": record.get("atom_class_signature"),
            "generic_edit_signature": record.get("generic_edit_signature"),
            "exact_rdchiral_smarts": rdchiral_exact_smarts(record),
        }
        for record in records
        if int(record["index"]) not in matched_indices
    ]
    status = "completed" if feature_ready else "review_required"
    public_result = public_candidate(evaluated)
    compatibility = {
        "reaction_template_schema": True,
        "generic_matcher_compatible": True,
        "template_registry_compatible": True,
        "batch_feature_pipeline_compatible": True,
        "template_evaluation_compatible": True,
        "yield_prediction_comparison_ready": feature_ready,
        "xtb_dft_role_contract": {
            "feature_roles": template_payload["feature_roles"],
            "required_role_count": len(template_payload["feature_roles"]),
            "validated_mean_role_completion": evaluated["mean_role_completion"],
        },
    }
    selection = {
        "mode": "fixed_l1_only",
        "candidate_id": evaluated["id"],
        "coverage": evaluated["coverage"],
        "matched_records": evaluated["matched"],
        "total_records": evaluated["sample_size"],
        "feature_ready": feature_ready,
        "decision": (
            "L1 template passed chemical validity and role-completeness checks."
            if feature_ready
            else "L1 template was generated but requires review before feature extraction."
        ),
    }
    report_payload = {
        "distillation_id": extraction_id,
        "extraction_id": extraction_id,
        "mode": "l1_adaptive_core_only",
        "status": status,
        "generated_at": utc_now(),
        "source": {
            "report_path": str(source_reference) if source_reference is not None else None,
            "input_kind": report.get("source_metadata", {}).get("input_kind", "saved_extraction_report"),
            "input_filename": report.get("source_metadata", {}).get("input_filename"),
            "total_successful_records": len(all_records),
            "evaluated_records": len(records),
            "sampling_method": sampling_method,
        },
        "family": family,
        "evidence": evidence,
        "l1_candidate": public_result,
        "candidate_results": [public_result],
        "selection": selection,
        "residual_summary": {
            "count": len(residual_records),
            "examples": residual_records[:10],
        },
        "compatibility": compatibility,
    }
    package_payload = {
        "extraction_id": extraction_id,
        "mode": "l1_adaptive_core_only",
        "status": status,
        "proposed_template": template_payload,
        "proposed_templates": [template_payload],
        "selection": selection,
        "compatibility": compatibility,
    }
    (output_dir / ARTIFACT_FILENAMES["report"]).write_text(
        json.dumps(report_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / ARTIFACT_FILENAMES["source_evidence"]).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / ARTIFACT_FILENAMES["template_package"]).write_text(
        json.dumps(package_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_csv(
        output_dir / ARTIFACT_FILENAMES["candidate_scores"],
        [
            {
                "candidate_id": evaluated["id"],
                "level": evaluated["level"],
                "reaction_smarts": evaluated["smarts"],
                "matched": evaluated["matched"],
                "sample_size": evaluated["sample_size"],
                "coverage": evaluated["coverage"],
                "mean_role_completion": evaluated["mean_role_completion"],
                "chemical_validity": evaluated["chemical_validity"],
                "raw_complexity": evaluated["complexity"]["raw_complexity"],
                "broadness_risk": evaluated["complexity"]["broadness_risk"],
                "score": evaluated["score"],
                "selected": True,
            }
        ],
        [
            "candidate_id",
            "level",
            "reaction_smarts",
            "matched",
            "sample_size",
            "coverage",
            "mean_role_completion",
            "chemical_validity",
            "raw_complexity",
            "broadness_risk",
            "score",
            "selected",
        ],
    )
    write_csv(
        output_dir / ARTIFACT_FILENAMES["residual_records"],
        residual_records,
        [
            "index",
            "category",
            "reaction",
            "mapped_reaction",
            "exact_edit_signature",
            "atom_class_signature",
            "generic_edit_signature",
            "exact_rdchiral_smarts",
        ],
    )
    return {
        **report_payload,
        "output_dir": str(output_dir.resolve()),
        "artifacts": {
            key: str((output_dir / filename).resolve())
            for key, filename in ARTIFACT_FILENAMES.items()
        },
        "download_urls": {
            key: f"/api/artifacts/{extraction_id}/{key}" for key in ARTIFACT_FILENAMES
        },
        "template": template_payload,
        "selected_templates": [template_payload],
        "feature_ready": feature_ready,
    }


def run_l2_extraction_from_report(
    report: dict[str, Any],
    *,
    family_hint: str | None = None,
    sample_size: int = 0,
    min_role_completion: float = 0.90,
    source_reference: str | Path | None = None,
) -> dict[str, Any]:
    """Build and validate only the evidence-supported L2 observed parent template."""
    all_records = successful_records(report)
    if not all_records:
        raise ValueError("Source report has no successful mapped reaction records.")
    records, sampling_method = select_records(all_records, sample_size)
    family = infer_family(report, family_hint)
    candidates, evidence = generate_graph_edit_lattice(records, family, deduplicate=False)
    l2_candidate = next(
        (candidate for candidate in candidates if candidate.get("id") == "L2_observed_parent"),
        None,
    )
    if l2_candidate is None:
        raise ValueError("The graph-edit evidence did not produce an L2 observed-parent candidate.")

    evaluated = evaluate_candidate(l2_candidate, records, family)
    feature_ready = (
        float(evaluated["chemical_validity"]) >= 1.0
        and float(evaluated["mean_role_completion"]) >= float(min_role_completion)
        and int(evaluated["matched"]) > 0
    )
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    extraction_id = safe_id(f"{family}_L2_{timestamp}_{uuid.uuid4().hex[:6]}")
    output_dir = DISTILLATION_ROOT / extraction_id
    output_dir.mkdir(parents=True, exist_ok=False)

    template_name = safe_id(f"{family}_L2_Observed_Parent_{timestamp}_{uuid.uuid4().hex[:6]}")
    template_payload = build_template(evaluated, template_name, family).model_dump()
    template_payload["description"] = (
        "L2 observed parent template reconstructed from mapped graph-edit endpoint evidence. "
        "Each atom, leaving-group, and persistent-context union contains only alternatives "
        "observed above the configured evidence-support thresholds."
    )
    template_payload["tags"] = list(
        dict.fromkeys(
            [
                *template_payload.get("tags", []),
                "l2-observed-parent",
                "evidence-supported-atom-unions",
                "feature-ready" if feature_ready else "review-required",
            ]
        )
    )

    matched_indices = set(evaluated["_matched_indices"])
    residual_records = [
        {
            "index": int(record["index"]),
            "category": "l2_template_match_gap",
            "reaction": record.get("reaction"),
            "mapped_reaction": record.get("mapped_reaction"),
            "exact_edit_signature": record.get("exact_edit_signature"),
            "atom_class_signature": record.get("atom_class_signature"),
            "generic_edit_signature": record.get("generic_edit_signature"),
            "exact_rdchiral_smarts": rdchiral_exact_smarts(record),
        }
        for record in records
        if int(record["index"]) not in matched_indices
    ]
    status = "completed" if feature_ready else "review_required"
    public_result = public_candidate(evaluated)
    compatibility = {
        "reaction_template_schema": True,
        "generic_matcher_compatible": True,
        "template_registry_compatible": True,
        "batch_feature_pipeline_compatible": True,
        "template_evaluation_compatible": True,
        "yield_prediction_comparison_ready": feature_ready,
        "xtb_dft_role_contract": {
            "feature_roles": template_payload["feature_roles"],
            "required_role_count": len(template_payload["feature_roles"]),
            "validated_mean_role_completion": evaluated["mean_role_completion"],
        },
    }
    selection = {
        "mode": "fixed_l2_only",
        "candidate_id": evaluated["id"],
        "coverage": evaluated["coverage"],
        "matched_records": evaluated["matched"],
        "total_records": evaluated["sample_size"],
        "feature_ready": feature_ready,
        "decision": (
            "L2 observed-parent template passed chemical validity and role-completeness checks."
            if feature_ready
            else "L2 observed-parent template was generated but requires review before feature extraction."
        ),
    }
    report_payload = {
        "distillation_id": extraction_id,
        "extraction_id": extraction_id,
        "mode": "l2_observed_parent_only",
        "status": status,
        "generated_at": utc_now(),
        "source": {
            "report_path": str(source_reference) if source_reference is not None else None,
            "input_kind": report.get("source_metadata", {}).get("input_kind", "saved_extraction_report"),
            "input_filename": report.get("source_metadata", {}).get("input_filename"),
            "total_successful_records": len(all_records),
            "evaluated_records": len(records),
            "sampling_method": sampling_method,
        },
        "family": family,
        "evidence": evidence,
        "l2_candidate": public_result,
        "candidate_results": [public_result],
        "selection": selection,
        "residual_summary": {
            "count": len(residual_records),
            "examples": residual_records[:10],
        },
        "compatibility": compatibility,
    }
    package_payload = {
        "extraction_id": extraction_id,
        "mode": "l2_observed_parent_only",
        "status": status,
        "proposed_template": template_payload,
        "proposed_templates": [template_payload],
        "selection": selection,
        "compatibility": compatibility,
    }
    (output_dir / ARTIFACT_FILENAMES["report"]).write_text(
        json.dumps(report_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / ARTIFACT_FILENAMES["source_evidence"]).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / ARTIFACT_FILENAMES["template_package"]).write_text(
        json.dumps(package_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_csv(
        output_dir / ARTIFACT_FILENAMES["candidate_scores"],
        [
            {
                "candidate_id": evaluated["id"],
                "level": evaluated["level"],
                "reaction_smarts": evaluated["smarts"],
                "matched": evaluated["matched"],
                "sample_size": evaluated["sample_size"],
                "coverage": evaluated["coverage"],
                "mean_role_completion": evaluated["mean_role_completion"],
                "chemical_validity": evaluated["chemical_validity"],
                "raw_complexity": evaluated["complexity"]["raw_complexity"],
                "broadness_risk": evaluated["complexity"]["broadness_risk"],
                "score": evaluated["score"],
                "selected": True,
            }
        ],
        [
            "candidate_id",
            "level",
            "reaction_smarts",
            "matched",
            "sample_size",
            "coverage",
            "mean_role_completion",
            "chemical_validity",
            "raw_complexity",
            "broadness_risk",
            "score",
            "selected",
        ],
    )
    write_csv(
        output_dir / ARTIFACT_FILENAMES["residual_records"],
        residual_records,
        [
            "index",
            "category",
            "reaction",
            "mapped_reaction",
            "exact_edit_signature",
            "atom_class_signature",
            "generic_edit_signature",
            "exact_rdchiral_smarts",
        ],
    )
    return {
        **report_payload,
        "output_dir": str(output_dir.resolve()),
        "artifacts": {
            key: str((output_dir / filename).resolve())
            for key, filename in ARTIFACT_FILENAMES.items()
        },
        "download_urls": {
            key: f"/api/artifacts/{extraction_id}/{key}" for key in ARTIFACT_FILENAMES
        },
        "template": template_payload,
        "selected_templates": [template_payload],
        "feature_ready": feature_ready,
    }


def run_distillation(request: DistillRequest) -> dict[str, Any]:
    report, report_path = load_source_report(request.run_id)
    return run_distillation_from_report(
        report,
        request,
        source_reference=report_path,
    )


def list_source_runs() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not SOURCE_RESULTS_ROOT.exists():
        return rows
    root = SOURCE_RESULTS_ROOT
    for directory in sorted(root.iterdir(), key=lambda path: path.stat().st_mtime, reverse=True):
        report_path = directory / "template_extraction_report.json"
        if not directory.is_dir() or not report_path.exists():
            continue
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            family = infer_family(report, None)
            rows.append(
                {
                    "run_id": directory.name,
                    "family": family,
                    "analyzed_count": report.get("analyzed_count"),
                    "failed_count": report.get("failed_count"),
                    "extractor": report.get("diagnostics", {}).get("extractor") or report.get("extractor"),
                    "updated_at": datetime.fromtimestamp(
                        report_path.stat().st_mtime, tz=timezone.utc
                    ).isoformat().replace("+00:00", "Z"),
                }
            )
        except Exception:
            continue
    return rows
