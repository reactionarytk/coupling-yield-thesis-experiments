"""Build a parent in the role-aligned space, using only fit records."""

from collections import Counter

from common import aggregate_endpoint, build_candidates, fit_role_model
from endpoint_features import role_features
from prototype_alignment import assign_endpoint_pair, fit_prototypes
from semantic_adapter import standardize


def training_rows(prepared):
    """Give repeated conditions with the same structures and edits one vote."""
    unique = {}
    for row in prepared:
        if row["status"] != "prepared":
            continue
        pair = tuple(sorted(
            (e["canonical_smiles"], tuple(sorted(role_features(e, "rich"))))
            for e in row["endpoints"]
        ))
        # Keep distinct kinds of endpoint edits even when an ablation hides them from the learner.
        key = (row["formed_bond"], pair, min(ordered_signature(row), ordered_signature(
            {**row, "endpoints": row["endpoints"][::-1]})))
        unique.setdefault(key, {**row, "support_count": 1})
    return [unique[key] for key in sorted(unique)]


def ordered_signature(row):
    """Keep bond-edit types per role, while pooling leaving-group element substitutions."""
    return (
        row["formed_bond"],
        tuple(
            (tuple(sorted({e["bond"] for e in end.get("removed_neighbors", ())})),
             tuple(sorted({(e["bond"], e["after"]) for e in end.get("changed_neighbors", ())})))
            for end in row["endpoints"]
        ),
    )


def discover(rows, *, version="v2", feature_mode="base", **options):
    if version == "v1":
        model, _ = fit_role_model(rows)
        return {**model, "feature_mode": "legacy", "minimum_side_similarity": 0.25}
    if version != "v2":
        raise ValueError(f"unknown role-first version: {version}")
    return fit_prototypes(rows, feature_mode=feature_mode, **options)


def derive_parent(rows, model, adapter, *, order="learned"):
    aligned = []
    for row in rows:
        endpoints = row["endpoints"]
        if order == "learned":
            pair, _, _ = assign_endpoint_pair(endpoints, model)
            if pair is None:
                continue
            endpoints = standardize(pair, adapter)
        elif order != "input":
            raise ValueError(f"unknown endpoint order: {order}")
        aligned.append({**row, "endpoints": endpoints})
    if not aligned:
        raise ValueError("no accepted training pair for parent induction")
    signatures = Counter()
    for row in aligned:
        signatures[ordered_signature(row)] += row["support_count"]
    main = min(signatures, key=lambda key: (-signatures[key], key))
    supported = [row for row in aligned if ordered_signature(row) == main]
    profiles = [aggregate_endpoint(supported, role) for role in range(2)]
    return {"formed_bond": main[0], "dominant_signature": main, "dominant_support": signatures[main],
            "learned_rows": len(rows), "aligned_rows": len(aligned), "signature_count": len(signatures),
            "candidates": build_candidates(profiles, main[0])}


def make_package(model, adapter, derived, selected="balanced", *, version="v2"):
    return {"schema_version": 2, "pipeline_version": version, "model": model,
            "semantic_adapter": adapter, "formed_bond": derived["formed_bond"],
            "parent_smarts": derived["candidates"][selected]["smarts"], "candidate": selected,
            "dominant_signature": derived["dominant_signature"], "signature_count": derived["signature_count"],
            "training_unique_edits": derived["learned_rows"], "aligned_training_edits": derived["aligned_rows"],
            "template_training_edits": derived["dominant_support"]}
