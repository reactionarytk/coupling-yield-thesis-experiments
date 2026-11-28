"""Evaluate role assignment and templates against independently derived references."""

from common import core_template, match_without_explicit_hydrogens, wilson_interval
from prototype_alignment import assign_endpoint_pair
from semantic_adapter import standardize


def predicted_pair(sample, model, adapter, order="learned"):
    if sample["status"] != "prepared":
        return None
    endpoints = sample["endpoints"]
    if order == "input":
        return sorted(endpoints, key=lambda endpoint: endpoint["component_index"])
    if order == "map":
        return sorted(endpoints, key=lambda endpoint: endpoint["map"])
    pair, _, _ = assign_endpoint_pair(endpoints, model)
    return standardize(pair, adapter) if pair else None


def evaluate(samples, model, adapter, *, smarts=None, order="learned"):
    """Reference coverage is reported separately from accuracy on reference-bearing records."""
    template = core_template("role_first", "evaluation", [smarts]) if smarts else None
    counts = dict(total=len(samples), reference=0, assigned=0, assigned_with_reference=0,
                  correct_role=0, wrong_role=0, matched=0, center_correct=0,
                  template_role_correct=0, strict=0)
    for sample in samples:
        ref = sample["reference"]
        pair = predicted_pair(sample, model, adapter, order)
        maps = tuple(end["map"] for end in pair) if pair else None
        right = ref is not None and maps == ref
        counts["reference"] += ref is not None
        counts["assigned"] += pair is not None
        counts["assigned_with_reference"] += ref is not None and pair is not None
        counts["correct_role"] += right
        counts["wrong_role"] += ref is not None and pair is not None and not right
        if template is None:
            continue
        instance = match_without_explicit_hydrogens(sample["mapped_reaction"], template)
        if not instance.matched:
            continue
        counts["matched"] += 1
        selected = tuple(instance.roles.get(key) for key in ("Core_A_1", "Core_B_1"))
        center = sample.get("endpoints")
        counts["center_correct"] += bool(center and set(selected) == {end["map"] for end in center})
        counts["template_role_correct"] += ref is not None and selected == ref
        counts["strict"] += right and selected == ref
    count = counts.__getitem__
    counts["role_accuracy_on_assigned_reference"] = (
        round(count("correct_role") / count("assigned_with_reference"), 8)
        if count("assigned_with_reference") else None
    )
    counts["role_coverage_all"] = round(count("assigned") / max(count("total"), 1), 8)
    counts["reference_coverage_all"] = round(count("reference") / max(count("total"), 1), 8)
    if template is not None:
        counts["strict_rate_all"] = round(count("strict") / max(count("total"), 1), 8)
        counts["strict_wilson_95_all"] = wilson_interval(count("strict"), count("total"))
    return counts
