"""Learn two exchangeable endpoint prototypes from pairs of unlabeled features."""

from collections import Counter
from math import fsum

import numpy as np

from common import _weighted_jaccard, endpoint_canonical_key
from endpoint_features import role_features


TIE_TOLERANCE = 1e-12
DEFAULT_MARGIN = 0.05
DEFAULT_MIN_SIDE = 0.25
INITIALIZATIONS = ("canonical", "position", "random", "max_distance", "multi_start")


def assign_endpoint_pair(endpoints, model):
    """Use the same acceptance rule when inducing and applying the parent."""
    if len(endpoints) != 2:
        return None, 0.0, "endpoint_pair_required"
    mode = model.get("feature_mode", "legacy")
    features = [role_features(end, mode) for end in endpoints]
    prototypes = model["prototype_probabilities"]

    def score(tokens, prototype):
        if mode == "legacy":
            return _weighted_jaccard(tokens, prototype)
        overlap = fsum(prototype.get(token, 0.0) for token in tokens)
        return overlap / max(TIE_TOLERANCE, len(tokens) + fsum(prototype.values()) - overlap)

    a, b = [[score(tokens, prototype) for prototype in prototypes] for tokens in features]
    direct, swapped = a[0] + b[1], b[0] + a[1]
    margin = abs(direct - swapped)
    if margin <= TIE_TOLERANCE or margin < model.get("ambiguity_margin_threshold", DEFAULT_MARGIN):
        return None, margin, "role_margin_low"
    order, sides = ((0, 1), (a[0], b[1])) if direct > swapped else ((1, 0), (b[0], a[1]))
    for role, (position, similarity) in enumerate(zip(order, sides)):
        center = f"CENTER={endpoints[position]['token']}"
        if center not in prototypes[role] or similarity < model.get("minimum_side_similarity", DEFAULT_MIN_SIDE):
            return None, margin, "role_outside_training_support"
    return [endpoints[position] for position in order], margin, ""


def _fuzzy_similarity(left, right):
    total = np.maximum(left, right).sum()
    return float(np.minimum(left, right).sum() / total) if total else 1.0


def _label_invariant_similarity(prototypes, other):
    return max(
        (_fuzzy_similarity(prototypes[0], a) + _fuzzy_similarity(prototypes[1], b)) / 2
        for a, b in (other, other[::-1])
    )


def fit_prototypes(rows, *, feature_mode="base", initialization="multi_start",
                   n_init=20, max_iterations=50, seed=0):
    """Pair-constrained alternating updates. Return the best visited state."""
    if initialization not in INITIALIZATIONS or max_iterations < 1 or n_init < 1:
        raise ValueError("invalid alignment configuration")
    counts = Counter()
    for row in rows:
        weight = int(row["support_count"])
        if weight <= 0 or len(row["endpoints"]) != 2:
            raise ValueError("each training pair needs positive weight and two endpoints")
        endpoints = row["endpoints"]
        if initialization == "canonical":
            endpoints = sorted(endpoints, key=endpoint_canonical_key)
        pair = tuple(tuple(sorted(role_features(end, feature_mode))) for end in endpoints)
        # Ordered pairs are used only by the two comparison starts.
        counts[pair if initialization in ("canonical", "position") else tuple(sorted(pair))] += weight
    if not counts:
        raise ValueError("role alignment needs at least one training pair")

    pairs = sorted(counts)
    tokens = sorted({token for pair in pairs for endpoint in pair for token in endpoint})
    columns = {token: i for i, token in enumerate(tokens)}
    x = np.zeros((len(pairs), 2, len(tokens)), dtype=float)
    for i, pair in enumerate(pairs):
        for j, endpoint in enumerate(pair):
            x[i, j, [columns[token] for token in endpoint]] = 1.0
    weights = np.array([counts[pair] for pair in pairs])
    left, right = x.transpose(1, 0, 2)
    weights = weights / weights.sum()
    endpoint_size = x.sum(axis=2)
    flat = x.reshape(-1, len(tokens))

    def anchors(assignments):
        # Tied training pairs contribute equally to both roles. They are still rejected at inference.
        a = assignments * weights
        b = (1 - assignments) * weights
        return np.stack([a @ left + b @ right, b @ left + a @ right])

    def evaluate(prototypes):
        overlap = (flat @ prototypes.T).reshape(len(x), 2, 2)
        sim = overlap / np.maximum(
            TIE_TOLERANCE, endpoint_size[:, :, None] + prototypes.sum(axis=1) - overlap
        )
        direct = sim[:, 0, 0] + sim[:, 1, 1]
        swap = sim[:, 1, 0] + sim[:, 0, 1]
        margin = direct - swap
        assignments = np.where(np.abs(margin) <= TIE_TOLERANCE, 0.5, margin > 0)
        objective = float(weights @ np.maximum(direct, swap) / 2)
        return objective, assignments

    distances = 1 - (left * right).sum(axis=1) / np.maximum(1, np.maximum(left, right).sum(axis=1))
    ranked = sorted(range(len(x)), key=lambda i: (-distances[i], -weights[i], pairs[i]))
    rng = np.random.default_rng(seed)
    if initialization in ("canonical", "position"):
        seeds = [anchors(np.ones(len(x)))]
    elif initialization == "random":
        seeds = [anchors(rng.integers(0, 2, len(x))) for _ in range(n_init)]
    else:
        size = 1 if initialization == "max_distance" else n_init
        seeds = [x[i] for i in ranked[:size]]

    trials = []
    for start in seeds:
        best = None
        scores = []
        seed_objective, assignments = evaluate(start)
        seen = {assignments.tobytes()}
        stop = "iteration_limit"
        for _ in range(max_iterations):
            # The seed is an initializer. Only prototypes estimated from all weighted pairs
            # are eligible to become the model.
            prototypes = anchors(assignments)
            objective, updated = evaluate(prototypes)
            scores.append(round(objective, 12))
            separation = 1 - _fuzzy_similarity(prototypes[0], prototypes[1])
            canonical = tuple(sorted(tuple(float(v) for v in item) for item in prototypes))
            rank = (round(objective, 12), round(separation, 12), canonical)
            if best is None or rank > best[0]:
                best = (rank, np.array(canonical))
            state = updated.tobytes()
            if state in seen:
                stop = "repeated_assignments"
                break
            seen.add(state)
            assignments = updated
        trials.append((best[0], best[1], seed_objective, scores, stop))
    winner = max(range(len(trials)), key=lambda i: trials[i][0])
    rank, prototypes, _, _, _ = trials[winner]
    return {
        "algorithm": "pairwise_prototype_alignment",
        "feature_mode": feature_mode,
        "initialization": initialization,
        "prototype_probabilities": [
            {token: float(v) for token, v in zip(tokens, item) if v > TIE_TOLERANCE}
            for item in prototypes
        ],
        "training_weight": sum(counts.values()),
        "distinct_feature_pairs": len(pairs),
        "ambiguity_margin_threshold": DEFAULT_MARGIN,
        "minimum_side_similarity": DEFAULT_MIN_SIDE,
        "training_objective": rank[0],
        "prototype_separation": rank[1],
        "selected_start": winner + 1,
        "starts": [
            {"seed_objective": round(seed_score, 12), "objective_trace": trace,
             "stop_reason": stop, "best_objective": score[0],
             "similarity_to_selected_up_to_swap": round(_label_invariant_similarity(candidate, prototypes), 8)}
            for score, candidate, seed_score, trace, stop in trials
        ],
        "family_chemistry_rules_used": False,
    }
