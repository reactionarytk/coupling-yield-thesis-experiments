"""Role features use chemistry observations, never atom maps or input positions."""

from common import endpoint_feature_tokens

FEATURE_MODES = ("base", "center", "lost", "edit", "edit_keep", "rich")


def role_features(endpoint, mode="base"):
    if mode == "legacy":
        return endpoint_feature_tokens(endpoint)
    center = {f"CENTER={endpoint['token']}"}
    if mode == "center":
        return center
    if mode not in FEATURE_MODES:
        raise ValueError(f"unknown endpoint feature mode: {mode}")
    if mode == "base":
        retained = endpoint.get("retained_neighbors", ())
        context = min(retained, key=lambda item: (item["bond"], item["token"]), default=None)
        return endpoint_feature_tokens({**endpoint, "context": context})
    removed = endpoint.get("removed_neighbors", ())
    changed = endpoint.get("changed_neighbors", ()) if mode != "lost" else ()
    features = center | {f"LOST={item['element']}:{item['bond']}" for item in removed}
    features |= {f"CHANGE={item['element']}:{item['bond']}->{item['after']}" for item in changed}
    if not (removed or changed):
        features.add("EDIT_NONE")
    if mode in ("edit_keep", "rich"):
        features |= {
            f"KEEP={item['token']}:{item['bond']}" for item in endpoint.get("retained_neighbors", ())
        }
    if mode == "rich":
        features |= {
            f"ATOM_{name}={value}" for name, value in endpoint.get("atom_properties", {}).items()
        }
    return features
