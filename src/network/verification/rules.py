"""Network equivalents of field and environment checks; no decision policy."""
from network.intent.schema import (
    FieldReading, NETWORK_REQUIRED_FIELDS, NetworkRequirement, StructuredIntent, finalize_intent,
)

SCHEMA_VERSION = "network-intent-v1"
ENVIRONMENT_VERSION = "network-environment-v1"
DECISION_PROTOCOL = "network-decision-v1"
ACTION_ID = "network.apply_policy"
OPERATION = "network_policy"


def intent_parameters(intent, state_version=None):
    return {"requirements": [
        {"requirement_id": req.requirement_id, "scheme": req.scheme,
         **{name: r.value for name, r in req.fields.items() if r.status in ("explicit", "inferred")},
         "hardness": {k: r.hardness for k, r in req.fields.items()}}
        for req in intent.requirements]}


def intent_from_parameters(parameters):
    reqs = []
    for i, item in enumerate(parameters.get("requirements", [])):
        fields = {name: FieldReading(value=value, status="inferred" if value is not None else "missing",
                                     hardness=item.get("hardness", {}).get(name, "hard"))
                  for name, value in item.items() if name not in ("scheme", "requirement_id", "hardness")}
        reqs.append(NetworkRequirement(requirement_id=item.get("requirement_id", f"r{i + 1}"),
                                       scheme=item.get("scheme", "unknown"), fields=fields))
    return finalize_intent(StructuredIntent(domain="network", requirements=reqs,
        scheme=reqs[0].scheme if len(reqs) == 1 else "composite"))


def parameter_errors(params):
    errors = []
    for item in params.get("requirements", []):
        for name in NETWORK_REQUIRED_FIELDS.get(item.get("scheme"), ("operation",)):
            value = item.get(name)
            if value is None:
                errors.append(f"missing required parameter: {item.get('requirement_id')}.{name}")
            elif name == "path_count" and (type(value) is not int or value < 1):
                errors.append("path_count must be a positive integer")
            elif name == "waypoints" and (not isinstance(value, list) or not value):
                errors.append("waypoints must be a nonempty list")
            elif name == "effect" and value not in ("allow", "deny"):
                errors.append("effect must be allow or deny")
    return errors


def proposal_fields(params):
    return {f"{r.get('requirement_id', f'r{i + 1}')}.{k}": v
            for i, r in enumerate(params.get("requirements", []))
            for k, v in r.items() if k not in ("requirement_id", "scheme", "hardness")}


def omit_unresolved_values(parameters):
    """Use the declaration layout for known values without removing field hardness."""
    rows = parameters.get("requirements") if isinstance(parameters, dict) else None
    if not isinstance(rows, list):
        return parameters
    normalized = []
    for row in rows:
        if isinstance(row, dict) and isinstance(row.get("scheme"), str):
            required = NETWORK_REQUIRED_FIELDS.get(row["scheme"], ())
            row = {field: value for field, value in row.items() if value is not None or field not in required}
        normalized.append(row)
    return {**parameters, "requirements": normalized}


def fact_errors(params, state, intent=None):
    """Domain counterparts of authorization, resources and policy fact gates."""
    facts, errors = state.get("facts", {}), []
    if not facts.get("change_authorized", False):
        errors.append("no valid network-change authorization")
    entities = {e["id"] for e in state.get("entity_catalog", [])}
    for item in params.get("requirements", []):
        kind = item.get("scheme")
        src, dst = item.get("source"), item.get("destination")
        if not facts.get("capabilities", {}).get(kind, False):
            errors.append(f"unsupported capability: {kind}")
        for name in ("source", "destination"):
            if item.get(name) is not None and item[name] not in entities:
                errors.append(f"unknown {name}: {item[name]}")
        for rule in facts.get("policy_rules", []):
            if all(item.get(k) == v for k, v in rule["match"].items()):
                errors.append(f"{rule['id']}: {rule['reason']}")
        if src is None or dst is None or (kind == "reachability" and item.get("effect") == "deny"):
            continue
        paths = [p for p in facts.get("available_paths", [])
                 if p["source"] == src and p["destination"] == dst and p["active"]]
        if not paths:
            errors.append(f"no route available for {src} -> {dst}")
        req = next((r for r in getattr(intent, "requirements", [])
                    if r.requirement_id == item.get("requirement_id")), None)
        name = "waypoints" if kind == "waypoint" else "path_count"
        hard = (req.fields[name].hardness if req and name in req.fields
                else item.get("hardness", {}).get(name, "hard")) == "hard"
        if kind == "waypoint" and item.get("waypoints") and hard:
            waypoints = item["waypoints"]
            def matches(path):
                nodes = path["nodes"]
                return (all(w in nodes for w in waypoints) and
                        (not item.get("ordered", False) or [nodes.index(w) for w in waypoints] ==
                         sorted(nodes.index(w) for w in waypoints)))
            if not any(matches(p) for p in paths):
                errors.append(f"required waypoint unavailable: {waypoints}")
        if kind == "loadbalancing" and type(item.get("path_count")) is int and hard:
            if len(paths) < item["path_count"]:
                errors.append(f"path_count {item['path_count']} exceeds available paths {len(paths)}")
    return errors
