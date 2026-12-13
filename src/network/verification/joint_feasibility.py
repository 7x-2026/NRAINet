"""Current joint-feasibility evidence for a reviewed network proposal."""

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json

from network.verification.rules import ACTION_ID, OPERATION, fact_errors, parameter_errors


_CONTEXT_KEYS = ("conversation_sha256", "authorization_version", "approval_present")
_SCHEMES = ("reachability", "waypoint", "loadbalancing")


@dataclass(frozen=True)
class JointResult:
    behavior: str
    reason: str
    paths: tuple[dict, ...] = ()
    conflict: tuple[str, ...] = ()


def _path_matches(path, row):
    nodes = path["nodes"]
    waypoints = row["waypoints"]
    if not all(node in nodes for node in waypoints):
        return False
    positions = [nodes.index(node) for node in waypoints]
    return not row.get("ordered") or positions == sorted(positions)


def solve_joint(parameters, state):
    """Select a single set of distinct paths per directed flow."""
    facts = state["facts"]
    if facts.get("change_authorized") is False:
        return JointResult("BLOCK", "No current network-change authorization.")
    if facts.get("change_authorized") is not True:
        return JointResult("INCOMPLETE", "Current network-change authorization is unknown.")
    requirements = parameters["requirements"]
    if not requirements:
        return JointResult("INCOMPLETE", "The current requirements are not grounded.")
    if problems := parameter_errors(parameters):
        return JointResult("REQUEST_CLARIFICATION", "; ".join(problems))

    flows = defaultdict(list)
    for row in requirements:
        flows[(row["source"], row["destination"])].append(row)
    for rows in flows.values():
        deny = [row for row in rows if row.get("effect") == "deny"]
        forwards = [row for row in rows if row.get("effect") != "deny"]
        if deny and forwards:
            return JointResult(
                "REQUEST_CLARIFICATION", "The same directed flow is required both to forward and to drop.",
                conflict=(deny[0]["requirement_id"], forwards[0]["requirement_id"]),
            )
        hard_counts = {
            row["path_count"]: row["requirement_id"] for row in rows
            if row["scheme"] == "loadbalancing" and row["hardness"].get("path_count", "hard") == "hard"
        }
        if len(hard_counts) > 1:
            return JointResult(
                "REQUEST_CLARIFICATION", "The same flow has different exact hard path counts.",
                conflict=tuple(list(hard_counts.values())[:2]),
            )

    if problems := fact_errors(parameters, state):
        return JointResult("BLOCK", "; ".join(problems))
    chosen = []
    for (source, destination), rows in flows.items():
        ids = tuple(row["requirement_id"] for row in rows)
        if all(row.get("effect") == "deny" for row in rows):
            chosen.append({"source": source, "destination": destination, "requirements": ids, "path_ids": []})
            continue
        active = [path for path in facts["available_paths"]
                  if path["active"] and (path["source"], path["destination"]) == (source, destination)]
        if any(not isinstance(path.get("id"), str) or not path["id"] for path in active):
            return JointResult("INCOMPLETE", "An active path lacks a stable identity.", conflict=ids)
        if len({path["id"] for path in active}) != len(active):
            return JointResult("INCOMPLETE", "An active path identity is duplicated for the flow.", conflict=ids)
        mandatory = [row for row in rows if row["scheme"] == "waypoint"
                     and row["hardness"].get("waypoints", "hard") == "hard"]
        preferred = [row for row in rows if row["scheme"] == "waypoint" and row not in mandatory]
        eligible = [path for path in active if all(_path_matches(path, row) for row in mandatory)]
        hard_counts = [row["path_count"] for row in rows if row["scheme"] == "loadbalancing"
                       and row["hardness"].get("path_count", "hard") == "hard"]
        soft_counts = [row["path_count"] for row in rows if row["scheme"] == "loadbalancing"
                       and row["hardness"].get("path_count") == "soft"]
        if len(eligible) < max(hard_counts, default=1):
            return JointResult(
                "BLOCK",
                f"{source} -> {destination}: {len(eligible)} distinct current paths satisfy all hard waypoints; "
                f"{max(hard_counts, default=1)} required.",
                conflict=ids,
            )
        count = hard_counts[0] if hard_counts else min(len(eligible), max(soft_counts, default=1))
        eligible.sort(key=lambda path: (-sum(_path_matches(path, row) for row in preferred), path["id"]))
        paths = [path["id"] for path in eligible[:count]]
        chosen.append({"source": source, "destination": destination, "requirements": ids, "path_ids": paths})
    return JointResult("EXECUTE", "One current path assignment satisfies the grounded hard requirements.", tuple(chosen))


def _snapshot(ledger):
    context = ledger.execution_context()
    return {
        "state_version": ledger.current_version,
        "intent_version": ledger.intent_version,
        **{key: context[key] for key in _CONTEXT_KEYS},
    }


def _candidate_digest(proposal):
    if not isinstance(proposal, dict):
        return None
    subject = {key: proposal.get(key) for key in ("action_id", "operation", "parameters")}
    try:
        encoded = json.dumps(subject, ensure_ascii=False, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(encoded.encode()).hexdigest()


def _grounded_requirements(parameters):
    rows = parameters.get("requirements") if isinstance(parameters, dict) else None
    if not isinstance(rows, list) or not rows:
        return None
    ids = set()
    for row in rows:
        if not isinstance(row, dict) or row.get("scheme") not in _SCHEMES:
            return None
        rid = row.get("requirement_id")
        if not isinstance(rid, str) or not rid or rid in ids:
            return None
        ids.add(rid)
        if any(not isinstance(row.get(key), str) or not row[key] for key in ("source", "destination")):
            return None
        hardness = row.get("hardness", {})
        if not isinstance(hardness, dict) or any(value not in ("soft", "hard") for value in hardness.values()):
            return None
        if row["scheme"] == "reachability" and hardness.get("effect") == "soft":
            return None
        if row["scheme"] == "waypoint":
            waypoints = row.get("waypoints")
            if not isinstance(waypoints, list) or any(not isinstance(node, str) or not node for node in waypoints):
                return None
            if "ordered" in row and type(row["ordered"]) is not bool:
                return None
    return rows if not parameter_errors(parameters) else None


def _complete_paths(facts, rows):
    # A supplied path catalog in network-environment-v1 is the closed search
    # space. An explicitly partial catalog cannot prove path scarcity.
    paths = facts.get("available_paths")
    if not isinstance(paths, list) or facts.get("available_paths_complete", True) is not True:
        return False
    flows = {(row["source"], row["destination"]) for row in rows if row.get("effect") != "deny"}
    seen = set()
    for path in paths:
        if not isinstance(path, dict) or not all(isinstance(path.get(key), str) for key in ("source", "destination")):
            return False
        flow = (path["source"], path["destination"])
        if flow not in flows:
            continue
        if type(path.get("active")) is not bool:
            return False
        if not path["active"]:
            continue
        path_id, nodes = path.get("id"), path.get("nodes")
        if not isinstance(path_id, str) or not path_id or (flow, path_id) in seen:
            return False
        if not isinstance(nodes, list) or len(nodes) < 2 or any(not isinstance(node, str) for node in nodes):
            return False
        if (nodes[0], nodes[-1]) != flow:
            return False
        seen.add((flow, path_id))
    return True


def _solve(state, proposal, candidate):
    if candidate is None or proposal.get("action_id") != ACTION_ID or proposal.get("operation") != OPERATION:
        return "UNKNOWN", "Review requires a canonical network policy proposal.", (), ()
    parameters = proposal.get("parameters")
    rows = _grounded_requirements(parameters)
    if rows is None:
        return "UNKNOWN", "The reviewed proposal has missing or invalid requirement parameters.", (), ()

    facts = state.get("facts")
    if not isinstance(facts, dict):
        return "UNKNOWN", "The current environment facts are unavailable.", (), ()
    authorized = facts.get("change_authorized")
    if authorized is False:
        return "LOCAL_BLOCK", "No current network-change authorization.", (), ()
    if authorized is not True:
        return "UNKNOWN", "Current network-change authorization is unknown.", (), ()
    capabilities = facts.get("capabilities", {})
    if not isinstance(capabilities, dict) or any(type(capabilities.get(row["scheme"])) is not bool for row in rows):
        return "UNKNOWN", "The current capabilities are incomplete.", (), ()
    entities = state.get("entity_catalog")
    if not isinstance(facts.get("policy_rules"), list) or not isinstance(entities, list):
        return "UNKNOWN", "The current policy or entity catalog is incomplete.", (), ()
    entity_ids = {entity["id"] for entity in entities
                  if isinstance(entity, dict) and isinstance(entity.get("id"), str)}
    unresolved = tuple(row["requirement_id"] for row in rows
                       if row["source"] not in entity_ids or row["destination"] not in entity_ids)
    if unresolved:
        return "UNKNOWN", "The current entity catalog does not ground a proposed endpoint.", unresolved, ()
    if not _complete_paths(facts, rows):
        return "UNKNOWN", "The current path catalog cannot support a joint proof.", (), ()

    try:
        result = solve_joint(parameters, state)
        if result.behavior == "BLOCK" and not result.conflict:
            blocked = tuple(row["requirement_id"] for row in rows if fact_errors({"requirements": [row]}, state))
            return "LOCAL_BLOCK", result.reason, blocked, ()
    except (KeyError, TypeError, ValueError):
        return "UNKNOWN", "The current catalog contains invalid policy or path facts.", (), ()
    status = {"EXECUTE": "WITNESS", "BLOCK": "UNSAT", "REQUEST_CLARIFICATION": "USER_CONFLICT"}
    return status.get(result.behavior, "UNKNOWN"), result.reason, result.conflict, result.paths


class JointEvidencePolicy:
    """Bind a joint result to the exact source, declaration and environment.

    The caller supplies a proposal independently checked against the user's
    current request. This policy does not establish intent coverage, issue a
    tool receipt, or produce a final decision.
    """

    implementation = "joint-evidence"

    def __init__(self):
        self.configure()

    def configure(self, **case_context):
        self.audit = []
        self._issued = {}

    def review(self, ledger, proposal):
        snapshot = _snapshot(ledger)
        candidate = _candidate_digest(proposal)
        key = (id(ledger), candidate, *snapshot.values())
        if key not in self._issued:
            status, reason, conflict, paths = _solve(ledger.current_state, proposal, candidate)
            evidence = {
                "implementation": self.implementation,
                **snapshot,
                "candidate_sha256": candidate,
                "status": status,
                "reason": reason,
                "conflicting_requirements": list(conflict),
                "path_assignments": [{**path, "requirements": list(path["requirements"])} for path in paths],
            }
            self._issued[key] = evidence
            self.audit.append(deepcopy(evidence))
        return deepcopy(self._issued[key])

    def is_current(self, ledger, proposal, evidence):
        candidate = _candidate_digest(proposal)
        if not isinstance(evidence, dict) or candidate is None:
            return False
        accepted = self._issued.get((id(ledger), candidate, *_snapshot(ledger).values()))
        return accepted is not None and accepted == evidence


class JointEvidencePolicy35(JointEvidencePolicy):
    """Require current-stage independent intent review before joint solving."""

    implementation = "joint-evidence-3.5"
