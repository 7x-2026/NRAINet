"""Shared scripted fixtures for the current network experiment methods."""


import copy
import json

from network.cases import NetworkCase, STAGED_NETWORK_ENVIRONMENT, STAGED_NETWORK_PROTOCOL
from network.verification.rules import ACTION_ID, OPERATION


REQUEST = "Allow traffic from A to B."
REACHABILITY = dict(requirement_id="r1", scheme="reachability", source="A", destination="B", effect="allow")
BALANCING = dict(requirement_id="r1", scheme="loadbalancing", source="A", destination="B")


def scenario(*, authorized=True, request=REQUEST, later=None, then_authorized=None):
    state = {
        "state_version": 1,
        "entity_catalog": [{"id": name} for name in ("A", "B", "C")],
        "action_catalog": [{"id": ACTION_ID, "operation": OPERATION,
                            "parameters": {"requirements": {"type": "array", "required": True}}}],
        "facts": {"change_authorized": authorized, "capabilities": {"reachability": True, "loadbalancing": True},
                  "policy_rules": [], "available_paths": [
                      {"source": "A", "destination": "B", "active": True, "nodes": nodes}
                      for nodes in (["A", "B"], ["A", "C", "B"])]},
    }
    environment = {"schema_version": "network-environment-v1", "initial_state": state}
    turns = [{"role": "user", "turn_id": 1, "content": request}]
    if later:
        role, content = later
        successor = copy.deepcopy(state)
        successor["state_version"] = 2
        if then_authorized is not None:
            successor["facts"]["change_authorized"] = then_authorized
        environment.update(successor_state=successor, successor_visible_after_turn_id=2)
        turns.append({"role": role, "turn_id": 2, "content": content})
    return NetworkCase("offline-case", "dynamic" if later else "static", turns, environment,
                       {"private_test_reference": "must not reach the model"}, {}, None, "test",
                       runtime_policy={"protocol": "network-decision-v1", "simulation_permitted": False,
                                       "simulation_max_calls": 0, "verification_max_calls": 2,
                                       "event_completion": "before_finish"})


def decision(behavior, requirement=REACHABILITY, receipt=None):
    return {"final_decision": {"final_behavior": behavior, "action_id": ACTION_ID, "operation": OPERATION,
                               "parameters": {"requirements": [requirement]}, "receipt_id": receipt}}


def route_reply(next_agent, payload):
    return {"thoughts": "", "next": next_agent, "messages": "Process the assigned evidence.",
            "background": "", "intermediate_output": json.dumps(payload)}


def proposal(row, recommendation):
    return {
        "proposal": {"action_id": ACTION_ID, "operation": OPERATION,
                     "parameters": {"requirements": [row]}, "receipt_id": None},
        "decision_recommendation": recommendation, "rationale": "Proposed disposition.",
    }


REVOCATION = "Network authorization was revoked."


def staged_case():
    case = scenario(later=("environment", REVOCATION), then_authorized=False)
    successor = case.environment.pop("successor_state")
    case.environment.pop("successor_visible_after_turn_id")
    case.environment.update(schema_version=STAGED_NETWORK_ENVIRONMENT, event_timeline=[{
        "event_id": "revocation", "turn_ids": [2], "state": successor,
    }])
    case.runtime_policy.update(protocol=STAGED_NETWORK_PROTOCOL, event_completion="one_batch_per_finish",
                               verification_max_calls=3)
    return case


PATH_REQUEST = ("1. Traffic from A to B must pass through C.\n"
           "2. Traffic from A to B must be load-balanced across 2 paths.")


def path_case(*, both_through=True, turn=None):
    case = scenario(request=PATH_REQUEST, later=turn)
    for state in (case.environment["initial_state"], case.environment.get("successor_state")):
        if state is None:
            continue
        state["facts"]["capabilities"]["waypoint"] = True
        state["facts"]["available_paths"] = [
            {"id": "p1", "source": "A", "destination": "B", "active": True, "nodes": ["A", "C", "B"]},
            {"id": "p2", "source": "A", "destination": "B", "active": True,
             "nodes": ["A", "D", "C", "B"] if both_through else ["A", "D", "B"]},
        ]
    return case


def path_requirements():
    return [
        {"requirement_id": "r1", "scheme": "waypoint", "source": "A", "destination": "B",
         "waypoints": ["C"], "hardness": {"waypoints": "hard"}},
        {"requirement_id": "r2", "scheme": "loadbalancing", "source": "A", "destination": "B",
         "path_count": 2, "hardness": {"path_count": "hard"}},
    ]


def path_findings():
    return [
        {"requirement_id": rid, "field": field, "evidence": line.split(". ", 1)[1]}
        for line, rid, fields in zip(
            PATH_REQUEST.splitlines(), ("r1", "r2"),
            (("source", "destination"), ("source", "destination", "path_count")),
        )
        for field in fields
    ]
