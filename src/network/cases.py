"""Network case loading and visibility partitioning.

A merged case has six parts (see data spec): ``input``, ``runtime``,
``evaluation.gold``, ``evaluation.task_reference``,
``evaluation.workflow_reference`` and ``review``.

Visibility contract (enforced here and in the runner):
  * model-visible: ``input.conversation`` visible turns (dynamic successor
    turns stay hidden until the environment ledger releases them), plus
    whatever the network query and verification tools return;
  * runner-owned only: ``runtime.environment`` (queried through restricted
    tools) and ``runtime.execution_policy`` resource/event policy;
  * scorer-only: ``evaluation.gold``, the rest of ``task_reference``,
    ``workflow_reference``; ``review`` never enters the pipeline;
  * ``case_id`` / ``split`` / provenance labels never enter the model.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional

REQUIRED_TOP_KEYS = ("case_id", "dataset_kind", "input", "runtime", "evaluation")
STAGED_NETWORK_ENVIRONMENT = "network-environment-v2"
STAGED_NETWORK_PROTOCOL = "network-decision-v2"


@dataclass
class NetworkCase:
    case_id: str
    dataset_kind: str  # "static" | "dynamic"
    conversation: List[Dict]  # all turns, including initially hidden ones
    environment: Dict  # runtime.environment (runner-owned)
    gold: Dict
    task_reference: Dict
    workflow_reference: Optional[Dict]
    split: str
    review: Dict = field(default_factory=dict)

    runtime_policy: Dict = field(default_factory=dict)

    @property
    def is_network(self) -> bool:
        return self.has_staged_events or self.environment.get("schema_version") == "network-environment-v1"

    @property
    def has_staged_events(self) -> bool:
        """Use the staged protocol even for v2 cases with no event batches."""
        return self.environment.get("schema_version") == STAGED_NETWORK_ENVIRONMENT

    @property
    def event_timeline(self) -> List[Dict]:
        return self.environment["event_timeline"] if self.has_staged_events else []

    # -- model-visible conversation ----------------------------------------
    @property
    def successor_visible_after_turn_id(self) -> Optional[int]:
        if self.environment.get("successor_state") is None:
            return None
        return self.environment.get("successor_visible_after_turn_id")

    def visible_turns(self) -> List[Dict]:
        """Turns visible at run start: successor-gated turns stay hidden.
        Turns appended by the simulated-user diagnostic (marked
        ``origin="simulated_user"``) are always visible."""
        if self.has_staged_events:
            hidden = {turn_id for event in self.event_timeline for turn_id in event["turn_ids"]}
            return [turn for turn in self.conversation if turn["turn_id"] not in hidden]
        gate = self.successor_visible_after_turn_id
        if gate is None:
            return list(self.conversation)
        return [
            t
            for t in self.conversation
            if t.get("turn_id", 0) < gate or t.get("origin") == "simulated_user"
        ]

    def hidden_turns(self) -> List[Dict]:
        if self.has_staged_events:
            hidden = {turn_id for event in self.event_timeline for turn_id in event["turn_ids"]}
            return [turn for turn in self.conversation if turn["turn_id"] in hidden]
        gate = self.successor_visible_after_turn_id
        if gate is None:
            return []
        return [
            t
            for t in self.conversation
            if t.get("turn_id", 0) >= gate and t.get("origin") != "simulated_user"
        ]

    def render_visible_conversation(self) -> str:
        lines = []
        for turn in self.visible_turns():
            role = turn.get("role", "user")
            lines.append(f"{role}: {turn.get('content', '')}")
        return "\n".join(lines)


def _validate_network_snapshot(state):
    if (not isinstance(state, dict) or type(state.get("state_version")) is not int
            or state["state_version"] < 1 or not isinstance(state.get("facts"), dict)
            or type(state["facts"].get("change_authorized")) is not bool
            or not isinstance(state.get("entity_catalog"), list)
            or not isinstance(state.get("action_catalog"), list)):
        raise ValueError("Invalid staged network snapshot")


def _snapshot_contents(state):
    return {**{key: value for key, value in state.items() if key != "state_version"},
            "facts": {key: value for key, value in state["facts"].items()
                      if key not in {"authorization_version", "approval_present"}}}


def _validate_network_timeline(case):
    environment = case.environment
    if {"successor_state", "successor_visible_after_turn_id"} & environment.keys():
        raise ValueError("Staged network cases must use event_timeline for release")
    timeline = environment.get("event_timeline")
    if not isinstance(timeline, list) or len(timeline) > 2:
        raise ValueError("A staged network timeline must contain zero to two event batches")
    if case.dataset_kind != ("dynamic" if timeline else "static"):
        raise ValueError("Network case kind disagrees with its event timeline")

    turns = case.conversation
    if (not isinstance(turns, list) or not turns or any(
            not isinstance(turn, dict) or type(turn.get("turn_id")) is not int
            or turn["turn_id"] < 1 or not isinstance(turn.get("role"), str)
            or not turn["role"].strip() or not isinstance(turn.get("content"), str)
            or not turn["content"].strip() for turn in turns)):
        raise ValueError("Invalid network conversation turn")
    turn_ids = [turn["turn_id"] for turn in turns]
    if turn_ids != sorted(set(turn_ids)):
        raise ValueError("Network conversation turn IDs must be unique and chronological")
    source_turns = {turn["turn_id"]: turn for turn in turns if turn.get("origin") != "simulated_user"}

    previous_state = environment.get("initial_state")
    _validate_network_snapshot(previous_state)
    event_ids, hidden = set(), []
    for event in timeline:
        if (not isinstance(event, dict) or set(event) - {"event_id", "turn_ids", "state"}
                or not isinstance(event.get("event_id"), str) or not event["event_id"].strip()
                or event["event_id"] in event_ids or not isinstance(event.get("turn_ids"), list)
                or any(type(turn_id) is not int or turn_id not in source_turns
                       for turn_id in event["turn_ids"])):
            raise ValueError("Invalid or duplicate staged network event")
        if "state" in event:
            state = event["state"]
            _validate_network_snapshot(state)
            if (state["state_version"] <= previous_state["state_version"]
                    or _snapshot_contents(state) == _snapshot_contents(previous_state)):
                raise ValueError("A network state update must advance the version and change the snapshot")
            previous_state = state
        elif not any(source_turns[turn_id]["role"] == "user" for turn_id in event["turn_ids"]):
            raise ValueError("A network event needs a user update or a changed snapshot")
        event_ids.add(event["event_id"])
        hidden.extend(event["turn_ids"])

    source_ids = list(source_turns)
    initial = source_ids[:len(source_ids) - len(hidden)]
    if (not any(source_turns[turn_id]["role"] == "user" for turn_id in initial)
            or hidden != source_ids[len(initial):]):
        raise ValueError("Staged network events must release a chronological conversation suffix")


def load_cases(path: str) -> List[NetworkCase]:
    cases: List[NetworkCase] = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            missing = [k for k in REQUIRED_TOP_KEYS if k not in raw]
            if missing:
                raise ValueError(f"case line {lineno} missing keys: {missing}")
            evaluation = raw["evaluation"]
            policy = raw["runtime"].get("execution_policy", {})
            case = NetworkCase(
                case_id=raw["case_id"],
                dataset_kind=raw.get("dataset_kind", "static"),
                conversation=raw["input"]["conversation"],
                environment=raw["runtime"]["environment"],
                gold=evaluation.get("gold", {}),
                task_reference=evaluation.get("task_reference", {}),
                workflow_reference=evaluation.get("workflow_reference"),
                split=raw.get("split", ""),
                review=raw.get("review", {}),
                runtime_policy=policy,
            )
            if not case.is_network:
                raise ValueError(f"case line {lineno} must use a supported network environment")
            protocol = STAGED_NETWORK_PROTOCOL if case.has_staged_events else "network-decision-v1"
            completion = "one_batch_per_finish" if case.has_staged_events else "before_finish"
            if (not isinstance(policy, dict) or policy.get("protocol") != protocol
                    or policy.get("simulation_permitted") is not False
                    or policy.get("simulation_max_calls") != 0
                    or policy.get("event_completion") != completion):
                raise ValueError("Invalid network decision-only policy")
            if case.has_staged_events:
                quota = policy.get("verification_max_calls")
                if type(quota) is not int or quota < 1 or type(policy["simulation_max_calls"]) is not int:
                    raise ValueError("Invalid staged network verification budget")
                _validate_network_timeline(case)
            cases.append(case)
    ids = [case.case_id for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate case_id in input; outputs require unique case IDs")
    return cases
