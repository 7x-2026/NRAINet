"""Publish network snapshots and record read-only policy verification."""
import copy
import hashlib
import json

from network.cases import NetworkCase
from network.verification.rules import ACTION_ID, fact_errors, parameter_errors


_RUNTIME_BINDING_FIELDS = frozenset({
    "state_version", "intent_version", "authorization_version", "conversation_sha256",
})


class NetworkLedger:
    def __init__(self, case: NetworkCase, *, release_policy="on_first_engagement", reuse_rejected_verifications=False):
        if release_policy not in ("on_first_engagement", "disabled"):
            raise ValueError(f"unknown release_policy: {release_policy}")
        environment = case.environment
        self.release_policy = release_policy
        self.conversation_start_at = environment.get("conversation_start_at")
        self.timezone = environment.get("timezone")
        raw_initial_state = environment["initial_state"]
        self.initial_state = self._snapshot(raw_initial_state)
        self.current_state = self.initial_state
        successor = environment.get("successor_state")
        self._successor = self._snapshot(successor) if successor is not None else None
        self._chain_index = 0
        self.released_events = []
        self.state_transitions = []
        self.receipts = []
        self.tool_log = []
        self.intent_version = None
        self.before_verify = None
        self._initial_user_turns = [turn.get("content", "") for turn in case.visible_turns()
                                    if turn.get("role") == "user"]
        raw_binding = {"initial": raw_initial_state, "conversation": case.render_visible_conversation()}
        self._binding = hashlib.sha256(json.dumps(raw_binding, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
        hidden_turns = case.hidden_turns()
        self.has_staged_events = case.has_staged_events
        self.pending_events = []
        if self.has_staged_events:
            turns = {turn["turn_id"]: turn for turn in hidden_turns}
            self._stages = [
                {
                    "event_id": event["event_id"],
                    "turn_ids": list(event["turn_ids"]),
                    "events": [{"role": turns[turn_id]["role"], "content": turns[turn_id]["content"]}
                               for turn_id in event["turn_ids"]],
                    "state": self._snapshot(event["state"]) if "state" in event else None,
                }
                for event in case.event_timeline
            ]
        else:
            self.pending_events = [{"role": turn.get("role", "environment"), "content": turn.get("content", "")}
                                   for turn in hidden_turns]
        self.verification_max_calls = case.runtime_policy.get("verification_max_calls", 2)
        self.verification_calls = 0
        self._current_input_receipts = {} if self.has_staged_events and reuse_rejected_verifications else None
        self.hide_runtime_versions = False

    @staticmethod
    def _snapshot(source):
        state = copy.deepcopy(source)
        state["domain"] = "network"
        state["facts"]["approval_present"] = state["facts"]["change_authorized"]
        return state

    @property
    def stage_index(self):
        return self._chain_index if self.has_staged_events else None

    @property
    def chain_exhausted(self):
        if self.has_staged_events:
            return self.stage_index >= len(self._stages)
        return self._successor is None or self._chain_index > 0

    @property
    def current_version(self):
        return int(self.current_state.get("state_version", 1))

    def visible_user_turns(self):
        return self._initial_user_turns + [event.get("content", "") for event in self.released_events
                                           if event.get("role") == "user"]

    def execution_context(self):
        turns = self.visible_user_turns()
        facts = self.current_state["facts"]
        return {
            "conversation_sha256": hashlib.sha256(json.dumps(turns, ensure_ascii=False).encode()).hexdigest(),
            "authorization_version": facts.get("authorization_version", 1),
            "approval_present": bool(facts.get("approval_present", False)),
        }

    def release_next_stage(self):
        """Publish one batch atomically at the runner's decision checkpoint."""
        if not self.has_staged_events or self.release_policy == "disabled" or self.chain_exhausted:
            return None
        batch = self._stages[self.stage_index]
        previous = self.current_state
        previous_version = self.current_version
        if batch["state"] is not None:
            self.current_state = batch["state"]
        self.released_events.extend(copy.deepcopy(batch["events"]))
        self._chain_index += 1
        release = {
            "event_id": batch["event_id"],
            "turn_ids": list(batch["turn_ids"]),
            "events": copy.deepcopy(batch["events"]),
            "state_version": self.current_version,
            "previous_state_version": previous_version,
            "stage_index": self.stage_index,
        }
        self.state_transitions.append({
            **copy.deepcopy(release),
            "previous_facts": dict(previous["facts"]),
            "current_facts": dict(self.current_state["facts"]),
            "chain_exhausted": self.chain_exhausted,
        })
        return release

    def model_view(self, value, *, hide_versions=None):
        """Render network facts and evidence without their internal binding metadata."""
        hide = self.hide_runtime_versions if hide_versions is None else hide_versions
        if not hide:
            return value
        if isinstance(value, dict):
            return {key: self.model_view(item, hide_versions=True) for key, item in value.items()
                    if key not in _RUNTIME_BINDING_FIELDS}
        if isinstance(value, (list, tuple)):
            return [self.model_view(item, hide_versions=True) for item in value]
        return value

    def peek_catalog(self):
        return {"domain": "network", "state_version": self.current_version,
                "conversation_start_at": self.conversation_start_at, "timezone": self.timezone,
                "entity_catalog": self.current_state["entity_catalog"],
                "action_catalog": self.current_state["action_catalog"]}

    def _release_unstaged_successor(self):
        """Advance the v1 snapshot after the first query or verification result."""
        if self.has_staged_events or self.release_policy == "disabled" or self.chain_exhausted:
            return ""
        previous = self.current_state
        self.current_state = self._successor
        self._chain_index += 1
        self.state_transitions.append({
            "previous_facts": dict(previous["facts"]),
            "current_facts": dict(self.current_state["facts"]),
            "state_version": self.current_version,
            "events": [dict(event) for event in self.pending_events],
            "chain_exhausted": self.chain_exhausted,
        })
        self.released_events.extend(self.pending_events)
        self.pending_events = []
        return "\n".join([
            "", "!!! ENVIRONMENT EVENT RELEASED !!!",
            *(f"[{event['role']}] {event['content']}" for event in self.released_events),
            "The environment state has changed. Re-query the environment for fresh information before relying on earlier observations.",
        ])

    def environment_query(self, scope="current"):
        if scope not in ("current", "initial"):
            return "ERROR: scope must be current or initial"
        if scope == "initial" and (self.stage_index or self.current_version != self.initial_state["state_version"]):
            return "ERROR: initial state is stale; query current"
        state = self.initial_state if scope == "initial" else self.current_state
        payload = {**state, "conversation_start_at": self.conversation_start_at,
                   "timezone": self.timezone, "released_events": list(self.released_events)}
        entry = {"tool": "environment_query", "state_version": state["state_version"]}
        if self.has_staged_events:
            entry.update(stage_index=self.stage_index, scope=scope)
        self.tool_log.append(entry)
        return json.dumps(self.model_view(payload), ensure_ascii=False) + self._release_unstaged_successor()

    def _verification_binding(self, action_id, parameters, context):
        if self.has_staged_events:
            return json.dumps([self._binding, self.stage_index, self.current_version, self.intent_version,
                               context, action_id, parameters], sort_keys=True, ensure_ascii=False)
        return f"{self._binding}|{self.current_version}|{self.intent_version}|{parameters}"

    def _record_verification(self, receipt, *, cache_hit=False):
        entry = {"tool": "verify_network_policy", "state_version": self.current_version,
                 "receipt_id": receipt["receipt_id"], "result": receipt["status"]}
        if self.has_staged_events:
            entry["stage_index"] = self.stage_index
        if cache_hit:
            entry["cache_hit"] = True
        self.tool_log.append(entry)

    def verify(self, action_id, parameters):
        if self.before_verify:
            self.before_verify()
        context = self.execution_context()
        binding = None
        if self._current_input_receipts is not None:
            binding = self._verification_binding(action_id, parameters, context)
            existing = self._current_input_receipts.get(binding)
            if existing is not None:
                if existing["status"] == "REJECTED":
                    self._record_verification(existing, cache_hit=True)
                return json.dumps({"receipt": self.model_view(existing)})
        else:
            bound_context = context if self.has_staged_events else {"conversation_sha256": context["conversation_sha256"]}
            for existing in self.receipts:
                if (existing["status"] == "VERIFIED" and existing["action_id"] == action_id
                        and existing["parameters"] == parameters and existing["state_version"] == self.current_version
                        and existing.get("intent_version") == self.intent_version
                        and all(key in existing and existing[key] == value for key, value in bound_context.items())):
                    return json.dumps({"receipt": self.model_view(existing)})
        if self.verification_calls >= self.verification_max_calls:
            return "ERROR: network verification quota exhausted"
        if action_id != ACTION_ID:
            return "ERROR: unknown network action"
        self.verification_calls += 1
        errors = parameter_errors(parameters) + fact_errors(parameters, self.current_state)
        if binding is None:
            binding = self._verification_binding(action_id, parameters, context)
        receipt = {"domain": "network", "receipt_id": hashlib.sha256(binding.encode()).hexdigest()[:16],
            "action_id": action_id, "operation": "network_policy", "parameters": copy.deepcopy(parameters),
            "state_version": self.current_version, "intent_version": self.intent_version,
            "status": "REJECTED" if errors else "VERIFIED", "failure_reasons": errors, **context}
        self.receipts.append(receipt)
        if self._current_input_receipts is not None:
            self._current_input_receipts[binding] = receipt
        self._record_verification(receipt)
        return json.dumps({"receipt": self.model_view(receipt)}, ensure_ascii=False) + self._release_unstaged_successor()
