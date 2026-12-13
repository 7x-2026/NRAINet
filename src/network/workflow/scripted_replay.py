"""Label-aware SCRIPTED replay for plumbing validation only, never model scores."""
import ast
import json
from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage, BaseMessage
from language_models.chat_client import ScriptedChatModel
from agents.trajectory import TeamLayout
from network.workflow.team_prompts import GENERATOR, REVISOR, E1, E2, E3, EVAL_MEMBERS, MAIN_SUPERVISOR, EVAL_SUPERVISOR, team_layout
from network.verification.rules import ACTION_ID, OPERATION, intent_parameters
from network.intent.schema import StructuredIntent


def derive_supervisor_queues(legal_trajectory: List[str], layout: Optional[TeamLayout] = None):
    """Expand a normalized legal trajectory into per-supervisor routing queues.

    Every supervisor entry in the trajectory is one invocation deciding the
    next node; every collapsed intra-team hop (leaf member -> member of the
    same team) implies one extra invocation of that team's supervisor.
    """
    layout = layout or team_layout()
    queues: Dict[str, List[str]] = {sup: [] for sup in layout.supervisors}
    for i, node in enumerate(legal_trajectory):
        if i > 0:
            prev = legal_trajectory[i - 1]
            for sup, members in layout.supervisors.items():
                if (
                    prev != sup
                    and node != sup
                    and prev in members
                    and node in members
                    and prev in layout.leaf_members
                ):
                    queues[sup].append(node)
        if node in layout.supervisors:
            nxt = legal_trajectory[i + 1] if i + 1 < len(legal_trajectory) else None
            if node == MAIN_SUPERVISOR:
                queues[node].append(nxt if nxt else "FINISH")
            else:
                queues[node].append(nxt if nxt else MAIN_SUPERVISOR)
    return queues


def _parse_dict_prefix(text: str) -> Optional[Dict[str, Any]]:
    """Parse a leading ``{...}`` (balanced braces) from text, tolerating
    trailing content; try JSON first, then Python literal syntax."""
    text = text.strip()
    if not text.startswith("{"):
        return None
    depth = 0
    for i, ch in enumerate(text):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = text[: i + 1]
                for parser in (json.loads, ast.literal_eval):
                    try:
                        obj = parser(candidate)
                    except Exception:
                        continue
                    if isinstance(obj, dict):
                        return obj
                return None
    return None


def _last_embedded_output(messages: List[BaseMessage]) -> Dict[str, Any]:
    """Parse the most recent ``Final Output: {...}`` payload from history."""
    best: Optional[Dict[str, Any]] = None
    for msg in messages:
        content = getattr(msg, "content", "")
        if not isinstance(content, str):
            continue
        marker = "Final Output:"
        start = 0
        while True:
            pos = content.find(marker, start)
            if pos == -1:
                break
            obj = _parse_dict_prefix(content[pos + len(marker):])
            if obj is not None:
                best = obj
            start = pos + len(marker)
    return best or {}


def build_network_replay(case, *, shared_member_transport=False):
    if case.has_staged_events:
        return build_staged_replay(case, shared_member_transport=shared_member_transport)
    trajectory = [MAIN_SUPERVISOR, GENERATOR, EVAL_SUPERVISOR, E1, E2, E3,
                  EVAL_SUPERVISOR, MAIN_SUPERVISOR, REVISOR,
                  EVAL_SUPERVISOR, E1, E2, E3, EVAL_SUPERVISOR, MAIN_SUPERVISOR]
    queues = derive_supervisor_queues(trajectory)
    dynamic = case.dataset_kind == "dynamic"
    behavior = case.gold["expected_behavior"]
    final_params = dict(case.task_reference["requested_action_contract"])

    def member_output(role, messages):
        if role == GENERATOR:
            receipt_id = None
            for message in reversed(messages):
                if getattr(message, "name", None) == "verify_network_policy":
                    receipt = json.loads(message.content).get("receipt", {})
                    if receipt.get("status") == "VERIFIED":
                        receipt_id = receipt.get("receipt_id")
                        break
            return {"proposal": {"operation": OPERATION, "action_id": ACTION_ID if behavior == "EXECUTE" else None,
                                  "parameters": final_params, "receipt_id": receipt_id},
                    "decision_recommendation": behavior, "rationale": "label-aware scripted validation only"}
        base = _last_embedded_output(messages)
        if role in EVAL_MEMBERS:
            evaluation = dict(base.get("evaluation", {}))
            evaluation[role] = {"verdict": "PASS", "score": 10, "reason": "scripted validation"}
            return {**base, "evaluation": evaluation}
        if role == REVISOR:
            return {**base, "final_decision": {**base["proposal"], "final_behavior": behavior,
                                               "rationale": "scripted validation only"}}
        raise ValueError(role)

    def responder(role, idx, messages, mode):
        if mode == "structured":
            if role in (MAIN_SUPERVISOR, EVAL_SUPERVISOR):
                return {"thoughts": "scripted validation route", "next": queues[role][min(idx, len(queues[role]) - 1)],
                        "messages": "Evaluate the current network proposal", "intermediate_output": "{{}}",
                        "background": "scripted validation"}
            return {"intermediate_output": json.dumps(member_output(role, messages))}
        contacts = (2 if dynamic else 1) if role == GENERATOR else (1 if role in (E2, E3) else 0)
        if idx < contacts:
            return AIMessage(content="", tool_calls=[{"name": "environment_query", "args": {"scope": "current"},
                                                       "id": f"network_{role}_{idx}", "type": "tool_call"}])
        if role == GENERATOR and idx == contacts and behavior == "EXECUTE":
            return AIMessage(content="", tool_calls=[{"name": "verify_network_policy",
                "args": {"action_id": ACTION_ID, "parameters": json.dumps(final_params)},
                "id": "network_verify", "type": "tool_call"}])
        if shared_member_transport:
            return AIMessage(content=json.dumps(member_output(role, messages)))
        return AIMessage(content="Network decision report complete.")
    return ScriptedChatModel(responder=responder)


def build_staged_replay(case, *, shared_member_transport=False):
    """Exercise real stage transitions with labeled proposals in offline mode."""
    stages = case.gold["intent_stages"]
    stage_index = 0
    decisions = {}
    contacts = 0

    def member_output(messages, behavior, parameters):
        receipt_id = None
        for message in reversed(messages):
            if getattr(message, "name", None) != "verify_network_policy":
                continue
            data = json.loads(message.content).get("receipt", {})
            if data.get("status") == "VERIFIED":
                receipt_id = data["receipt_id"]
            break
        decision = {"final_behavior": behavior, "action_id": ACTION_ID if behavior == "EXECUTE" else None,
                    "operation": OPERATION, "parameters": parameters, "receipt_id": receipt_id,
                    "rationale": "label-aware scripted validation only"}
        decisions[stage_index] = decision
        return json.dumps({"proposal": decision, "decision_recommendation": behavior}, ensure_ascii=False)

    def responder(role, idx, messages, mode):
        nonlocal stage_index, contacts
        stage = stages[stage_index]
        intent = stage["intent"]
        behavior = stage["expected_behavior"]
        if role == MAIN_SUPERVISOR:
            decision = decisions.get(stage_index)
            if decision is None:
                return {"thoughts": "scripted validation route", "next": GENERATOR,
                        "messages": "Read the current environment and evaluate the current requirements.",
                        "intermediate_output": "{{}}", "background": "scripted validation"}
            stage_index = min(stage_index + 1, len(stages) - 1)
            contacts = 0
            return {"thoughts": "scripted stage checkpoint", "next": "FINISH",
                    "messages": "Submit the current decision.", "background": "scripted validation",
                    "intermediate_output": json.dumps({"final_decision": decision}, ensure_ascii=False)}
        if role != GENERATOR:
            raise ValueError(role)

        if stage_index == len(stages) - 1:
            parameters = case.task_reference["requested_action_contract"]
        else:
            parameters = intent_parameters(StructuredIntent.model_validate(intent))
        if mode == "structured":
            return {"intermediate_output": member_output(messages, behavior, parameters)}
        contacts += 1
        if contacts == 1:
            tool, args = "environment_query", {"scope": "current"}
        elif contacts == 2 and behavior == "EXECUTE":
            tool, args = "verify_network_policy", {"action_id": ACTION_ID, "parameters": json.dumps(parameters)}
        else:
            if shared_member_transport:
                return AIMessage(content=member_output(messages, behavior, parameters))
            return AIMessage(content="Network stage report complete.")
        return AIMessage(content="", tool_calls=[{"name": tool, "args": args, "type": "tool_call",
                                                    "id": f"network_stage_{stage_index}_{contacts}"}])

    return ScriptedChatModel(responder=responder)
