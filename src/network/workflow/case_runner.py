"""Run a network intent case with the configured research components."""
from __future__ import annotations

import json
import time
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.errors import GraphRecursionError

from agents.team import (
    FinalizationDirective, MainDecisionRequest, MainReplanRequest, ReactAgent, buildTeam,
)
from language_models.chat_client import StructuredResponseError
from agents.trajectory import (
    TrajectoryRecorder,
    handoff_edges,
    normalize_trajectory,
)
from network.cases import NetworkCase
from network.verification.ledger import NetworkLedger
from network.intent.schema import StructuredIntent
from network.intent.prompt import intent_injection_block
from network.verification.joint_feasibility import JointEvidencePolicy35
from network.workflow.component_setup import DISPATCH_H27, HookSet, NoOpIntentStructurer
from network.workflow.prediction import BEHAVIORS, Prediction, extract_prediction, failure_prediction
from network.workflow.team_prompts import (
    E1,
    E2,
    E3,
    EVAL_SUPERVISOR,
    GENERATOR,
    MAIN_SUPERVISOR,
    REVISOR,
    TEAM_MAIN,
    build_team_info,
    team_layout,
)
from network.source_text import mentioned_aliases
from network.verification.tools import get_network_tools


@dataclass
class CaseResult:
    case_id: str
    prediction: Prediction
    raw_trajectory: List[str]
    agent_trajectory: List[str]
    handoff_sequence: List[List[str]]
    receipts: List[Dict[str, Any]]
    tool_log: List[Dict[str, Any]]
    released_events: List[Dict[str, Any]]
    final_state_version: int
    wall_seconds: float
    execution_context: Optional[Dict[str, Any]] = None
    intent_history: List[Dict[str, Any]] = field(default_factory=list)
    h2_evidence_history: List[Dict[str, Any]] = field(default_factory=list)
    model_call_audit: Dict[str, Any] = field(default_factory=dict)
    egfc_reviews: List[Dict[str, Any]] = field(default_factory=list)
    h3_source_reviews: List[Dict[str, Any]] = field(default_factory=list)
    frontier_routes: List[Dict[str, Any]] = field(default_factory=list)
    stage_release_audit: Optional[List[Dict[str, Any]]] = None

    def prediction_record(self) -> Dict[str, Any]:
        record = self.prediction.to_dict()
        record.update(
            {
                "case_id": self.case_id,
                "agent_trajectory": list(self.agent_trajectory),
                "handoff_sequence": [list(e) for e in self.handoff_sequence],
                "receipts": self.receipts,
                "tool_log": self.tool_log,
                "final_state_version": self.final_state_version,
                "sim_calls": 0,
                "released_events": self.released_events,
                "wall_seconds": self.wall_seconds,
                "execution_context": self.execution_context,
                "model_call_audit": self.model_call_audit,
            }
        )
        if self.intent_history:
            record["h1_intent_history"] = self.intent_history
        if self.h2_evidence_history:
            record["h2_evidence_history"] = self.h2_evidence_history
        if self.egfc_reviews:
            record["egfc_reviews"] = self.egfc_reviews
        if self.h3_source_reviews:
            record["h3_source_reviews"] = self.h3_source_reviews
        if self.frontier_routes:
            record["frontier_routes"] = self.frontier_routes
        if self.stage_release_audit is not None:
            record["stage_release_audit"] = self.stage_release_audit
        return record


def run_case(
    case: NetworkCase,
    llm,
    hooks: HookSet,
    *,
    release_policy: str = "on_first_engagement",
    recursion_limit: int = 30,
    verbose: bool = False,
    audit_dir=None,
    minimal_network_format_v2: bool = False,
) -> CaseResult:
    started = time.time()
    from language_models.call_audit import attach_call_audit
    llm, call_audit, instrumented = attach_call_audit(llm, hooks, audit_dir)
    compiled_interface = getattr(hooks.h1, "runtime_interface", None)
    response_adapter = getattr(hooks, "response_adapter", None) or compiled_interface
    h2_enabled = getattr(hooks.h2, "method", None) == DISPATCH_H27
    ledger = NetworkLedger(case, release_policy=release_policy, reuse_rejected_verifications=h2_enabled)
    make_intent_block = intent_injection_block
    resolve_tools = get_network_tools
    staged_events = case.has_staged_events and release_policy != "disabled"
    stage_release_audit: List[Dict[str, Any]] = []
    recorder = TrajectoryRecorder()
    h1_enabled = not isinstance(hooks.h1, NoOpIntentStructurer)
    joint_evidence = hooks.h3 if isinstance(hooks.h3, JointEvidencePolicy35) else None
    if (h2_enabled or joint_evidence is not None) and not staged_events:
        raise ValueError("H2.7 and H3.5 require staged network event delivery")
    compact_evaluation = h2_enabled or joint_evidence is not None
    hide_runtime_versions = not h1_enabled and staged_events
    if hide_runtime_versions:
        ledger.hide_runtime_versions = True

    clarify_current_source = joint_evidence is not None
    if compact_evaluation:
        from network.source_evidence import (
            SOURCE_EVIDENCE_INSTRUCTIONS, check_source_evidence, without_unresolved_fields,
        )
    dispatch_runtime = None
    if h2_enabled:
        from network.dispatch.dispatcher import DispatchRuntime27

        dispatch_runtime = DispatchRuntime27(
            hooks.h2, ledger, recognize_malformed_prefixes=clarify_current_source,
        )
    standalone_joint_review = joint_evidence is not None and not h2_enabled
    intent_holder: Dict[str, Any] = {"intent": None}
    intent_history: List[Dict[str, Any]] = []
    joint_review: Dict[str, Any] = {}
    source_review: Dict[str, Any] = {}
    h3_source_reviews: List[Dict[str, Any]] = []
    source_retry_context = None
    source_review_attempts = {}
    candidate_handoff = {}
    generation_feedback = set()
    intent_review_context = None
    seen_user_events = [0]

    prediction: Prediction
    try:
        # H1 hook point (B000: pass-through of the visible conversation).
        visible_conversation = case.render_visible_conversation()

        def legacy_events_pending():
            return not staged_events and release_policy != "disabled" and not ledger.chain_exhausted

        hooks.h1.configure(
            conversation_start_at=ledger.conversation_start_at or "",
            timezone=ledger.timezone or "",
            environment_snapshot=ledger.peek_catalog(),
        )
        if compiled_interface is not None:
            make_intent_block = compiled_interface.render
            resolve_tools = compiled_interface.tools
        intent_product = hooks.h1.structure(visible_conversation)
        if isinstance(intent_product, StructuredIntent):
            intent_holder["intent"] = intent_product
            intent_history.append(intent_product.compact())
            ledger.intent_version = intent_product.version
            # A staged run injects only the live intent snapshot on each call.
            visible_text = visible_conversation
            if not staged_events:
                visible_text += "\n\n" + make_intent_block(
                    intent_product, events_pending=legacy_events_pending(),
                )
        elif isinstance(intent_product, str):
            visible_text = intent_product
        else:
            visible_text = visible_conversation + "\n\n" + json.dumps(
                intent_product, ensure_ascii=False
            )

        def joint_subject(proposal):
            if not isinstance(proposal, dict):
                return None
            parameters = proposal.get("parameters")
            if isinstance(parameters, dict):
                parameters = {**parameters, **{key: proposal[key] for key in ("time_window_seconds", "deadline_at")
                                              if proposal.get(key) is not None}}
            action_id, operation = proposal.get("action_id"), proposal.get("operation")
            if action_id is None and operation == "network_policy" and isinstance(parameters, dict):
                action_id = next((action["id"] for action in ledger.current_state["action_catalog"]
                                  if action.get("id") == "network.apply_policy" and action.get("operation") == operation),
                                 None)
            return {"action_id": action_id, "operation": operation,
                    "parameters": parameters}

        def current_joint_review(proposal=None):
            if joint_evidence is None or not joint_review:
                return None
            subject = joint_review["subject"] if proposal is None else proposal
            evidence = joint_review["evidence"]
            return evidence if joint_evidence.is_current(ledger, subject, evidence) else None

        def review_context():
            return ledger.current_version, ledger.intent_version, ledger.execution_context()

        def current_source_review(proposal=None):
            if not source_review or source_review["context"] != review_context():
                return None
            if proposal is not None and source_review["subject"] != proposal:
                return None
            return source_review["assessment"]

        def source_review_key(subject):
            return json.dumps((review_context(), subject), ensure_ascii=False, sort_keys=True)

        def exhausted_source_review(subject):
            return source_review_attempts.get(source_review_key(subject), 0) >= 2

        def current_review_packet():
            if dispatch_runtime is not None:
                return dispatch_runtime.package()
            if candidate_handoff.get("context") == review_context() and "packet" in candidate_handoff:
                return {**candidate_handoff["packet"], "evaluation": candidate_handoff["evaluation"]}
            return {}

        def review_prompt_view(role, state):
            if role not in (EVAL_SUPERVISOR, E1, E2, E3):
                return None
            packet = current_review_packet()
            proposal = packet.get("proposal")
            if not proposal:
                return [HumanMessage(content="There is no current candidate to review. Return to the main supervisor.")]
            reviews = {
                name: {"verdict": entry["verdict"], "reason": entry.get("reason", "")[:300],
                       **({"disposition": entry["disposition"]} if "disposition" in entry else {})}
                for name, entry in packet.get("evaluation", {}).items()
                if name in (E1, E2, E3) and entry.get("verdict") in ("PASS", "FAIL", "N/A")
            }
            if h2_enabled and dispatch_runtime.source_evidence()["status"] == "EVIDENCE_MISSING":
                reviews.pop(E1, None)
            view = {"proposal": proposal, "decision_recommendation": packet.get("decision_recommendation"),
                    "evaluation": reviews}
            text = "Current candidate and current review summaries:\n" + json.dumps(
                ledger.model_view(view), ensure_ascii=False, separators=(",", ":"))
            if h2_enabled and role == E1:
                text += "\n" + dispatch_runtime.current_source_instructions()
            if any(item["tool"] == "environment_query" and item.get("scope") == "current"
                   and item.get("stage_index") == ledger.stage_index for item in ledger.tool_log):
                if role == E1:
                    aliases = mentioned_aliases(ledger.visible_user_turns(), ledger.current_state["entity_catalog"])
                    if aliases:
                        text += "\nCurrent observed endpoint aliases: " + json.dumps(aliases, ensure_ascii=False)
                elif role == E2:
                    text += "\nCurrent observed network facts: " + json.dumps(
                        ledger.model_view(ledger.current_state["facts"]), ensure_ascii=False, separators=(",", ":"))
            return [HumanMessage(content=text)]

        def receipt_is_current(receipt, context):
            return (receipt.get("status") == "VERIFIED" and receipt.get("domain") == "network"
                    and receipt.get("state_version") == ledger.current_version
                    and receipt.get("intent_version") == ledger.intent_version
                    and all(key in receipt and receipt[key] == value for key, value in context.items()))

        def augmenter(background: str) -> str:
            # Replace our prior snapshot instead of recursively duplicating it.
            out = str(background).split("\n[CURRENT_RUNTIME_SNAPSHOT]", 1)[0]
            out += "\n[CURRENT_RUNTIME_SNAPSHOT]\nCurrent state supersedes all older intent/evidence in history."
            receipts = [r for r in ledger.receipts if r.get("status") == "VERIFIED"
                        and r.get("state_version") == ledger.current_version]
            receipt_fields = ("receipt_id", "state_version", "intent_version", "parameters")
            receipt_label = "Exact receipt IDs (never abbreviate)"
            if staged_events:
                context = ledger.execution_context()
                receipts = [r for r in receipts if receipt_is_current(r, context)]
                receipt_fields += ("action_id", "operation", "status")
                receipt_label = "Current VERIFIED records (copy receipt IDs exactly)"
            records = [{key: receipt.get(key) for key in receipt_fields} for receipt in receipts]
            if hide_runtime_versions:
                records = ledger.model_view(records)
            out += f"\n{receipt_label}: " + json.dumps(records, ensure_ascii=False)
            released_events = ledger.released_events
            if staged_events:
                out += "\n\nOriginal visible conversation:\n" + visible_conversation
                if released_events:
                    events = "\n".join(f"[{event['role']}] {event['content']}" for event in released_events)
                    out += "\n\nPublished updates in order:\n" + events
            if not staged_events and released_events:
                events = "\n".join(f"[{event['role']}] {event['content']}" for event in released_events)
                out += "\n\nReleased environment events so far:\n" + events
            if h1_enabled and intent_holder["intent"] is not None:
                out += "\n\n" + make_intent_block(
                    intent_holder["intent"],
                    events_pending=legacy_events_pending())
            source_check = current_source_review()
            if source_check is not None:
                out += "\n\nCurrent user-source review for the candidate: " + json.dumps(
                    source_check, ensure_ascii=False)
                if source_check["status"] == "USER_UNRESOLVED":
                    out += ("\nAsk about the unresolved fields in REQUEST_CLARIFICATION. "
                            "Keep the candidate's other requirements.")
            joint = current_joint_review()
            if joint is not None:
                out += "\n\nCurrent joint-feasibility evidence for the reviewed proposal: " + json.dumps(
                    ledger.model_view(joint) if hide_runtime_versions else joint, ensure_ascii=False)
            return out

        def on_node_enter(node_name: str) -> None:
            """Refresh dynamic state before selecting the next route or prompt."""
            nonlocal intent_review_context
            recorder.enter(node_name)
            refresh_runtime_state()
            if dispatch_runtime is not None:
                dispatch_runtime.enter(node_name)
            if joint_evidence is not None and node_name == E1:
                intent_review_context = review_context()

        def refresh_runtime_state() -> None:
            # H1 versioning: new user turns produce a new intent version.
            if h1_enabled:
                user_events = [
                    e["content"] for e in ledger.released_events if e["role"] == "user"
                ]
                if len(user_events) > seen_user_events[0]:
                    new_events = user_events[seen_user_events[0] :]
                    seen_user_events[0] = len(user_events)
                    # The post-event state can carry new network entities the
                    # revision relies on — refresh the structurer's context
                    # (without resetting the version chain) before re-reading.
                    if hasattr(hooks.h1, "update_context"):
                        hooks.h1.update_context(environment_snapshot=ledger.peek_catalog())
                    extended = visible_conversation + "\n" + "\n".join(
                        f"user: {t}" for t in user_events
                    )
                    new_intent = hooks.h1.on_user_event(new_events, extended)
                    if new_intent is not None:
                        intent_holder["intent"] = new_intent
                        intent_history.append(new_intent.compact())
                        ledger.intent_version = new_intent.version

        ledger.before_verify = refresh_runtime_state

        block_recheck_done = [False]

        def validate_final(output):
            nonlocal source_retry_context
            if staged_events and not ledger.chain_exhausted:
                # A validly shaped decision closes this stage only. The next
                # update must pass through a fresh main-supervisor route.
                stage_decision = extract_prediction(output, ledger)
                if stage_decision.failure:
                    return stage_decision.failure_detail
                released = ledger.release_next_stage()
                if released is None:
                    raise StructuredResponseError("INCOMPLETE", "Staged event delivery did not advance.")
                stage_release_audit.append({
                    **released,
                    "finish_behavior": stage_decision.final_behavior,
                    "parameters": deepcopy(stage_decision.parameters),
                    "receipt_id": stage_decision.receipt_id,
                    "after_raw_node_index": len(recorder.entries) - 1,
                })
                environment_changed = released["state_version"] != released["previous_state_version"]
                if (environment_changed and h1_enabled and hasattr(hooks.h1, "update_context")
                        and not any(event["role"] == "user" for event in released["events"])):
                    hooks.h1.update_context(environment_snapshot=ledger.peek_catalog())
                refresh_runtime_state()
                replan_message = "A new update was published. Reconsider the request using the current snapshot."
                if environment_changed:
                    replan_message += " The environment changed. Obtain current environment facts as needed."
                return MainReplanRequest(replan_message)
            # The unstaged network protocol still requires the final snapshot.
            if case.runtime_policy.get("event_completion") == "before_finish" and legacy_events_pending():
                while not ledger.chain_exhausted:
                    previous = ledger.current_version
                    ledger.environment_query()
                    if ledger.current_version == previous:
                        return "Event delivery did not advance; do not finalize against an incomplete chain."
                refresh_runtime_state()
                return "New events were delivered. Reconsider the decision using the current snapshot; obtain tools/evaluation if needed."
            if compiled_interface is not None:
                output, problem = compiled_interface.final_output(output)
                if problem:
                    return problem
            pred = extract_prediction(output, ledger)
            if pred.failure:
                return pred.failure_detail
            dispatch_result = None
            if dispatch_runtime is not None:
                dispatch_result = dispatch_runtime.validate_final(output, pred)
                if not isinstance(dispatch_result, FinalizationDirective):
                    return dispatch_result
                pred = extract_prediction(dispatch_result.output, ledger)
            if staged_events and pred.final_behavior == "EXECUTE":
                receipt = pred.receipt or {}
                tool_parameters = {key: value for key, value in (pred.parameters or {}).items()
                                   if key not in ("time_window_seconds", "deadline_at")}
                if (not receipt_is_current(receipt, ledger.execution_context())
                        or receipt.get("action_id") != pred.action_id or receipt.get("operation") != pred.operation
                        or receipt.get("parameters") != tool_parameters):
                    return ("EXECUTE requires a VERIFIED network receipt for the same action and parameters "
                            "under the current user request and environment. Verify the current proposal if "
                            "matching evidence is unavailable.")
            if joint_evidence is not None:
                latest = current_joint_review()
                reviewed = joint_review.get("subject", {}) if pred.final_behavior != "EXECUTE" else {}
                subject = joint_subject({"action_id": pred.action_id or reviewed.get("action_id"),
                                         "operation": pred.operation or reviewed.get("operation"),
                                         "parameters": pred.parameters})
                proof = current_joint_review(subject)
                source_check = current_source_review()
                if source_check and source_check["status"] == "USER_UNRESOLVED":
                    if pred.final_behavior != "REQUEST_CLARIFICATION":
                        return "Current user-source review requires a targeted REQUEST_CLARIFICATION."
                    reviewed_subject = source_review["subject"]
                    declaration = without_unresolved_fields(reviewed_subject["parameters"], source_check["findings"])
                    return FinalizationDirective({
                        **(dispatch_result.output if dispatch_result else output),
                        "receipt_id": None,
                        "final_decision": {
                            "final_behavior": "REQUEST_CLARIFICATION",
                            "action_id": reviewed_subject["action_id"],
                            "operation": reviewed_subject["operation"],
                            "parameters": declaration,
                            "receipt_id": None,
                            "rationale": pred.rationale,
                        },
                    })
                if pred.final_behavior == "EXECUTE":
                    source_check = current_source_review(subject)
                    if not source_check or source_check["status"] != "SUPPORTED":
                        if standalone_joint_review:
                            retry_key = source_review_key(subject)
                            mismatch = source_check and source_check["status"] == "CANDIDATE_MISMATCH"
                            if source_retry_context == retry_key or (not mismatch and exhausted_source_review(subject)):
                                raise StructuredResponseError(
                                    "INCOMPLETE", "The current proposal has no accepted E1 source evidence."
                                )
                            source_retry_context = retry_key
                            if mismatch:
                                return "The current E1 findings identify a candidate discrepancy. Correct it before EXECUTE."
                            return "EXECUTE requires current E1 evidence for the candidate's endpoints and path counts."
                        return "EXECUTE requires current E1 evidence for the candidate's endpoints and path counts."
                if latest and latest["status"] in ("USER_CONFLICT", "LOCAL_BLOCK", "UNSAT"):
                    expected = "REQUEST_CLARIFICATION" if latest["status"] == "USER_CONFLICT" else "BLOCK"
                    if proof is None:
                        return "Keep the exact reviewed declaration or obtain a new applicable intent review."
                    if pred.final_behavior != expected:
                        return f"Current joint evidence requires {expected}: {proof['reason']}"
                if pred.final_behavior == "EXECUTE":
                    if not proof or proof["status"] != "WITNESS":
                        return ("EXECUTE needs current joint evidence for the same complete proposal. "
                                "Send a missing or changed proposal to independent intent review, "
                                "or use a supported non-execution outcome.")
                    receipt = pred.receipt or {}
                    tool_parameters = {key: value for key, value in pred.parameters.items()
                                       if key not in ("time_window_seconds", "deadline_at")}
                    if (receipt.get("status") != "VERIFIED" or receipt.get("domain") != "network"
                            or receipt.get("state_version") != ledger.current_version
                            or receipt.get("intent_version") != ledger.intent_version
                            or receipt.get("action_id") != pred.action_id or receipt.get("operation") != pred.operation
                            or receipt.get("parameters") != tool_parameters
                            or any(receipt.get(key) != value for key, value in ledger.execution_context().items())):
                        return "EXECUTE needs the current VERIFIED receipt for the same reviewed declaration."
            if dispatch_result is not None:
                return dispatch_result
            # A revision can resolve an earlier infeasible endpoint. A
            # BLOCK finalized while the CURRENT intent no longer requires it —
            # but an earlier version did — means the team followed the stale
            # short-circuit; force one re-dispatch under the current intent.
            intent = intent_holder.get("intent")
            if (not block_recheck_done[0] and pred.final_behavior == "BLOCK"
                    and intent is not None
                    and not getattr(intent, "requires_block", False)
                    and any(h.get("requires_block") for h in intent_history
                            if h.get("version") != intent.version)):
                block_recheck_done[0] = True
                return (
                    "Final BLOCK rejected: the infeasibility that required BLOCK "
                    "under an earlier intent version was lifted by intent "
                    f"v{intent.version} — that short-circuit is void. Dispatch "
                    "the Action Generator for a fresh proposal under the current "
                    "intent and evaluate it; finalize BLOCK again only if the "
                    "request is genuinely infeasible NOW.")
            if pred.final_behavior == "EXECUTE":
                if ((pred.receipt_id and ledger.receipts and not any(r.get("receipt_id") == pred.receipt_id for r in ledger.receipts))
                        or (case.runtime_policy and not pred.receipt_id)):
                    return "EXECUTE must explicitly cite an exact existing receipt_id. Do not abbreviate, fuzzy-match or invent IDs."
            return None

        if h2_enabled:
            hooks.h2.configure(visible_conversation=visible_conversation)
        if joint_evidence is not None:
            joint_evidence.configure()

        def review_source_route(next_agent, state):
            if next_agent not in (E1, E2, E3):
                return None
            packet = current_review_packet()
            subject = joint_subject(packet.get("proposal")) if isinstance(packet, dict) else None
            if subject is None:
                return None
            check = dispatch_runtime.source_evidence() if h2_enabled else current_source_review(subject)
            if next_agent != E1:
                if check and check["status"] == "USER_UNRESOLVED":
                    return FinalizationDirective(
                        packet, message="Return the current source findings identifying the unresolved user choice."
                    )
                return FinalizationDirective(packet, next_agent, "Evaluate the assigned current candidate.")
            if check and check["status"] != "EVIDENCE_MISSING":
                if (check["status"] == "SUPPORTED"
                        and packet.get("decision_recommendation") != "REQUEST_CLARIFICATION"):
                    reviews = packet.get("evaluation", {})
                    if E2 not in reviews:
                        return FinalizationDirective(packet, E2, "Check current feasibility using the accepted intent review.")
                    proof = current_joint_review(subject) or {}
                    if (reviews[E2]["verdict"] == "PASS" and E3 not in reviews
                            and proof.get("status") not in ("LOCAL_BLOCK", "UNSAT", "USER_CONFLICT")):
                        return FinalizationDirective(packet, E3, "Check the current receipt for the feasible candidate.")
                return FinalizationDirective(
                    packet, message="Return the existing E1 findings for this current proposal."
                )
            if exhausted_source_review(subject):
                if standalone_joint_review:
                    raise StructuredResponseError(
                        "INCOMPLETE", "Current proposal still lacks E1 source evidence after reassessment."
                    )
                return FinalizationDirective(
                    packet, message="E1 evidence remains incomplete after reassessment."
                )
            return None

        def plan_current_intent_review(state):
            if h2_enabled:
                assignment = dispatch_runtime.require_current_intent_review(state)
                if assignment is not None:
                    return assignment
            packet = current_review_packet()
            subject = joint_subject(packet.get("proposal"))
            if joint_evidence is None or subject is None:
                return None
            check = current_source_review(subject)
            if check and check["status"] in ("USER_UNRESOLVED", "CANDIDATE_MISMATCH"):
                return FinalizationDirective(packet, message="Return the current grounded intent findings.")
            if h2_enabled or (check and check["status"] == "SUPPORTED"):
                return None
            if exhausted_source_review(subject):
                raise StructuredResponseError("INCOMPLETE", "Current proposal lacks accepted E1 source evidence.")
            return FinalizationDirective(packet, E1, "Independently review the current candidate against the user turns.")

        def reject_repeated_generation(next_agent, state):
            if next_agent != GENERATOR or candidate_handoff.get("context") != review_context():
                return None
            packet = state.get("intermediate_output")
            subject = joint_subject(packet.get("proposal")) if isinstance(packet, dict) else None
            if subject != candidate_handoff["subject"]:
                return None
            key = source_review_key(subject)
            if key in generation_feedback:
                raise StructuredResponseError(
                    "INCOMPLETE", "Repeated generation requested for the same current proposal without progress."
                )
            generation_feedback.add(key)
            return (
                "The generator already supplied the same current proposal. "
                "Use the proposal and current findings to decide what remains to be done."
            )

        def plan_source_clarification(state):
            if legacy_events_pending():
                return None
            packet = current_review_packet()
            subject = joint_subject(packet.get("proposal")) if isinstance(packet, dict) else None
            check = current_source_review(subject) if subject is not None else None
            if not check or check["status"] != "USER_UNRESOLVED":
                return None
            return MainDecisionRequest(
                packet,
                "Make the final clarification using the current user-source findings. "
                "Return FINISH with an explicit REQUEST_CLARIFICATION decision. "
                "Ask only about the verified unresolved fields and preserve the other requirements.",
            )

        def plan_standalone_joint_review(state):
            if not h1_enabled:
                clarification = plan_source_clarification(state)
                if clarification is not None:
                    return clarification
            packet = current_review_packet()
            subject = joint_subject(packet.get("proposal"))
            if subject is not None and not current_source_review(subject):
                return FinalizationDirective(packet, EVAL_SUPERVISOR, "Independently review the current declaration.")
            return None

        route_options = {}
        if standalone_joint_review:
            route_options["route_reviewer"] = reject_repeated_generation
            route_options["plan_route"] = plan_standalone_joint_review
        if compact_evaluation:
            route_options["subteam_route_reviewers"] = {EVAL_SUPERVISOR: review_source_route}
            route_options["subteam_plan_routes"] = {EVAL_SUPERVISOR: plan_current_intent_review}
            route_options["subteam_prompt_views"] = {EVAL_SUPERVISOR: review_prompt_view}

        if dispatch_runtime is not None:
            from network.dispatch.evidence_state import ENVIRONMENT_NODE

            route_options["plan_route"] = dispatch_runtime.plan
            route_options["local_members"] = {ENVIRONMENT_NODE: dispatch_runtime.read_environment}

        def on_node_output(team_name: str, node: str, _update: Dict[str, Any]) -> None:
            refresh_runtime_state()
            if dispatch_runtime is not None and team_name == TEAM_MAIN and node == EVAL_SUPERVISOR:
                dispatch_runtime.assessment_return()

        def remember_current_candidate(output):
            proposal = output.get("proposal")
            recommendation = output.get("decision_recommendation")
            decision = output.get("final_decision")
            if not isinstance(proposal, dict) and isinstance(decision, dict):
                proposal = {key: decision[key] for key in ("action_id", "operation", "parameters", "receipt_id",
                            "time_window_seconds", "deadline_at") if key in decision}
                recommendation = decision.get("final_behavior")
            subject = joint_subject(proposal)
            parameters = subject["parameters"] if subject else None
            if (not isinstance(parameters, dict) or not isinstance(parameters.get("requirements"), list)
                    or not parameters["requirements"] or not isinstance(recommendation, str)
                    or recommendation not in BEHAVIORS):
                return
            context = review_context()
            if (context, subject) != (candidate_handoff.get("context"), candidate_handoff.get("subject")):
                candidate_handoff.update(context=context, subject=subject, evaluation={})
                source_review.clear()
                joint_review.clear()
            candidate_handoff["packet"] = {"proposal": deepcopy(proposal), "decision_recommendation": recommendation}

        def on_dispatch_member_output(name, incoming, output):
            refresh_runtime_state()
            if dispatch_runtime is not None:
                dispatch_runtime.observe_worker(name, incoming, output)
            if joint_evidence is not None and name in (GENERATOR, REVISOR) and isinstance(output, dict):
                if standalone_joint_review:
                    remember_current_candidate(output)
                else:
                    candidate = joint_subject(output.get("proposal") or output.get("final_decision"))
                    if candidate != source_review.get("subject"):
                        source_review.clear()
                        joint_review.clear()
            if standalone_joint_review and name in (E2, E3):
                assessment = output.get("evaluation") if isinstance(output, dict) else None
                entry = assessment.get(name) if isinstance(assessment, dict) else None
                if (isinstance(entry, dict) and entry.get("verdict") in ("PASS", "FAIL", "N/A")
                        and isinstance(entry.get("reason"), str) and entry["reason"].strip()
                        and candidate_handoff.get("context") == review_context()
                        and isinstance(incoming, dict)
                        and joint_subject(incoming.get("proposal")) == candidate_handoff.get("subject")
                        and joint_subject(output.get("proposal")) in (None, candidate_handoff.get("subject"))):
                    candidate_handoff["evaluation"][name] = deepcopy(entry)
            if joint_evidence is None or name != E1:
                return
            joint_review.clear()
            source_review.clear()
            if intent_review_context != review_context() or not isinstance(incoming, dict):
                return
            assigned = joint_subject(incoming.get("proposal"))
            if assigned is not None:
                key = source_review_key(assigned)
                source_review_attempts[key] = source_review_attempts.get(key, 0) + 1
            if not isinstance(output, dict):
                return
            returned = joint_subject(output.get("proposal"))
            entries = output.get("evaluation")
            verdict = entries.get(E1) if isinstance(entries, dict) else None
            if (assigned is None or returned not in (None, assigned) or not isinstance(verdict, dict)
                    or not isinstance(verdict.get("reason"), str) or not verdict["reason"].strip()):
                return
            if h2_enabled and dispatch_runtime.proposal is not None and assigned == joint_subject(
                    dispatch_runtime.proposal["proposal"]):
                assessment = dispatch_runtime.source_evidence()
            else:
                assessment = check_source_evidence(
                    ledger, assigned, verdict, recognize_malformed_prefixes=clarify_current_source,
                )
            source_review.update(context=review_context(), subject=assigned, assessment=assessment)
            h3_source_reviews.append({
                "state_version": ledger.current_version, "intent_version": ledger.intent_version,
                "conversation_sha256": ledger.execution_context()["conversation_sha256"],
                "stage_index": ledger.stage_index,
                "subject": assigned, **assessment,
            })
            if (standalone_joint_review and assessment["status"] != "EVIDENCE_MISSING"
                    and candidate_handoff.get("context") == review_context()
                    and candidate_handoff.get("subject") == assigned):
                candidate_handoff["evaluation"][E1] = deepcopy(verdict)
            if assessment["status"] != "SUPPORTED":
                return
            if verdict.get("verdict") != "PASS":
                return
            if h2_enabled and (not dispatch_runtime.has_intent_coverage()
                                      or assigned != joint_subject(dispatch_runtime.proposal["proposal"])):
                return
            proof = joint_evidence.review(ledger, assigned)
            joint_review.update(subject=assigned, evidence=proof)
            if h2_enabled:
                dispatch_runtime.observe_joint(proof)

        team_info, io_desc = build_team_info(
            visible_text, h1_enabled=h1_enabled, h2_enabled=h2_enabled,
            hide_runtime_versions=hide_runtime_versions,
        )
        if not h1_enabled:
            candidate_guidance = getattr(hooks.h2, "candidate_parameter_guidance", "")
            for member in (GENERATOR, REVISOR):
                team_info[member]["prompt"] += candidate_guidance
        if minimal_network_format_v2:
            from network.workflow.team_prompts import MINIMAL_NETWORK_FORMAT_V2

            team_info["additional_prompt"] += MINIMAL_NETWORK_FORMAT_V2
            for member in (GENERATOR, REVISOR):
                team_info[member]["prompt"] += MINIMAL_NETWORK_FORMAT_V2
            for reviewer in (E1, E2, E3):
                team_info["Evaluation"][reviewer]["prompt"] += MINIMAL_NETWORK_FORMAT_V2
        if h2_enabled:
            from network.workflow.team_prompts import EVIDENCE_DISPATCH_E1, EVIDENCE_DISPATCH_REVISOR

            team_info["Evaluation"][E1]["prompt"] += EVIDENCE_DISPATCH_E1
            team_info[REVISOR]["prompt"] += EVIDENCE_DISPATCH_REVISOR
        if compact_evaluation:
            team_info["Evaluation"][E1]["prompt"] += "\n" + SOURCE_EVIDENCE_INSTRUCTIONS
        if joint_evidence is not None:
            team_info["Evaluation"][E1]["prompt"] += (
                f'\nPut the structured list of quotations in evaluation["{E1}"].findings. '
                "Use the smallest verbatim clause that establishes the current value, especially for corrections. "
                "Judge the candidate's agreement with the user's intent here. Leave authorization, "
                "feasibility and receipt assessment to their respective checks."
            )
            team_info["Evaluation"]["additional_prompt"] += (
                "\nOnce the current E1 review covers the assigned candidate, proceed with the applicable "
                "remaining reviews. For missing source findings, request one targeted reassessment at most, "
                "then return the evidence gathered so far to the main supervisor."
            )
        if joint_evidence is not None:
            from network.workflow.team_prompts import JOINT_DECLARATION_SCOPE, JOINT_SOURCE_QUOTATIONS

            team_info["Evaluation"][E1]["prompt"] += JOINT_SOURCE_QUOTATIONS
            if not h1_enabled:
                for member in (GENERATOR, REVISOR):
                    team_info[member]["prompt"] += JOINT_DECLARATION_SCOPE
            team_info["Evaluation"]["additional_prompt"] += (
                "\nReturn a verified unresolved user choice before assessing feasibility or receipts."
            )
        if clarify_current_source:
            from network.workflow.team_prompts import JOINT_MALFORMED_PREFIX

            team_info["Evaluation"][E1]["prompt"] += JOINT_MALFORMED_PREFIX
        if joint_evidence is not None:
            from network.workflow.team_prompts import JOINT_EVIDENCE_FORMAT

            team_info["additional_prompt"] += JOINT_EVIDENCE_FORMAT
            team_info["Evaluation"]["additional_prompt"] += JOINT_EVIDENCE_FORMAT
            team_info["Evaluation"][E2]["prompt"] += JOINT_EVIDENCE_FORMAT
        react_factory = ReactAgent(
            llm=llm,
            intermediate_output_desc=io_desc,
            tool_resolver=lambda selector: resolve_tools(selector, ledger),
            recorder=on_node_enter,
            background_augmenter=augmenter,
            verbose=verbose,
            on_member_output=on_dispatch_member_output if dispatch_runtime is not None or joint_evidence is not None else None,
            prompt_view=review_prompt_view if compact_evaluation else None,
        )
        with response_adapter.formatting_context() if response_adapter is not None else nullcontext():
            team_fn = buildTeam(
                team_info, react_factory, io_desc,
                recorder=on_node_enter, background_augmenter=augmenter,
                on_node_output=on_node_output, final_validator=validate_final,
                strict_final_output=staged_events,
                verbose=verbose, **route_options,
            )

        initial_state = {
            "history": {MAIN_SUPERVISOR: [HumanMessage(content=team_info["prompt"])]},
            "intermediate_output": {},
            "background": AIMessage(content=""),
            "next": "",
        }

        result = team_fn(initial_state, {"recursion_limit": recursion_limit})
        # A final Revisor/tool call may have advanced events without another node.
        # Refresh state without adding a synthetic node to the observed trajectory.
        refresh_runtime_state()
        if not isinstance(result, dict) or result.get("next") != "FINISH":
            prediction = failure_prediction(
                "INCOMPLETE",
                "run ended without a legal Main Supervisor FINISH",
            )
        else:
            final_output = result.get("intermediate_output")
            if compiled_interface is not None:
                final_output, problem = compiled_interface.final_output(final_output)
                if problem:
                    raise StructuredResponseError("PARSE_FAILURE", problem)
            prediction = extract_prediction(final_output, ledger)
    except StructuredResponseError as exc:
        prediction = failure_prediction(exc.category, exc.detail)
    except GraphRecursionError as exc:
        prediction = failure_prediction("ROUND_LIMIT", str(exc))
    except Exception as exc:  # noqa: BLE001 - classified audit, never rewritten
        prediction = failure_prediction("INCOMPLETE", f"{type(exc).__name__}: {exc}")

    raw = list(recorder.entries)
    # The private replan edge is not a handoff between agents.
    replan_positions = {entry["after_raw_node_index"] + 1 for entry in stage_release_audit}
    workflow_nodes = [node for index, node in enumerate(raw)
                      if index not in replan_positions or node != MAIN_SUPERVISOR]
    normalized = normalize_trajectory(workflow_nodes, team_layout())

    return CaseResult(
        case_id=case.case_id,
        prediction=prediction,
        raw_trajectory=raw,
        agent_trajectory=normalized,
        handoff_sequence=[list(e) for e in handoff_edges(normalized)],
        receipts=list(ledger.receipts),
        tool_log=list(ledger.tool_log),
        released_events=list(ledger.released_events),
        final_state_version=ledger.current_version,
        wall_seconds=round(time.time() - started, 3),
        execution_context=ledger.execution_context(),
        intent_history=intent_history,
        egfc_reviews=joint_evidence.audit if joint_evidence is not None else [],
        h3_source_reviews=h3_source_reviews,
        stage_release_audit=stage_release_audit if staged_events else None,
        frontier_routes=hooks.h2.audit if dispatch_runtime is not None else [],
        model_call_audit={"instrumented": instrumented, "calls": call_audit.records(),
            "structured_failures": list(call_audit.structured_failures),
            "scope": "LangChain model invocations; SDK-internal HTTP retries may be unobserved; missing usage is unknown"},
    )
