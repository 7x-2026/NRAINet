"""Bind worker evidence to the proposal and snapshot before exposing readiness."""
from copy import deepcopy

from langchain_core.messages import AIMessage

from agents.team import FinalizationDirective
from network.workflow.prediction import BEHAVIORS
from network.workflow.team_prompts import E1, E2, E3, EVAL_MEMBERS, GENERATOR, REVISOR
from network.intent.compiled_interface import digest

ENVIRONMENT_NODE = "Read Current Environment"
PROPOSAL_FIELDS = ("action_id", "operation", "parameters", "receipt_id",
                   "time_window_seconds", "deadline_at")


def _subject(proposal):
    return {key: proposal.get(key) for key in PROPOSAL_FIELDS if key != "receipt_id"}


def _worker_proposal(output, revision):
    if not isinstance(output, dict):
        return None
    decision = output.get("final_decision") if revision else None
    if isinstance(decision, dict):
        proposal = {key: decision[key] for key in PROPOSAL_FIELDS if key in decision}
        recommendation = decision.get("final_behavior")
        reason = decision.get("rationale")
    else:
        proposal = output.get("proposal")
        recommendation = output.get("decision_recommendation")
        reason = output.get("rationale")
    if not isinstance(proposal, dict) or not isinstance(recommendation, str) or recommendation not in BEHAVIORS:
        return None
    parameters = proposal.get("parameters")
    if not isinstance(parameters, dict) or not isinstance(parameters.get("requirements"), list):
        return None
    return {"proposal": deepcopy(proposal), "decision_recommendation": recommendation, "rationale": reason}


class DispatchRuntime:
    def __init__(self, planner, ledger):
        self.planner = planner
        self.ledger = ledger
        self.context = None
        self.entered = {}
        self._sync()

    def _sync(self):
        current = {
            **self.ledger.execution_context(),
            "state_version": self.ledger.current_version,
            "intent_version": self.ledger.intent_version,
        }
        if current != self.context:
            self.context = current
            self.proposal = None
            self.candidate = None
            self.reviews = {}
            self.assessment_returned = False
            self.decision_requested = None
        return digest(current)

    def enter(self, node):
        self.entered[node] = self._sync()

    def read_environment(self, state):
        self.ledger.environment_query()
        return {"messages": AIMessage(content="Current environment queried.", name="Environment_Query")}

    def _uses_staged_events(self):
        return getattr(self.ledger, "has_staged_events", False) and self.ledger.release_policy != "disabled"

    def _log(self, event, **details):
        self.planner.audit.append({"event": event, **self.context, "candidate": self.candidate, **details})

    def observe_worker(self, name, incoming, output):
        current = self._sync()
        if self.entered.get(name) != current:
            self._log("discard_stale_worker_output", worker=name)
            return
        if name in (GENERATOR, REVISOR):
            proposal = _worker_proposal(output, revision=name == REVISOR)
            if proposal is None:
                self._log("unaccepted_proposal", worker=name)
                return
            candidate = digest([_subject(proposal["proposal"]), proposal["decision_recommendation"]])
            if candidate != self.candidate:
                self.reviews = {}
                self.assessment_returned = False
            self.proposal, self.candidate = proposal, candidate
            self._log("accepted_proposal", worker=name)
        elif name in EVAL_MEMBERS and self.proposal is not None:
            self._record_review(name, incoming, output)

    def _record_review(self, name, incoming, output):
        if not isinstance(incoming, dict) or not isinstance(output, dict):
            return
        assigned = incoming.get("proposal")
        proposed = self.proposal["proposal"]
        if not isinstance(assigned, dict) or _subject(assigned) != _subject(proposed):
            self._log("unaccepted_review", worker=name, reason="candidate differs")
            return
        returned = output.get("proposal")
        if returned is not None and (not isinstance(returned, dict) or _subject(returned) != _subject(proposed)):
            self._log("unaccepted_review", worker=name, reason="candidate altered")
            return
        entries = output.get("evaluation")
        entry = entries.get(name) if isinstance(entries, dict) else None
        valid_verdict = isinstance(entry, dict) and entry.get("verdict") in ("PASS", "FAIL", "N/A")
        if not valid_verdict or not isinstance(entry.get("reason"), str) or not entry["reason"].strip():
            self._log("unaccepted_review", worker=name, reason="missing verdict or supporting reason")
            return
        self.reviews[name] = deepcopy(entry)
        self._log("accepted_review", worker=name, verdict=entry["verdict"])

    def assessment_return(self):
        self._sync()
        if self.proposal is not None:
            self.assessment_returned = True
            self._log("assessment_return", reviewers=sorted(self.reviews))

    def _accepted(self):
        accepted = set()
        latest = self.context["state_version"]
        if self._uses_staged_events():
            current_observation = any(
                item["tool"] == "environment_query" and item["state_version"] == latest
                and item.get("scope") == "current" and item.get("stage_index") == self.ledger.stage_index
                for item in self.ledger.tool_log
            )
        else:
            events_delivered = self.ledger.chain_exhausted or self.ledger.release_policy == "disabled"
            current_observation = events_delivered and any(
                item["tool"] == "environment_query" and item["state_version"] == latest
                for item in self.ledger.tool_log
            )
        if current_observation:
            accepted.add("environment")
        if self.proposal is not None:
            accepted.add("proposal")
            if self.assessment_returned and self._assessment_complete():
                accepted.add("assessment")
        return accepted

    def package(self):
        return {**(self.proposal or {}), "evaluation": deepcopy(self.reviews)}

    def validate_final(self, output, prediction):
        context = self._sync()
        if self.decision_requested != (context, self.candidate):
            return "The decision must use the currently evaluated candidate and context."
        if not isinstance(output.get("final_decision"), dict):
            return "The main supervisor must provide an explicit final_decision object."
        proposal = self.proposal["proposal"]
        declared = {**{key: proposal[key] for key in ("time_window_seconds", "deadline_at") if key in proposal},
                    **proposal["parameters"]}
        if prediction.parameters != declared:
            return "The decision must preserve the independently reviewed requirement parameters."
        if prediction.final_behavior == "EXECUTE":
            if any(self.reviews.get(role, {}).get("verdict") != "PASS" for role in (E1, E2, E3)):
                return "EXECUTE requires current passing intent, feasibility and outcome evidence."
            receipt = prediction.receipt or {}
            if (receipt.get("domain") != "network" or receipt.get("status") != "VERIFIED"
                    or receipt.get("action_id") != proposal.get("action_id")
                    or receipt.get("operation") != proposal.get("operation")
                    or receipt.get("parameters") != proposal["parameters"]
                    or any(key not in receipt or receipt[key] != value for key, value in self.context.items())
                    or prediction.action_id != proposal.get("action_id")
                    or prediction.operation != proposal.get("operation")):
                return "EXECUTE must cite the current VERIFIED receipt for the reviewed action and parameters."
        self._log("main_decision", behavior=prediction.final_behavior)
        return FinalizationDirective({**output, **self.package()})
