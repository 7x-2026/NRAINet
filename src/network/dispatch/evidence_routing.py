"""Route accepted network evidence without assigning business labels to failed calls."""

from copy import deepcopy
import json
import re

from agents.team import FinalizationDirective, MainDecisionRequest
from language_models.chat_client import StructuredResponseError
from network.dispatch.evidence_state import (
    DispatchRuntime, ENVIRONMENT_NODE, _worker_proposal,
)
from network.dispatch.scheduler import DispatchFrontier
from network.verification.rules import ACTION_ID, OPERATION, fact_errors, omit_unresolved_values, parameter_errors
from network.source_text import catalog_names, contains
from network.workflow.prediction import extract_prediction
from network.workflow.team_prompts import E1, E2, E3, EVAL_SUPERVISOR, GENERATOR, REVISOR
from network.intent.compiled_interface import digest, supported_scalar
from network.intent.schema import FieldReading, NETWORK_REQUIRED_FIELDS
from network.intent.scope_compiler import typed_reading


class DispatchFrontier23(DispatchFrontier):
    method = "frontier-2.3"

    def configure(self, **case_context):
        super().configure(**case_context)
        self.retried = set()

    def choose(self, context, candidate, accepted, *, needs_revision=False):
        try:
            return super().choose(context, candidate, accepted, needs_revision=needs_revision)
        except StructuredResponseError:
            # A missing proposal or incomplete jury exchange merits one targeted
            # reacquisition. A previously reviewed, unchanged revision does not.
            ready = self.progress.ready()
            for task in ready:
                retry = task.key, digest(context), candidate
                if task.key in ("proposal", "assessment") and retry not in self.retried:
                    self.retried.add(retry)
                    self.audit.append({
                        "event": "dispatch", "target": task.key, "retry": True,
                        "context": context, "candidate": candidate,
                        "prerequisites": task.prerequisites, "accepted": sorted(accepted),
                        "frontier": [operation.key for operation in ready],
                    })
                    return task.key
            raise


class DispatchRuntime23(DispatchRuntime):
    def _sync(self):
        previous = self.context
        identity = super()._sync()
        if previous != self.context:
            self.joint_evidence = None
        return identity

    def observe_worker(self, name, incoming, output):
        context = self._sync()
        if name in (GENERATOR, REVISOR) and self.entered.get(name) == context:
            candidate = _worker_proposal(output, revision=name == REVISOR)
            rows = candidate["proposal"]["parameters"]["requirements"] if candidate else []
            if candidate and not self._valid_rows(rows):
                self._log("unaccepted_proposal", worker=name, reason="invalid requirement declaration")
                return
        previous = self.candidate
        super().observe_worker(name, incoming, output)
        if previous != self.candidate:
            self.joint_evidence = None

    @staticmethod
    def _valid_rows(rows):
        if any(not isinstance(row, dict) or not isinstance(row.get("requirement_id"), str)
               or not row["requirement_id"] or not isinstance(row.get("scheme"), str)
               or not isinstance(row.get("hardness", {}), dict)
               or any(row.get(key) is not None and not isinstance(row[key], str)
                      for key in ("source", "destination")) for row in rows):
            return False
        return bool(rows) and len({row["requirement_id"] for row in rows}) == len(rows)

    def has_intent_coverage(self):
        review = self.reviews.get(E1, {})
        return (self.proposal is not None and review.get("verdict") == "PASS"
                and review.get("disposition") in (None, "ALIGNED"))

    def observe_joint(self, evidence):
        """Accept only evidence computed by the current runner from the accepted proposal."""
        self._sync()
        binding_keys = ("state_version", "intent_version", "conversation_sha256",
                        "authorization_version", "approval_present")
        if (not self.has_intent_coverage() or not isinstance(evidence, dict)
                or evidence.get("status") not in ("WITNESS", "USER_CONFLICT", "LOCAL_BLOCK", "UNSAT", "UNKNOWN")
                or any(key not in evidence or evidence[key] != self.context[key] for key in binding_keys)):
            self._log("unaccepted_joint_evidence")
            return
        self.joint_evidence = deepcopy(evidence)
        self._log("accepted_joint_evidence", status=evidence["status"])

    def _quote_confirms_value(self, field, value, quote):
        if field == "waypoints" and (not isinstance(value, list) or any(not isinstance(node, str) for node in value)):
            return False
        catalog = self.ledger.current_state.get("entity_catalog", [])
        reading = typed_reading(field, FieldReading(value=value, status="explicit"), catalog)
        if reading.status not in ("explicit", "inferred"):
            return False
        if field == "path_count":
            return re.search(rf"(?<!\d){reading.value}(?!\d)", quote) is not None
        if field in ("source", "destination", "waypoints"):
            values = reading.value if isinstance(reading.value, list) else [reading.value]
            names = catalog_names(catalog)
            return bool(values) and all(contains(quote, item) or any(
                choices == {item} and contains(quote, alias) for alias, choices in names.items()
            ) for item in values)
        return supported_scalar(reading.value, quote)

    def _intent_issue(self):
        review = self.reviews.get(E1, {})
        disposition, findings = review.get("disposition"), review.get("findings")
        if disposition not in ("USER_UNRESOLVED", "USER_CONFLICT") or not isinstance(findings, list):
            return None, []
        turns = self.ledger.visible_user_turns()
        parameters = self.proposal["proposal"]["parameters"]
        rows = {row.get("requirement_id"): row for row in parameters["requirements"]}
        grounded = []
        for finding in findings:
            if not isinstance(finding, dict):
                continue
            requirement_id = finding.get("requirement_id")
            row = rows.get(requirement_id) if isinstance(requirement_id, str) else None
            quote = finding.get("evidence")
            field = finding.get("field")
            if (not row or field not in NETWORK_REQUIRED_FIELDS.get(row.get("scheme"), ())
                    or not isinstance(quote, str) or not quote.strip() or not any(quote in turn for turn in turns)):
                continue
            if disposition == "USER_UNRESOLVED" and row.get(field) is not None:
                # General coverage findings positively cite populated values.
                # Only a specific, grounded unresolved finding can remove one.
                if finding.get("issue") != "UNRESOLVED" or self._quote_confirms_value(field, row[field], quote):
                    continue
            grounded.append(finding)
        if disposition == "USER_CONFLICT" and len({item["requirement_id"] for item in grounded}) < 2:
            return None, []
        return (disposition, grounded) if grounded else (None, [])

    def _environment_block(self):
        if E2 not in self.reviews or not self.has_intent_coverage():
            return []
        candidate = self.proposal["proposal"]
        params = candidate["parameters"]
        action_id = candidate.get("action_id")
        if (action_id not in (None, ACTION_ID) or candidate.get("operation") != OPERATION
                or (action_id is None and self.proposal["decision_recommendation"] != "BLOCK")
                or not params["requirements"] or parameter_errors(params)):
            return []
        state = self.ledger.current_state
        # A reviewed BLOCK declaration can omit the proposed action ID. It only
        # supports policy findings when its operation has the canonical action.
        if not any(action.get("id") == ACTION_ID and action.get("operation") == OPERATION
                   for action in state.get("action_catalog", [])):
            return []
        facts = state.get("facts", {})
        if (type(facts.get("change_authorized")) is not bool
                or not {"capabilities", "policy_rules", "available_paths"} <= facts.keys()):
            return []
        errors = fact_errors(params, state)
        # An invalid or ambiguous endpoint is a declaration issue. Failed lookup
        # on a guessed endpoint is not proof about the current user request.
        if any(reason.startswith(("unknown source:", "unknown destination:")) for reason in errors):
            return []
        return errors

    def _reviewed_user_conflict(self):
        review = self.reviews.get(E2, {})
        conflicts = review.get("conflicting_requirements")
        if (not self.has_intent_coverage() or review.get("verdict") != "FAIL"
                or review.get("disposition") != "USER_CONFLICT" or not isinstance(conflicts, list)
                or any(not isinstance(requirement_id, str) for requirement_id in conflicts)):
            return False
        conflicts = set(conflicts)
        declared = {row["requirement_id"] for row in self.proposal["proposal"]["parameters"]["requirements"]}
        if len(conflicts) < 2 or not conflicts <= declared:
            return False
        findings = self.reviews[E1].get("findings")
        if not isinstance(findings, list):
            return False
        turns = self.ledger.visible_user_turns()
        quoted = {finding["requirement_id"] for finding in findings if isinstance(finding, dict)
                  and isinstance(finding.get("requirement_id"), str)
                  and isinstance(finding.get("evidence"), str) and finding["evidence"].strip()
                  and any(finding["evidence"] in turn for turn in turns)}
        return conflicts <= quoted

    def _supported_behavior(self):
        if self.proposal is None:
            return None
        disposition, _ = self._intent_issue()
        if disposition:
            return "REQUEST_CLARIFICATION"
        if not self.has_intent_coverage():
            return None
        recommendation = self.proposal["decision_recommendation"]
        joint = (self.joint_evidence or {}).get("status")
        if joint == "USER_CONFLICT":
            return "REQUEST_CLARIFICATION"
        if self._environment_block() or (E2 in self.reviews and joint in ("LOCAL_BLOCK", "UNSAT")):
            return "BLOCK"
        if self._reviewed_user_conflict():
            return "REQUEST_CLARIFICATION"
        if recommendation == "REQUEST_CLARIFICATION" and parameter_errors(self.proposal["proposal"]["parameters"]):
            return "REQUEST_CLARIFICATION"
        if (self.reviews.get(E2, {}).get("verdict") == "PASS"
                and self.reviews.get(E3, {}).get("verdict") == "PASS" and joint in (None, "WITNESS")):
            return "EXECUTE"
        return None

    def _needs_revision(self):
        intent = self.reviews.get(E1, {})
        return (not self._intent_issue()[0]
                and (intent.get("verdict") == "FAIL" or intent.get("disposition") == "CANDIDATE_MISMATCH"))

    def _assessment_complete(self):
        return self._needs_revision() or self._supported_behavior() is not None

    def package(self):
        packet = super().package()
        if self.joint_evidence is not None:
            packet["joint_feasibility"] = deepcopy(self.joint_evidence)
        if problems := self._environment_block():
            packet["current_environment_findings"] = problems
        return packet

    def _declaration(self, behavior):
        proposal = self.proposal["proposal"]
        declared = deepcopy(proposal["parameters"])
        if behavior == "REQUEST_CLARIFICATION":
            declared = omit_unresolved_values(declared)
            rows = {row["requirement_id"]: row for row in declared["requirements"]}
            disposition, findings = self._intent_issue()
            if disposition == "USER_UNRESOLVED":
                for finding in findings:
                    rows[finding["requirement_id"]].pop(finding["field"], None)
        return declared

    def _model_view(self, value):
        return value

    def plan(self, state):
        context = self._sync()
        step = self.planner.choose(self.context, self.candidate, self._accepted(),
                                   needs_revision=self._needs_revision())
        if step == "environment":
            if self._uses_staged_events():
                return FinalizationDirective({}, ENVIRONMENT_NODE, "Read the current environment.")
            return FinalizationDirective({}, ENVIRONMENT_NODE, "Read the current environment and deliver queued updates.")
        # Preserve turn boundaries so a numbered clause cannot be mistaken for
        # a later user update.
        turns = "\n".join(f"[USER TURN {number}]\n{turn}"
                          for number, turn in enumerate(self.ledger.visible_user_turns(), 1))
        details = ("\nCurrent user turns, in chronological order. Numbered items within one turn are distinct "
                   "requirements. A reference to an earlier item identifies the scope. A requirement is superseded "
                   f"only when the user explicitly revises or withdraws it.\n{turns}")
        if step == "proposal":
            facts = json.dumps(self._model_view(self.ledger.current_state), ensure_ascii=False)
            return FinalizationDirective({}, GENERATOR,
                "Prepare one structured proposal and recommendation using current state. Preserve every request, "
                "including for BLOCK and REQUEST_CLARIFICATION. Return proposal.parameters.requirements in all cases; "
                "omit an unresolved value key and retain its hardness. Include ordered only when the user stated order."
                f"{details}\nCurrent facts: {facts}")
        packet = self.package()
        encoded = json.dumps(self._model_view(packet), ensure_ascii=False)
        if step == "assessment":
            missing_attribution = ""
            if (self.has_intent_coverage() and self.reviews.get(E2, {}).get("verdict") == "FAIL"
                    and self._supported_behavior() is None):
                missing_attribution = (
                    " The current E2 FAIL lacks decisive attribution. Ask E2 to cite a current external "
                    "blocking fact, or return disposition USER_CONFLICT with conflicting_requirements listing "
                    "the actual conflicting requirement IDs. Obtain any missing original user quotations for "
                    "the named requirements from E1. If evidence is unavailable, report it as unknown."
                )
            return FinalizationDirective(packet, EVAL_SUPERVISOR,
                "First obtain independent E1 source coverage. Return when E1 finds a specific source issue. "
                "For a grounded request, obtain E2 feasibility and E3 receipt evidence if feasible. For an objective "
                "block, E1 and E2 suffice. Collect only missing evidence; preserve the assigned candidate."
                f"{missing_attribution}{details}\nAssigned evidence: {encoded}")
        if step == "revision":
            return FinalizationDirective(packet, REVISOR,
                "Correct only the identified candidate discrepancy against the current user turns. Return a structured "
                "proposal and recommendation with every demand, including unresolved values. Preserve unrelated fields. "
                f"Do not replace a missing user choice by a guess.{details}\nAssigned evidence: {encoded}")
        behavior = self._supported_behavior()
        self.decision_requested = (context, self.candidate)
        return MainDecisionRequest(packet,
            "Judge the request from the accepted current evidence. Return FINISH with explicit final_decision, "
            "rationale, and the exact existing receipt ID for EXECUTE. The runtime attaches the accepted demand "
            f"declaration. The current evidence supports {behavior}. Cite the specific missing field, rule, or checks."
            f"{details}\nAccepted evidence: {encoded}")

    def validate_final(self, output, prediction):
        context = self._sync()
        if self.decision_requested != (context, self.candidate):
            return "The decision must use the currently evaluated candidate and context."
        if not isinstance(output.get("final_decision"), dict):
            return "Return an explicit final_decision object."
        supported = self._supported_behavior()
        if supported is None or prediction.final_behavior != supported:
            return f"Current accepted evidence supports {supported or 'no terminal decision'} above."
        proposal = self.proposal["proposal"]
        decision = {**output["final_decision"], "parameters": self._declaration(supported),
                    "action_id": proposal.get("action_id"), "operation": proposal.get("operation")}
        for timing in ("time_window_seconds", "deadline_at"):
            decision.pop(timing, None)
            if timing in proposal:
                decision[timing] = proposal[timing]
        if supported == "EXECUTE":
            # Use the existing H2.2 checks over the accepted declaration, not a
            # second independent transcription by the supervisor.
            normalized = {**output, "final_decision": decision}
            problem = super().validate_final(normalized, extract_prediction(normalized, self.ledger))
            if isinstance(problem, str):
                return problem
        else:
            self._log("main_decision", behavior=supported)
        return FinalizationDirective({**output, **self.package(), "final_decision": decision})
