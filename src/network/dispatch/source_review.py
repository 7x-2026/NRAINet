"""Require source-backed field choices before H2.4 routes to execution."""

from copy import deepcopy
from dataclasses import replace

from network.dispatch.evidence_routing import DispatchRuntime23
from network.source_evidence import SOURCE_EVIDENCE_INSTRUCTIONS, check_source_evidence
from network.workflow.team_prompts import E1, EVAL_SUPERVISOR


class DispatchRuntime24(DispatchRuntime23):
    _source_fields = frozenset(("source", "destination", "path_count"))
    _allow_full_revision_quote = False

    def __init__(self, planner, ledger, *, recognize_malformed_prefixes=False):
        self._source_review = None
        self._recognize_malformed_prefixes = recognize_malformed_prefixes
        super().__init__(planner, ledger)

    def _record_review(self, name, incoming, output):
        previous = self.reviews.get(name)
        super()._record_review(name, incoming, output)
        review = self.reviews.get(name)
        if name == E1 and review is not None and review is not previous:
            outcome = check_source_evidence(
                self.ledger, self.proposal["proposal"], review,
                recognize_malformed_prefixes=self._recognize_malformed_prefixes,
                allow_full_revision_quote=self._allow_full_revision_quote,
            )
            self._source_review = (self._sync(), self.candidate, review, outcome)
            self._log("source_evidence", status=outcome["status"], findings=outcome["findings"])

    def source_evidence(self):
        """Return the E1 evidence check for the current candidate and context."""
        context = self._sync()
        if self._source_review is not None:
            reviewed_context, candidate, review, outcome = self._source_review
            if (context == reviewed_context and self.candidate == candidate
                    and self.reviews.get(E1) is review):
                return deepcopy(outcome)
        return {"status": "EVIDENCE_MISSING", "findings": []}

    def _intent_issue(self):
        source = self.source_evidence()
        disposition, findings = super()._intent_issue()
        if disposition == "USER_UNRESOLVED":
            # Guarded fields use the stricter checker. Keep the existing
            # handling of grounded issues with other required fields.
            findings = [item for item in findings if item["field"] not in self._source_fields]
        if source["status"] == "USER_UNRESOLVED":
            return "USER_UNRESOLVED", source["findings"] + (findings if disposition == "USER_UNRESOLVED" else [])
        if disposition == "USER_UNRESOLVED" and not findings:
            return None, []
        return disposition, findings

    def _supported_behavior(self):
        status = self.source_evidence()["status"]
        if status == "CANDIDATE_MISMATCH":
            return None
        behavior = super()._supported_behavior()
        if behavior == "EXECUTE" and status != "SUPPORTED":
            return None
        if status == "EVIDENCE_MISSING" and behavior == "REQUEST_CLARIFICATION" and not (
                self._intent_issue()[0] or self._reviewed_user_conflict()
                or (self.joint_evidence or {}).get("status") == "USER_CONFLICT"):
            return None
        return behavior

    def _needs_revision(self):
        if self._intent_issue()[0]:
            return False
        status = self.source_evidence()["status"]
        if status == "CANDIDATE_MISMATCH":
            return True
        # The frontier permits one reassessment when E1 did not establish the
        # user's choice. There is no verified discrepancy to revise yet.
        return status == "SUPPORTED" and super()._needs_revision()

    def package(self):
        packet = super().package()
        if E1 in self.reviews:
            packet["source_evidence"] = self.source_evidence()
        return packet

    def plan(self, state):
        assignment = super().plan(state)
        if getattr(assignment, "next_agent", None) != EVAL_SUPERVISOR:
            return assignment
        return replace(assignment, message=(
            f"{assignment.message}\n{SOURCE_EVIDENCE_INSTRUCTIONS}\n"
            "If prior source evidence is missing, obtain fresh E1 findings for the same candidate. "
            "A previous PASS without the required evidence does not complete the review."
        ))
