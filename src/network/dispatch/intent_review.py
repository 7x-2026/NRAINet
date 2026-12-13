"""Require independent review of the active candidate before assessing feasibility."""

import json

from agents.team import FinalizationDirective
from language_models.chat_client import StructuredResponseError
from network.dispatch.user_updates import DispatchRuntime25
from network.source_evidence import SOURCE_EVIDENCE_INSTRUCTIONS
from network.workflow.team_prompts import E1


class DispatchRuntime26(DispatchRuntime25):
    def __init__(self, planner, ledger, *, recognize_malformed_prefixes=False):
        super().__init__(planner, ledger, recognize_malformed_prefixes=recognize_malformed_prefixes)
        self._intent_review_attempts = {}

    def require_current_intent_review(self, _state):
        """Choose E1 before the evaluation supervisor can use stale history."""
        context = self._sync()
        if not self._uses_staged_events() or self.proposal is None:
            return None

        review = self.reviews.get(E1)
        if review and review["verdict"] in ("PASS", "FAIL"):
            if self.source_evidence()["status"] != "EVIDENCE_MISSING" or self._intent_issue()[0]:
                return None

        key = context, self.candidate
        attempts = self._intent_review_attempts.get(key, 0)
        if attempts >= 2:
            self._log("intent_review_exhausted", worker=E1, stage_index=self.ledger.stage_index)
            raise StructuredResponseError(
                "INCOMPLETE", "Current candidate still lacks E1 source evidence after reassessment.",
            )

        self._intent_review_attempts[key] = attempts + 1
        self._log("intent_review_dispatch", worker=E1, stage_index=self.ledger.stage_index, attempt=attempts + 1)
        proposal = json.dumps(self._model_view(self.proposal["proposal"]), ensure_ascii=False)
        instructions = "Independently review the assigned proposal against the currently visible user turns."
        if attempts:
            instructions += " Obtain the missing current source evidence in this reassessment."
        return FinalizationDirective(self.package(), E1, f"{instructions}\n{SOURCE_EVIDENCE_INSTRUCTIONS}\n{proposal}")
