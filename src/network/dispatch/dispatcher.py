"""Carry current E1 source requirements into compact projected prompts."""

from network.dispatch.evidence_routing import DispatchFrontier23
from network.dispatch.intent_review import DispatchRuntime26
from network.source_evidence import check_source_evidence
from network.workflow.team_prompts import E1


_SOURCE_OUTPUT_CONTRACT = (
    f'Return evaluation["{E1}"].findings as a required JSON array. '
    'Use {"requirement_id":"r1","field":"source","evidence":"verbatim user clause"} '
    'for every source, destination, and applicable path_count in the candidate. '
    'Quote the latest scoped correction for changed fields and the original clause for unchanged fields.'
)


class DispatchFrontier27(DispatchFrontier23):
    method = "frontier-2.7"


class DispatchRuntime27(DispatchRuntime26):
    _allow_full_revision_quote = True

    def current_source_instructions(self) -> str:
        """Keep the accepted candidate's retry requirements visible without replaying history."""
        context = self._sync()
        if self.proposal is None or self._intent_review_attempts.get((context, self.candidate), 0) < 2:
            return _SOURCE_OUTPUT_CONTRACT

        source = self.source_evidence()
        if source["status"] != "EVIDENCE_MISSING":
            return _SOURCE_OUTPUT_CONTRACT + " This is the reassessment. Return a current PASS or FAIL verdict."

        missing = source["findings"] or check_source_evidence(self.ledger, self.proposal["proposal"], None)["findings"]
        fields = ", ".join(f"{item['requirement_id']}.{item['field']}" for item in missing)
        if not fields:
            return _SOURCE_OUTPUT_CONTRACT + " This is the reassessment. Supply the required current source quotes."
        return _SOURCE_OUTPUT_CONTRACT + (
            f" This is the reassessment. Missing accepted quotes for {fields}. "
            "Supply these quotes and retain the other required findings in the same array."
        )
