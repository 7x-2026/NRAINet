"""Let the main supervisor interpret a newly released user update before generation."""

import json

from agents.team import MainUpdateRequest
from network.dispatch.source_review import DispatchRuntime24
from network.workflow.team_prompts import GENERATOR


class DispatchRuntime25(DispatchRuntime24):
    def __init__(self, planner, ledger, *, recognize_malformed_prefixes=False):
        super().__init__(planner, ledger, recognize_malformed_prefixes=recognize_malformed_prefixes)
        self._seen_user_updates = 0

    def _model_view(self, value):
        return self.ledger.model_view(value)

    def plan(self, state):
        assignment = super().plan(state)
        if getattr(assignment, "next_agent", None) != GENERATOR:
            return assignment

        count = sum(event.get("role") == "user" for event in self.ledger.released_events)
        new_count = count - self._seen_user_updates
        if new_count <= 0:
            return assignment

        self._seen_user_updates = count
        self._log("main_update_request", released_user_updates=new_count)
        turns = "\n".join(f"[USER]\n{turn}" for turn in self.ledger.visible_user_turns())
        facts = json.dumps(self.ledger.model_view(self.ledger.current_state, hide_versions=True),
                           ensure_ascii=False)
        return MainUpdateRequest(assignment, (
            "Interpret the released user update before preparing a candidate. "
            f"The final {new_count} user message(s) below are the newly released updates. "
            "In messages, identify the scope of each update, state the user's current requirements, "
            "and preserve unrelated requirements and preferences. Leave unresolved choices open. "
            f"Send the updated request to {GENERATOR} next for candidate generation. "
            "If you include an intermediate draft, use the existing proposal format. "
            "The candidate still needs independent review.\n"
            f"Current user turns, oldest first:\n{turns}\nCurrent facts: {facts}"
        ))
