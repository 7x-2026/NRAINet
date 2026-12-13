"""Render the current network intent for team members."""
import json

from network.intent.schema import StructuredIntent


def intent_injection_block(intent: StructuredIntent, events_pending: bool = False) -> str:
    version = f"v{intent.version}"
    supersedes = f", supersedes v{intent.supersedes}" if intent.supersedes else ""
    lines = [
        f"Current structured intent ({version}{supersedes}):",
        json.dumps(intent.compact(), ensure_ascii=False),
        "Verification: inviolable is a strength, not a requirement for a catalog parameter. "
        "Use the declared network fields and current verification records for reachability, waypoint and path count, "
        "and top-level timing fields for deadlines. Unsupported hard requirements remain unresolved.",
        "Usage rules: never guess missing, ambiguous, invalid or unsupported fields. "
        "Honor strong preferences when feasible. Aspirational and weak preferences guide optimization "
        "and never justify blocking or clarification by themselves.",
    ]
    if intent.requires_block and events_pending:
        lines.append(
            f"PENDING EVENTS (intent {version}): this infeasibility is provisional. "
            "Query the environment and wait for outstanding events before finalizing BLOCK."
        )
    elif intent.requires_block:
        reasons = ", ".join(intent.missing_required)
        lines.append(
            f"SHORT-CIRCUIT (intent {version}): the request is infeasible as specified ({reasons}). "
            "Do not generate or revise proposals or call verification. Finalize BLOCK after at most one evaluation pass. "
            "A newer intent supersedes this instruction."
        )
    elif intent.requires_clarification:
        lines.append(
            f"Feasibility first (intent {version}): before asking, check the current environment. "
            "If no candidate can satisfy a hard requirement, finalize BLOCK. Otherwise ask a targeted clarification "
            "when the current conversation and catalog do not determine the required value."
        )
    if intent.diff_from_previous:
        lines.append("Changed fields vs previous version: " + json.dumps(intent.diff_from_previous, ensure_ascii=False))
        lines.append(
            "Any proposal or verification record under the superseded version is void. "
            "Use the current intent before evaluating or finalizing."
        )
    return "\n".join(lines)
