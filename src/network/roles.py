"""Canonical network team and agent names."""

TEAM_MAIN = "Network Main"
TEAM_EVAL = "Network Evaluation"
MAIN_SUPERVISOR = f"{TEAM_MAIN} Supervisor"
EVAL_SUPERVISOR = f"{TEAM_EVAL} Supervisor"
GENERATOR = "Network Action Generator"
REVISOR = "Network Revisor"
E1 = "Network Intent Evaluator"
E2 = "Network Feasibility Evaluator"
E3 = "Network Outcome Evaluator"
EVAL_MEMBERS = (E1, E2, E3)


def role_from_messages(messages):
    """Read the agent identity from an explicit system-prompt role marker."""
    for message in messages:
        if message.type == "system" and isinstance(message.content, str):
            for line in message.content.splitlines():
                if line.startswith("Role: "):
                    return line.removeprefix("Role: ").strip() or None
    return None
