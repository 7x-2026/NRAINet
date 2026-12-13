"""Score current network runs, including previously annotated workflow routes."""
from dataclasses import replace

from network.roles import E1, E2, E3, EVAL_SUPERVISOR, GENERATOR, MAIN_SUPERVISOR, REVISOR
from scoring.fixed_metrics_v1 import network_case_metrics as score_case


_LEGACY_ROLES = {
    "Payment Main Supervisor": MAIN_SUPERVISOR,
    "Payment Evaluation Supervisor": EVAL_SUPERVISOR,
    "Payment Action Generator": GENERATOR,
    "Payment Revisor": REVISOR,
    "Request/Intent Consistency Evaluator": E1,
    "Environment/Feasibility Evaluator": E2,
    "Transaction/Outcome Evaluator": E3,
}


def network_case_metrics(case, record):
    reference = case.workflow_reference
    if reference is not None:
        routes = [
            {**route, "trajectory": [_LEGACY_ROLES.get(role, role) for role in route["trajectory"]]}
            for route in reference["routes"]
        ]
        # Only the scoring view changes. The frozen input and case identity use the original routes.
        case = replace(case, workflow_reference={**reference, "routes": routes})
    return score_case(case, record)
