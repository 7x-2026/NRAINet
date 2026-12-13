"""Regressions for current-stage joint proof and evaluator prompt compaction."""

import json
import unittest

from langchain_core.messages import AIMessage, ToolMessage

from language_models.chat_client import ScriptedChatModel
from network.cases import STAGED_NETWORK_ENVIRONMENT, STAGED_NETWORK_PROTOCOL
from network.workflow.component_setup import DISPATCH_H27, JOINT_EVIDENCE_35, SCIC_V2, build_hooks
from network.verification.rules import ACTION_ID
from network.workflow.team_prompts import E1, E2, E3, EVAL_SUPERVISOR, GENERATOR, MAIN_SUPERVISOR
from network.workflow.case_runner import run_case
from network_workflow_fixtures import PATH_REQUEST, path_case, path_findings, path_requirements, proposal, route_reply


PATH_CHANGE = "The second path no longer visits C."
OLD_E1_REPORT = "Full E1 analysis from the earlier environment. " * 80


def staged_path_case():
    case = path_case(turn=("environment", PATH_CHANGE))
    successor = case.environment.pop("successor_state")
    successor["facts"]["available_paths"][1]["nodes"] = ["A", "D", "B"]
    case.environment.pop("successor_visible_after_turn_id")
    case.environment.update(schema_version=STAGED_NETWORK_ENVIRONMENT, event_timeline=[{
        "event_id": "path-change", "turn_ids": [2], "state": successor,
    }])
    case.runtime_policy.update(protocol=STAGED_NETWORK_PROTOCOL, event_completion="one_batch_per_finish",
                               verification_max_calls=3)
    return case


class JointEvidence35RunnerTests(unittest.TestCase):
    def test_refreshes_intent_review_and_uses_current_joint_proof_with_a_short_prompt(self):
        for triple in (False, True):
            with self.subTest(triple=triple):
                self.run_environment_update(triple=triple)

    def run_environment_update(self, *, triple):
        rows = path_requirements()
        if triple:
            for row in rows:
                row["hardness"].update(source="hard", destination="hard")
        candidate = proposal(rows[0], "EXECUTE")
        params = {"requirements": rows}
        candidate["proposal"]["parameters"] = params
        generated = set()
        reviews = [set(), set()]
        e1_calls = []
        receipt = None

        def respond(role, index, messages, mode):
            nonlocal receipt
            text = "\n".join(str(message.content) for message in messages)
            stage = int(PATH_CHANGE in text)
            if role == "Intent Structurer" and triple:
                return {"requirements": [
                    {"scheme": row["scheme"], "clause_ids": [f"c{number}"], "fields": {
                        key: {"value": row[key], "status": "explicit", "hardness": "hard",
                              "evidence": PATH_REQUEST.splitlines()[number - 1].split(". ", 1)[1]}
                        for key in row["hardness"]}}
                    for number, row in enumerate(rows, 1)
                ]}
            if role == MAIN_SUPERVISOR:
                if not triple and stage not in generated:
                    return route_reply(GENERATOR, {})
                return route_reply("FINISH", {"final_decision": {
                    **candidate["proposal"], "final_behavior": "BLOCK" if stage else "EXECUTE",
                    "receipt_id": None if stage else receipt, "rationale": "Decide on current evidence.",
                }})
            if role == GENERATOR:
                generated.add(stage)
                return AIMessage(content=json.dumps(candidate))
            if role == EVAL_SUPERVISOR:
                self.assertIn("Current candidate and current review summaries", text)
                self.assertNotIn(OLD_E1_REPORT, text)
                if stage:
                    self.assertNotIn("Full E1 analysis from the earlier environment.", text)
                self.assertIn(E1, reviews[stage])
                result = route_reply(E1 if E2 not in reviews[stage] else
                                     E3 if not stage and E3 not in reviews[stage] else MAIN_SUPERVISOR, {})
                result["background"] = OLD_E1_REPORT
                return result
            if role == E3 and receipt is None:
                verification = next((message for message in reversed(messages) if isinstance(message, ToolMessage)), None)
                if verification is None:
                    return AIMessage(content="", tool_calls=[{"name": "verify_network_policy", "id": "check-1",
                                      "args": {"action_id": ACTION_ID, "parameters": params}}])
                receipt = json.loads(verification.content)["receipt"]["receipt_id"]
            if role in (E1, E2, E3):
                self.assertNotIn(OLD_E1_REPORT, text)
                reviews[stage].add(role)
                entry = {"verdict": "FAIL" if role == E2 and stage else "PASS",
                         "reason": "The updated path bypasses C." if stage else OLD_E1_REPORT}
                if role == E1:
                    e1_calls.append(stage)
                    entry.update(disposition="ALIGNED", findings=path_findings())
                return AIMessage(content=json.dumps({**candidate, "evaluation": {role: entry}}))
            self.fail(f"Unexpected call to {role}")

        model = ScriptedChatModel(responder=respond)
        hooks = build_hooks(h1=triple, intent_impl=SCIC_V2 if triple else "sira",
                            intent_options={"interface": "compiled-v3", "consistency_checks": False,
                                            "repair_limit": 0} if triple else None,
                            h2=triple, h2_impl=DISPATCH_H27 if triple else "original", h3=True,
                            h3_impl=JOINT_EVIDENCE_35, llm=model, member_transport="shared-v3")
        result = run_case(staged_path_case(), model, hooks, minimal_network_format_v2=True, recursion_limit=70)
        self.assertEqual(result.prediction.final_behavior, "BLOCK", result.prediction.failure_detail)
        self.assertEqual(result.prediction.parameters, params)
        self.assertEqual(e1_calls, [0, 1])
        self.assertEqual([item["stage_index"] for item in result.h3_source_reviews], [0, 1])
        self.assertEqual([(item["state_version"], item["status"]) for item in result.egfc_reviews],
                         [(1, "WITNESS"), (2, "UNSAT")])

    def test_standalone_rejects_missing_source_evidence_after_one_reassessment(self):
        candidate = proposal(path_requirements()[0], "EXECUTE")
        calls = []

        def respond(role, index, messages, mode):
            calls.append(role)
            if role == MAIN_SUPERVISOR:
                return route_reply(GENERATOR, {})
            if role == GENERATOR:
                return AIMessage(content=json.dumps(candidate))
            if role == E1:
                return AIMessage(content=json.dumps({**candidate, "evaluation": {E1: {
                    "verdict": "PASS", "reason": "No source quotations were supplied.",
                }}}))
            self.fail(f"Unexpected call to {role}")

        model = ScriptedChatModel(responder=respond)
        hooks = build_hooks(h3=True, h3_impl=JOINT_EVIDENCE_35, llm=model, member_transport="shared-v3")
        result = run_case(staged_path_case(), model, hooks, minimal_network_format_v2=True)
        self.assertEqual(result.prediction.failure, "INCOMPLETE")
        self.assertEqual(calls, [MAIN_SUPERVISOR, GENERATOR, E1, E1])
        self.assertEqual(result.released_events, [])
