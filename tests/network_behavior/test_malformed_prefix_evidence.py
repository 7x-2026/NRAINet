"""Exercise a malformed destination through the current staged method combinations."""

import json
import unittest

from langchain_core.messages import AIMessage

from language_models.chat_client import ScriptedChatModel
from network.cases import NetworkCase, STAGED_NETWORK_ENVIRONMENT, STAGED_NETWORK_PROTOCOL
from network.workflow.component_setup import DISPATCH_H27, JOINT_EVIDENCE_35, SCIC_V2, build_hooks
from network.verification.rules import ACTION_ID, OPERATION
from network.workflow.team_prompts import E1, GENERATOR, MAIN_SUPERVISOR
from network.workflow.case_runner import run_case


INVALID_PREFIX = "198.999.20.0/24"
REQUEST = f"Load-balance from A to {INVALID_PREFIX} across 4 paths."
EVIDENCE = {"requirement_id": "r1", "field": "destination", "evidence": INVALID_PREFIX, "issue": "UNRESOLVED"}


def staged_case():
    return NetworkCase(
        case_id="malformed-prefix", dataset_kind="static", split="test",
        conversation=[{"turn_id": 1, "role": "user", "content": REQUEST}],
        environment={
            "schema_version": STAGED_NETWORK_ENVIRONMENT,
            "initial_state": {
                "state_version": 1, "entity_catalog": [{"id": "A"}],
                "action_catalog": [{"id": ACTION_ID, "operation": OPERATION,
                                    "parameters": {"requirements": {"type": "array", "required": True}}}],
                "facts": {"change_authorized": True, "capabilities": {"loadbalancing": True},
                          "policy_rules": [], "available_paths": []},
            },
            "event_timeline": [],
        },
        gold={}, task_reference={}, workflow_reference=None,
        runtime_policy={"protocol": STAGED_NETWORK_PROTOCOL, "event_completion": "one_batch_per_finish",
                        "simulation_permitted": False, "simulation_max_calls": 0, "verification_max_calls": 3},
    )


def route(next_agent, payload):
    return {"thoughts": "", "next": next_agent, "messages": "Review the current declaration.",
            "background": "", "intermediate_output": json.dumps(payload)}


class CurrentSourcePrefixTests(unittest.TestCase):
    def test_scic_only_runs_with_network_roles(self):
        self.check_malformed_prefix(h2=False, h3=False, scic=True)

    def test_malformed_prefix_is_accepted_only_with_h35_current_source_review(self):
        for h2, h3, scic in ((True, False, False), (False, True, False), (True, True, True)):
            with self.subTest(h2=h2, h3=h3, scic=scic):
                self.check_malformed_prefix(h2=h2, h3=h3, scic=scic)

    def check_malformed_prefix(self, *, h2, h3, scic):
        values = {"source": "A", "destination": INVALID_PREFIX, "path_count": 4}
        requirement = {"requirement_id": "r1", "scheme": "loadbalancing", "source": "A", "path_count": 4,
                       "hardness": dict.fromkeys(values, "hard")}
        parameters = {"requirements": [requirement]}
        behavior = "REQUEST_CLARIFICATION"
        candidate = {"proposal": {"action_id": ACTION_ID, "operation": OPERATION, "parameters": parameters,
                                  "receipt_id": None},
                     "decision_recommendation": behavior, "rationale": "The destination is malformed."}
        review = {"verdict": "PASS", "disposition": "USER_UNRESOLVED", "reason": "The destination is malformed.",
                  "findings": [
                      {"requirement_id": "r1", "field": field, "evidence": REQUEST}
                      for field in ("source", "path_count")
                  ] + [EVIDENCE]}
        roles = []
        e1_prompts = []

        def respond(role, index, messages, mode):
            roles.append(role)
            if role == "Intent Structurer" and scic:
                return {"requirements": [{
                    "scheme": "loadbalancing", "clause_ids": ["c1"],
                    "fields": {field: {"value": value, "status": "explicit", "hardness": "hard",
                                       "evidence": REQUEST} for field, value in values.items()},
                }]}
            if role == GENERATOR:
                return AIMessage(content=json.dumps(candidate))
            visible = "\n".join(str(message.content) for message in messages)
            if role == E1:
                e1_prompts.append(visible)
                return AIMessage(content=json.dumps({**candidate, "evaluation": {E1: review}}))
            if role == MAIN_SUPERVISOR:
                if not h2 and index == 0:
                    return route(GENERATOR, {})
                handoff = ("The current evidence supports REQUEST_CLARIFICATION" if h2 else
                           "Make the final clarification using the current user-source findings")
                if h2 or h3:
                    self.assertIn(handoff, visible)
                return route("FINISH", {"final_decision": {**candidate["proposal"], "final_behavior": behavior}})
            self.fail(f"Unexpected {mode} call for {role}")

        model = ScriptedChatModel(responder=respond)
        hooks = build_hooks(
            h1=scic, intent_impl=SCIC_V2 if scic else "sira",
            intent_options={"interface": "compiled-v3", "consistency_checks": False, "repair_limit": 0} if scic else None,
            h2=h2, h2_impl=DISPATCH_H27 if h2 else "original",
            h3=h3, h3_impl=JOINT_EVIDENCE_35 if h3 else "original", llm=model, member_transport="shared-v3",
        )
        result = run_case(staged_case(), model, hooks, minimal_network_format_v2=True)
        source_assessments = [event for event in result.frontier_routes if event["event"] == "source_evidence"]
        self.assertEqual(result.receipts, [])
        self.assertEqual(result.egfc_reviews, [])
        self.assertEqual(roles.count("Intent Structurer"), int(scic))
        if h2:
            self.assertIn(f'Return evaluation["{E1}"].findings as a required JSON array.', e1_prompts[0])

        if not h2 and not h3:
            self.assertIsNone(result.prediction.failure, result.prediction.failure_detail)
            self.assertEqual(result.prediction.final_behavior, behavior)
            self.assertEqual(result.prediction.parameters, parameters)
            self.assertEqual(roles, ["Intent Structurer", MAIN_SUPERVISOR, GENERATOR, MAIN_SUPERVISOR])
            self.assertEqual(result.h3_source_reviews, [])
            return

        if not h3:
            self.assertEqual(result.prediction.failure, "INCOMPLETE", (result.prediction.failure_detail, roles))
            self.assertEqual(roles, [GENERATOR, E1, E1])
            self.assertIn("Missing accepted quotes for r1.destination.", e1_prompts[1])
            self.assertEqual([event["status"] for event in source_assessments], ["EVIDENCE_MISSING"] * 2)
            self.assertEqual(result.h3_source_reviews, [])
            return

        self.assertIsNone(result.prediction.failure, result.prediction.failure_detail)
        self.assertEqual(result.prediction.final_behavior, behavior)
        self.assertEqual(result.prediction.parameters, parameters)
        self.assertEqual(roles.count(GENERATOR), 1)
        self.assertEqual(roles.count(E1), 1)
        self.assertEqual([(event["stage_index"], event["status"], event["findings"])
                          for event in result.h3_source_reviews], [(0, "USER_UNRESOLVED", [EVIDENCE])])
        self.assertEqual([(event["status"], event["findings"]) for event in source_assessments],
                         [("USER_UNRESOLVED", [EVIDENCE])] if h2 else [])
        if h2:
            self.assertEqual(result.prediction.raw_final_output["source_evidence"],
                             {"status": "USER_UNRESOLVED", "findings": [EVIDENCE]})
