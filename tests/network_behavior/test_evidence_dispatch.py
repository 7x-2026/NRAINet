"""Regress targeted E1 prompts and the quoted correction from net-v02-0292."""

import json
import unittest

from langchain_core.messages import AIMessage
from language_models.chat_client import ScriptedChatModel
from network.dispatch.dispatcher import DispatchFrontier27, DispatchRuntime27
from network.workflow.component_setup import DISPATCH_H27, JOINT_EVIDENCE_35, SCIC_V2, build_hooks
from network.verification.ledger import NetworkLedger
from network.verification.rules import ACTION_ID
from network.workflow.team_prompts import E1, E2, E3, EVAL_SUPERVISOR, GENERATOR, MAIN_SUPERVISOR
from network.workflow.case_runner import run_case
from network_workflow_fixtures import REACHABILITY, REQUEST, decision, proposal, route_reply, staged_case
from network_behavior.test_source_evidence import assess


ORIGINAL = "1. Traffic from branch-0292-1 to 10.210.110.0/24 must pass through transit-rotterdam."
CORRECTION = "Correction to requirement 1: change only the source to office-site-warsaw-110"
FULL_CORRECTION = CORRECTION + "; retain all other requirements."
CATALOG = [
    {"id": "branch-0292-1"},
    {"id": "site-warsaw-110", "aliases": ["office-site-warsaw-110"]},
    {"id": "10.210.110.0/24"},
    {"id": "transit-rotterdam"},
]
REQUIREMENT = {
    "requirement_id": "r1", "scheme": "waypoint",
    "source": "site-warsaw-110", "destination": "10.210.110.0/24",
    "waypoints": ["transit-rotterdam"],
    "hardness": {"source": "hard", "destination": "hard", "waypoints": "hard"},
}


class Dispatch27Tests(unittest.TestCase):
    def test_compact_graph_delivers_the_targeted_reassessment(self):
        result, prompts = self.run_partial_e1()
        self.assertEqual(len(prompts), 2)
        self.assertNotIn("reassessment", prompts[0])
        self.assertIn("Missing accepted quotes for r1.source.", prompts[1])
        self.assertEqual(result.prediction.final_behavior, "BLOCK", result.prediction.failure_detail)

    def run_partial_e1(self):
        case = staged_case()
        case.environment["event_timeline"] = []
        case.environment["initial_state"]["facts"]["change_authorized"] = False
        case.conversation = case.conversation[:1]
        case.dataset_kind = "static"
        candidate = proposal(REACHABILITY, "BLOCK")
        prompts = []

        def respond(role, index, messages, mode):
            if role == GENERATOR:
                return AIMessage(content=json.dumps(candidate))
            if role == EVAL_SUPERVISOR:
                return route_reply(E2 if index == 0 else MAIN_SUPERVISOR, candidate)
            if role == MAIN_SUPERVISOR:
                return route_reply("FINISH", decision("BLOCK"))
            review = {"verdict": "FAIL", "reason": "No current network-change authorization."}
            if role == E1:
                prompts.append("\n".join(str(item.content) for item in messages))
                fields = ["destination"]
                if "Missing accepted quotes for r1.source." in prompts[-1]:
                    fields.append("source")
                review = {"verdict": "PASS", "reason": "Matches the current request.", "findings": [
                    {"requirement_id": "r1", "field": field, "evidence": REQUEST} for field in fields
                ]}
            return AIMessage(content=json.dumps({**candidate, "evaluation": {role: review}}))

        model = ScriptedChatModel(responder=respond)
        hooks = build_hooks(llm=model, h2=True, h2_impl=DISPATCH_H27, member_transport="shared-v3")
        return run_case(case, model, hooks, minimal_network_format_v2=True), prompts

    def test_first_and_retry_prompts_name_the_expected_source_payload(self):
        planner = DispatchFrontier27()
        planner.configure()
        runtime = DispatchRuntime27(planner, NetworkLedger(staged_case()))
        candidate = proposal(REACHABILITY, "EXECUTE")
        runtime.enter(GENERATOR)
        runtime.observe_worker(GENERATOR, {}, candidate)
        self.assertEqual(runtime.require_current_intent_review({}).next_agent, E1)
        first = runtime.current_source_instructions()
        self.assertIn(f'evaluation["{E1}"].findings', first)
        self.assertNotIn("reassessment", first)

        runtime.enter(E1)
        runtime.observe_worker(E1, candidate, {**candidate, "evaluation": {E1: {
            "verdict": "PASS", "reason": "Matches the request.",
            "findings": [{"requirement_id": "r1", "field": "destination", "evidence": REQUEST}],
        }}})
        self.assertEqual(runtime.require_current_intent_review({}).next_agent, E1)
        retry = runtime.current_source_instructions()
        self.assertIn("Missing accepted quotes for r1.source.", retry)
        self.assertNotIn("r1.destination", retry)
        self.assertIn("retain the other required findings", retry)

        runtime.ledger.release_next_stage()
        runtime.enter(GENERATOR)
        runtime.observe_worker(GENERATOR, {}, candidate)
        self.assertEqual(runtime.require_current_intent_review({}).next_agent, E1)
        self.assertEqual(runtime.current_source_instructions(), first)

    def test_execute_preserves_the_current_verified_receipt(self):
        case = staged_case()
        case.environment["event_timeline"] = []
        case.conversation = case.conversation[:1]
        case.dataset_kind = "static"
        for index, path in enumerate(case.environment["initial_state"]["facts"]["available_paths"], 1):
            path["id"] = f"path-{index}"
        fields = {name: REACHABILITY[name] for name in ("source", "destination", "effect")}
        requirement = {**REACHABILITY, "hardness": dict.fromkeys(fields, "hard")}

        for combined in (False, True):
            with self.subTest(combined=combined):
                candidate = proposal(requirement, "EXECUTE")

                def respond(role, index, messages, _mode):
                    if role == "Intent Structurer":
                        return {"requirements": [{"scheme": "reachability", "clause_ids": ["c1"],
                            "fields": {name: {"value": value, "status": "explicit", "evidence": REQUEST,
                                               "hardness": "hard"} for name, value in fields.items()}}]}
                    if role == GENERATOR:
                        if index == 0:
                            args = {"action_id": ACTION_ID}
                            if not combined:
                                args["parameters"] = json.dumps(candidate["proposal"]["parameters"])
                            return AIMessage(content="", tool_calls=[{"name": "verify_network_policy", "args": args,
                                                                     "id": "verify", "type": "tool_call"}])
                        receipt = json.loads(messages[-1].content)["receipt"]
                        candidate["proposal"]["receipt_id"] = receipt["receipt_id"]
                        return AIMessage(content=json.dumps(candidate))
                    if role == EVAL_SUPERVISOR:
                        return route_reply((E2, E3, MAIN_SUPERVISOR)[index], candidate)
                    if role == MAIN_SUPERVISOR:
                        return route_reply("FINISH", decision("EXECUTE", requirement, candidate["proposal"]["receipt_id"]))
                    review = {"verdict": "PASS", "reason": "Matches current evidence."}
                    if role == E1:
                        review["findings"] = [{"requirement_id": "r1", "field": field, "evidence": REQUEST}
                                              for field in ("source", "destination")]
                    return AIMessage(content=json.dumps({**candidate, "evaluation": {role: review}}))

                model = ScriptedChatModel(responder=respond)
                hooks = build_hooks(llm=model, h1=combined, h2=True, h3=combined,
                                    intent_impl=SCIC_V2 if combined else "sira", h2_impl=DISPATCH_H27,
                                    h3_impl=JOINT_EVIDENCE_35 if combined else "original", member_transport="shared-v3")
                result = run_case(case, model, hooks, minimal_network_format_v2=True, recursion_limit=60)
                self.assertEqual(result.prediction.final_behavior, "EXECUTE", result.prediction.failure_detail)
                self.assertEqual(model.call_counts[f"{MAIN_SUPERVISOR}|structured"], 1)
                self.assertEqual(len(result.receipts), 1)
                self.assertEqual(result.prediction.receipt, result.receipts[0])
                self.assertEqual(result.prediction.receipt_id, candidate["proposal"]["receipt_id"])
                self.assertEqual(result.prediction.parameters, {"requirements": [requirement]})
                if combined:
                    self.assertEqual([proof["status"] for proof in result.egfc_reviews], ["WITNESS"])

    def test_full_current_correction_preserves_original_quote(self):
        fields = {"source": FULL_CORRECTION, "destination": ORIGINAL}
        self.assertEqual(assess([ORIGINAL, FULL_CORRECTION], REQUIREMENT, fields,
                                catalog=CATALOG)["status"], "EVIDENCE_MISSING")
        result = assess([ORIGINAL, FULL_CORRECTION], REQUIREMENT, fields,
                        catalog=CATALOG, allow_full_revision_quote=True)
        self.assertEqual(result["status"], "SUPPORTED")
        self.assertEqual(result["findings"][0]["evidence"], FULL_CORRECTION)
        self.assertEqual(assess([ORIGINAL, FULL_CORRECTION], REQUIREMENT, {**fields, "source": CORRECTION},
                                catalog=CATALOG)["status"], "SUPPORTED")
        self.assertEqual(assess([ORIGINAL, FULL_CORRECTION], {**REQUIREMENT, "source": "branch-0292-1"},
                                fields, catalog=CATALOG, allow_full_revision_quote=True)["status"],
                         "CANDIDATE_MISMATCH")

    def test_full_quote_does_not_span_another_requirement_or_override_a_newer_correction(self):
        conflicting = CORRECTION + "; Correction to requirement 2: change only the source to transit-rotterdam."
        later = "Correction to requirement 1: change only the source to branch-0292-1."
        for turns, quote in (
            ([ORIGINAL, conflicting], conflicting),
            ([ORIGINAL, FULL_CORRECTION, later], FULL_CORRECTION),
            ([ORIGINAL, FULL_CORRECTION], CORRECTION + "; keep all other requirements."),
        ):
            with self.subTest(quote=quote, turns=turns):
                result = assess(turns, REQUIREMENT, {"source": quote, "destination": ORIGINAL},
                                catalog=CATALOG, allow_full_revision_quote=True)
                self.assertEqual(result["status"], "EVIDENCE_MISSING")

    def test_method_registry_selects_h27_with_or_without_h35(self):
        model = ScriptedChatModel(responder=lambda *_: None)
        standalone = build_hooks(llm=model, h2=True, h2_impl=DISPATCH_H27)
        triad = build_hooks(llm=model, h1=True, h2=True, h3=True, intent_impl=SCIC_V2,
                            h2_impl=DISPATCH_H27, h3_impl=JOINT_EVIDENCE_35)
        self.assertIsInstance(standalone.h2, DispatchFrontier27)
        self.assertIsInstance(triad.h2, DispatchFrontier27)
        self.assertEqual(triad.h3.implementation, JOINT_EVIDENCE_35)
