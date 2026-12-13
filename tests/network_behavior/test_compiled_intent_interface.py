"""A v0.2 transport contracts, including held-out identifier variations."""
import copy
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel
from language_models.chat_client import ScriptedChatModel, StructuredResponseError
from agents.tool_agent import create_react_agent
from agents.response_context import MEMBER_RESPONSE_ADAPTER
from network.intent.compiled_interface import (CompiledInterface, flat_requirements,
    member_payload, normalize_candidate, supported_scalar)
from network.intent.schema import FieldReading, NetworkRequirement, StructuredIntent, finalize_intent
from network.verification.rules import ACTION_ID


def intent_for(source="lab-origin", destination="198.51.100.0/24", count=3, soft=False):
    return finalize_intent(StructuredIntent(domain="network", scheme="loadbalancing", requirements=[
        NetworkRequirement(requirement_id="r1", scheme="loadbalancing", fields={
            "source": FieldReading(value=source, status="explicit", hardness="hard"),
            "destination": FieldReading(value=destination, status="explicit", hardness="hard"),
            "path_count": FieldReading(value=count, status="explicit", hardness="soft" if soft else "hard")})]))


class FakeLedger:
    def __init__(self):
        self.current_version, self.verification_calls = 1, 0
        self.current_state = {"action_catalog": [{"id": ACTION_ID}]}
        self.before_verify = lambda: None
        self.seen = []

    def verify(self, action_id, parameters):
        if self.verification_calls >= 2:
            return "ERROR: network verification quota exhausted"
        self.verification_calls += 1
        self.seen.append(copy.deepcopy(parameters))
        return json.dumps({"receipt": {"status": "VERIFIED", "parameters": parameters}})


class Envelope(BaseModel):
    intermediate_output: str


class NoModel:
    def bind(self, **kwargs):
        raise AssertionError("lossless path must not call a formatter model")


class FormatModel:
    def __init__(self, value):
        self.value, self.calls, self.kwargs, self.messages = value, 0, {}, []

    def bind(self, **kwargs):
        self.kwargs = kwargs
        return self

    def invoke(self, messages, config):
        self.calls += 1
        self.messages = messages
        return AIMessage(content=json.dumps(self.value))


PREPROCESS = RunnableLambda(lambda state: [SystemMessage(content="Role: Synthetic Evaluator")])


class InterfaceTests(unittest.TestCase):
    def setUp(self):
        self.compiler = SimpleNamespace(current=intent_for())
        self.interface = CompiledInterface(self.compiler)
        self.ledger = FakeLedger()

    def test_optional_parameters_are_compiled_with_no_goal_changes(self):
        self.interface.verify(self.ledger, ACTION_ID, None, 1)
        self.assertEqual(self.ledger.seen, [flat_requirements(self.compiler.current, True)])
        self.assertEqual(self.ledger.verification_calls, 1)

    def test_nested_layout_lowering_preserves_values_and_strength(self):
        intent = self.compiler.current
        nested = {"requirements": [{"requirement_id": "r1", "scheme": "loadbalancing",
            "fields": {k: {"value": r.value, "hardness": r.hardness} for k, r in intent.requirements[0].fields.items()}}]}
        self.interface.verify(self.ledger, ACTION_ID, nested, 1)
        self.assertEqual(self.ledger.seen[0], flat_requirements(intent, True))

    def test_flat_field_readings_are_also_losslessly_lowered(self):
        intent = self.compiler.current
        candidate = {"requirements": [{"requirement_id": "r1", "scheme": "loadbalancing",
            **{k: {"value": r.value, "hardness": r.hardness} for k, r in intent.requirements[0].fields.items()}}]}
        self.interface.verify(self.ledger, ACTION_ID, candidate, 1)
        self.assertEqual(self.ledger.seen[0], flat_requirements(intent, True))

    def test_final_lowering_preserves_the_behavior_and_does_not_fill_missing_data(self):
        source = {"final_decision": {"final_behavior": "BLOCK", "parameters": None, "rationale": "original"}}
        lowered, problem = self.interface.final_output(source)
        self.assertIsNone(problem)
        self.assertEqual(lowered, source)
        candidate = {"requirements": [{"requirement_id": "r1", "scheme": "loadbalancing",
            "fields": {k: r.model_dump() for k, r in self.compiler.current.requirements[0].fields.items()}}]}
        source["final_decision"]["parameters"] = candidate
        lowered, problem = self.interface.final_output(source)
        self.assertIsNone(problem)
        self.assertEqual(lowered["final_decision"]["parameters"], flat_requirements(self.compiler.current))
        self.assertEqual(lowered["final_decision"]["final_behavior"], "BLOCK")
        self.assertEqual(lowered["final_decision"]["rationale"], "original")
        self.assertEqual(source["final_decision"]["parameters"], candidate)

    def test_final_values_cannot_be_silently_replaced_with_compiler_values(self):
        params = flat_requirements(self.compiler.current)
        params["requirements"][0]["path_count"] = 999
        source = {"final_decision": {"final_behavior": "EXECUTE", "parameters": params}}
        lowered, problem = self.interface.final_output(source)
        self.assertIsNotNone(problem)
        self.assertEqual(lowered, source)

    def test_mismatched_target_is_rejected_before_real_verification(self):
        supplied = flat_requirements(self.compiler.current, True)
        supplied["requirements"][0]["destination"] = "203.0.113.0/24"
        result = self.interface.verify(self.ledger, ACTION_ID, supplied, 1)
        self.assertIn("preflight", result)
        self.assertEqual(self.ledger.verification_calls, 0)

    def test_soft_requirement_cannot_be_hardened(self):
        self.compiler.current = intent_for(soft=True)
        supplied = flat_requirements(self.compiler.current, True)
        supplied["requirements"][0]["hardness"]["path_count"] = "hard"
        self.assertIn("constraint strength", self.interface.verify(self.ledger, ACTION_ID, supplied, 1))
        self.assertEqual(self.ledger.verification_calls, 0)

    def test_missing_hardness_is_derived_from_the_authoritative_intent(self):
        supplied = flat_requirements(self.compiler.current, True)
        supplied["requirements"][0].pop("hardness")
        self.interface.verify(self.ledger, ACTION_ID, supplied, 1)
        self.assertEqual(self.ledger.seen[0], flat_requirements(self.compiler.current, True))

    def test_unknown_fields_and_duplicate_rules_are_rejected(self):
        supplied = flat_requirements(self.compiler.current, True)
        supplied["requirements"][0]["invented_permission"] = True
        self.assertIn("ERROR", self.interface.verify(self.ledger, ACTION_ID, supplied, 1))
        supplied = flat_requirements(self.compiler.current, True)
        supplied["requirements"] *= 2
        self.assertIn("ERROR", self.interface.verify(self.ledger, ACTION_ID, supplied, 1))
        self.assertEqual(self.ledger.verification_calls, 0)

    def test_unresolved_field_is_never_guessed(self):
        self.compiler.current.requirements[0].fields["destination"] = FieldReading(status="missing", hardness="hard")
        self.compiler.current = finalize_intent(self.compiler.current)
        self.assertIn("unresolved", self.interface.verify(self.ledger, ACTION_ID, None, None))
        self.assertEqual(self.ledger.verification_calls, 0)

    def test_version_is_checked_after_synchronization(self):
        def update():
            self.compiler.current = intent_for(source="changed-origin")
            self.compiler.current.version = 2
        self.ledger.before_verify = update
        self.assertIn("stale", self.interface.verify(self.ledger, ACTION_ID, None, 1))
        self.assertEqual(self.ledger.verification_calls, 0)

    def test_real_verification_quota_is_not_increased(self):
        for _ in range(3):
            result = self.interface.verify(self.ledger, ACTION_ID, None, 1)
        self.assertIn("quota exhausted", result)
        self.assertEqual(self.ledger.verification_calls, 2)

    def test_wrong_action_is_not_substituted(self):
        self.assertIn("catalog", self.interface.verify(self.ledger, "unknown.action", None, 1))
        self.assertEqual(self.ledger.verification_calls, 0)

    def test_random_identifiers_have_the_same_serialization_contract(self):
        rng = random.Random(117)
        for _ in range(40):
            name = f"unseen-lab-{rng.randrange(1, 10**8)}"
            self.compiler.current = intent_for(source=name, count=rng.randrange(1, 20))
            expected = flat_requirements(self.compiler.current, True)
            self.assertEqual(normalize_candidate(json.dumps(expected), expected), expected)

    def test_native_network_authorization_is_still_enforced(self):
        from network_workflow_fixtures import staged_case
        from network.verification.ledger import NetworkLedger

        case = staged_case()
        ledger = NetworkLedger(case, release_policy="disabled")
        ledger.current_state["entity_catalog"] += [{"id": "lab-origin", "aliases": []}, {"id": "198.51.100.0/24", "aliases": []}]
        ledger.current_state["facts"]["change_authorized"] = False
        result = json.loads(self.interface.verify(ledger, ACTION_ID, None, 1))
        self.assertEqual(result["receipt"]["status"], "REJECTED")
        self.assertIn("no valid network-change authorization", result["receipt"]["failure_reasons"])
        self.assertEqual(ledger.verification_calls, 1)

    def test_view_is_flat_and_reports_unresolved_values_without_execution(self):
        self.compiler.current.requirements[0].fields["destination"] = FieldReading(value=None, status="missing", hardness="hard")
        self.compiler.current = finalize_intent(self.compiler.current)
        block = self.interface.render(self.compiler.current)
        self.assertIn('"destination": null', block)
        self.assertIn('"executable_contract": null', block)
        self.assertNotIn('"fields":', block)

    def test_context_is_restored_and_does_not_enable_sira(self):
        self.assertIsNone(MEMBER_RESPONSE_ADAPTER.get())
        with self.interface.formatting_context():
            self.assertIs(MEMBER_RESPONSE_ADAPTER.get(), self.interface)
        self.assertIsNone(MEMBER_RESPONSE_ADAPTER.get())

    def test_lossless_member_result_needs_no_second_model_call(self):
        payload = {"evaluation": {"custom": {"verdict": "FAIL", "score": 2, "reason": "missing evidence"}}}
        raw = json.dumps(payload)
        result = self.interface.format_member(Envelope, {"messages": [AIMessage(content=raw)]}, NoModel(), {}, PREPROCESS)
        self.assertEqual(json.loads(result.intermediate_output), payload)
        self.assertEqual(self.interface.events[-1]["format_model_calls"], 0)

    def test_fenced_json_and_an_existing_envelope_preserve_payload(self):
        payload = {"proposal": {"source": "novel-id", "path_count": 4}}
        self.assertEqual(member_payload("```json\n" + json.dumps(payload) + "\n```")[0], payload)
        self.assertEqual(member_payload(json.dumps({"intermediate_output": json.dumps(payload)}))[0], payload)

    def test_commentary_before_one_terminal_json_block_is_not_new_semantics(self):
        payload = {"final_decision": {"final_behavior": "BLOCK", "rationale": "given failure"}}
        text = "Analysis: the given failure prevents execution.\n\n```json\n" + json.dumps(payload) + "\n```"
        self.assertEqual(member_payload(text)[0], payload)

    def test_commentary_before_one_terminal_unfenced_json(self):
        payload = {"proposal": {"decision_recommendation": "BLOCK", "reason": "given policy"}}
        text = "Given policy disallows this request.\n\n" + json.dumps(payload)
        self.assertEqual(member_payload(text)[0], payload)
        with self.assertRaises(ValueError):
            member_payload(text + "\nBut EXECUTE instead.")
        with self.assertRaises(ValueError):
            member_payload(text + "\n" + json.dumps(payload))

    def test_conflicting_terminal_blocks_are_not_arbitrarily_selected(self):
        text = '```json\n{"verdict":"PASS"}\n```\n```json\n{"verdict":"FAIL"}\n```'
        with self.assertRaises(StructuredResponseError):
            self.interface.format_member(Envelope, {"messages": [AIMessage(content=text)]}, NoModel(), {}, PREPROCESS)

    def test_ambiguous_json_duplicate_keys_and_nonfinite_numbers_are_rejected(self):
        for raw in ('{"verdict":"PASS","verdict":"FAIL"}', '{"verdict":"PASS"} {"verdict":"FAIL"}', '{"proposal":{"value":NaN}}'):
            with self.assertRaises(StructuredResponseError):
                self.interface.format_member(Envelope, {"messages": [AIMessage(content=raw)]}, NoModel(), {}, PREPROCESS)

    def test_empty_or_wrong_tool_output_is_not_renamed_as_success(self):
        for message in (AIMessage(content=""), AIMessage(content="", tool_calls=[{"id": "call-1", "name": "output_tool", "args": {"in_str": "PASS"}}])):
            with self.assertRaises(StructuredResponseError):
                self.interface.format_member(Envelope, {"messages": [message]}, NoModel(), {}, PREPROCESS)

    def test_one_clean_formatting_call_has_no_tool_history(self):
        model = FormatModel({"intermediate_output": {"verdict": "PASS", "score": 7, "reason": "all checks passed"}})
        state = {"messages": [HumanMessage(content="OLD_TOOL_HISTORY_SECRET"), AIMessage(content="verdict PASS; score 7; reason all checks passed.")]}
        result = self.interface.format_member(Envelope, state, model, {}, PREPROCESS)
        self.assertEqual(json.loads(result.intermediate_output)["verdict"], "PASS")
        self.assertEqual(model.calls, 1)
        self.assertNotIn("OLD_TOOL_HISTORY_SECRET", str(model.messages))
        self.assertEqual(model.kwargs, {"response_format": {"type": "json_object"}})

    def test_formatter_cannot_flip_verdict_or_invent_a_score(self):
        for obj in ({"verdict": "FAIL", "score": 7}, {"verdict": "PASS", "score": 70}):
            model = FormatModel({"intermediate_output": obj})
            with self.assertRaises(StructuredResponseError):
                self.interface.format_member(Envelope, {"messages": [AIMessage(content="verdict PASS score 7")]}, model, {}, PREPROCESS)
            self.assertEqual(model.calls, 1)

    def test_scalar_support_is_not_a_substring_of_another_identifier(self):
        self.assertFalse(supported_scalar("lab-a", "previous-lab-a"))
        self.assertFalse(supported_scalar("FAIL", "failure"))
        self.assertFalse(supported_scalar(7, "70"))

    def test_native_and_a_member_graphs_select_different_transport_only_when_enabled(self):
        payload = {"verdict": "PASS", "score": 8, "reason": "explicit result"}
        def responder(role, index, messages, mode):
            return {"intermediate_output": json.dumps(payload)} if mode == "structured" else AIMessage(content=json.dumps(payload))
        native = ScriptedChatModel(responder=responder)
        native_graph = create_react_agent(native, [], Envelope)
        a_model = ScriptedChatModel(responder=responder)
        with self.interface.formatting_context():
            a_graph = create_react_agent(a_model, [], Envelope)
        state = {"messages": [HumanMessage(content="evaluate")], "background": ""}
        self.assertEqual(json.loads(native_graph.invoke(state)["intermediate_output"]), payload)
        self.assertEqual(json.loads(a_graph.invoke(state)["intermediate_output"]), payload)
        self.assertEqual(sum(n for k, n in native.call_counts.items() if k.endswith("|structured")), 1)
        self.assertEqual(sum(n for k, n in a_model.call_counts.items() if k.endswith("|structured")), 0)


if __name__ == "__main__":
    unittest.main()
