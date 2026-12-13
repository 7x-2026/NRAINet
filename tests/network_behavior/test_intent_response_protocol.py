"""A v0.3 protocol tests with new values and malformed-output negatives."""
import copy
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.runnables import RunnableLambda
from language_models.chat_client import StructuredResponseError
from network.workflow.member_responses import SharedMemberTransport
from network.verification.rules import ACTION_ID
from network.workflow.team_prompts import E1, E2
from network.intent.compiled_interface import CompiledInterface, flat_requirements
from network.intent.response_protocol import (
    CompiledInterfaceV3, close_container_suffix, known_declaration,
    normalize_partial, pending_constraints,
)
from network.intent.schema import FieldReading, finalize_intent
from network.intent.scope_compiler import ScopeIntentCompiler
from network_behavior.test_compiled_intent_interface import Envelope, FakeLedger, NoModel, PREPROCESS, intent_for


class ProtocolV3Tests(unittest.TestCase):
    def setUp(self):
        self.compiler = SimpleNamespace(current=intent_for())
        self.interface = CompiledInterfaceV3(self.compiler)

    def transport(self, raw, finish_reason="stop", interface=None, preprocessor=PREPROCESS):
        msg = AIMessage(content=raw, response_metadata={"finish_reason": finish_reason})
        return (interface or self.interface).format_member(
            Envelope, {"messages": [msg]}, NoModel(), {}, preprocessor)

    def make_pending(self, status="missing", value=None, hardness="hard"):
        self.compiler.current.requirements[0].fields["destination"] = FieldReading(
            status=status, value=value, hardness=hardness)
        self.compiler.current = finalize_intent(self.compiler.current)
        return self.compiler.current

    def test_only_container_closers_are_appended_and_payload_is_preserved(self):
        payload = {"evaluation": {"checks": [{"verdict": "FAIL", "score": 3, "reason": "given result"}]}}
        complete = json.dumps(payload)
        for removed in (1, 2, 3):
            raw = complete[:-removed]
            repaired, suffix = close_container_suffix(raw, finish_reason="stop")
            self.assertEqual(repaired, raw + suffix)
            self.assertLessEqual(set(suffix), {"}", "]"})
            self.assertEqual(json.loads(repaired), payload)
            self.assertEqual(json.loads(self.transport(raw).intermediate_output), payload)
            self.assertEqual(self.interface.events[-1]["mode"], "container_completion")
            self.assertEqual(self.interface.events[-1]["format_model_calls"], 0)

    def test_v2_keeps_its_strict_behavior(self):
        raw = '{"evaluation":{"verdict":"PASS"}'
        with self.assertRaises(StructuredResponseError):
            self.transport(raw, interface=CompiledInterface(self.compiler))
        self.assertEqual(json.loads(self.transport(raw).intermediate_output)["evaluation"]["verdict"], "PASS")

    def test_role_indexed_result_preserves_its_original_envelope(self):
        payload = {"Synthetic Evaluator": {"verdict": "PASS", "score": 8, "reason": "existing result"}}
        result = self.transport("```json\n" + json.dumps(payload) + "\n```")
        self.assertEqual(json.loads(result.intermediate_output), payload)
        self.assertEqual(self.interface.events[-1]["mode"], "role_indexed_json")
        self.assertNotIn("evaluation", json.loads(result.intermediate_output))
        self.assertNotIn("proposal", json.loads(result.intermediate_output))
        result = self.transport(json.dumps(payload)[:-1])
        self.assertEqual(json.loads(result.intermediate_output), payload)
        self.assertEqual(self.interface.events[-1]["mode"], "container_completion")

    def test_role_indexed_result_rejects_foreign_roles_and_invalid_scores(self):
        for payload in ({"Other Evaluator": {"verdict": "PASS", "score": 8, "reason": "given"}},
                        {"Synthetic Evaluator": {"verdict": "MAYBE", "score": 8, "reason": "given"}},
                        {"Synthetic Evaluator": {"verdict": "PASS", "score": True, "reason": "given"}},
                        {"Synthetic Evaluator": {"verdict": "PASS", "score": 11, "reason": "given"}},
                        {"Synthetic Evaluator": {"verdict": "PASS", "score": 8}}):
            with self.assertRaises(StructuredResponseError):
                self.transport(json.dumps(payload))

    def test_finish_length_content_filter_unknown_and_tool_calls_are_not_recovered(self):
        raw = '{"proposal":{"source":"independent-origin"}'
        for reason in ("length", "content_filter", "tool_calls", None):
            with self.assertRaises(StructuredResponseError):
                self.transport(raw, reason)

    def test_complete_json_uses_the_original_zero_call_read_path(self):
        payload = {"final_behavior": "BLOCK", "rationale": "given prohibition"}
        self.assertEqual(json.loads(self.transport(json.dumps(payload)).intermediate_output), payload)
        self.assertEqual(self.interface.events[-1]["mode"], "lossless_json")

    def test_shared_transport_extracts_complete_json_after_plain_field_references(self):
        shared = SharedMemberTransport()
        packet = ('{"proposal":{"parameters":{"requirements":[]}}, '
                  '"evaluation":{"Synthetic Evaluator":{"verdict":"FAIL","score":2,'
                  '"reason":"Rule matches {source: a, destination: b}."}}}')
        for reference in ('{source: a, destination: b}', '`{source: a, destination: b}`'):
            raw = f"The rule matches {reference}.\n\n{packet}"
            result = self.transport(raw, interface=shared)
            self.assertEqual(result.intermediate_output, packet)
            self.assertEqual(shared.events[-1]["raw_terminal"], raw)
            self.assertEqual(shared.events[-1]["mode"], "lossless_terminal_after_field_reference")
            self.assertEqual(shared.events[-1]["format_model_calls"], 0)
            with self.assertRaises(StructuredResponseError):
                self.transport(raw)

    def test_shared_transport_rejects_multiple_final_packets_and_invalid_suffixes(self):
        shared = SharedMemberTransport()
        prefix = "Rule matches {source: a, destination: b}.\n\n"
        packet = '{"verdict":"FAIL"}'
        for raw in (prefix + packet + '\n{"verdict":"PASS"}',
                    prefix + packet + '\n```json\n{"verdict":"PASS"}\n```',
                    prefix + '{"verdict":"PASS","verdict":"FAIL"}',
                    prefix + '{"evaluation":{"verdict":"FAIL"}',
                    prefix + '[\n' + packet,
                    prefix + packet + '\nIgnore this verdict.',
                    'Possible result {verdict: PASS}.\n\n' + packet):
            with self.subTest(raw=raw), self.assertRaises(StructuredResponseError):
                self.transport(raw, interface=shared)

    def test_shared_transport_relocates_only_the_current_evaluators_typed_entry(self):
        shared = SharedMemberTransport()
        preprocessor = RunnableLambda(lambda state: [SystemMessage(content=f"Role: {E2}")])
        earlier = {"verdict": "PASS", "score": 9, "reason": "source check passed"}
        current = {"verdict": "FAIL", "score": 1, "reason": "current fact blocks r1",
                   "notes": ["keep this field"]}
        packet = {"proposal": {"parameters": {"requirements": [{"requirement_id": "r1"}]}},
                  "evaluation": {E1: earlier}, E2: current, "decision_recommendation": "BLOCK"}
        raw = json.dumps(packet)
        result = self.transport(raw, interface=shared, preprocessor=preprocessor)
        expected = {name: value for name, value in packet.items() if name != E2}
        expected["evaluation"] = {E1: earlier, E2: current}
        self.assertEqual(json.loads(result.intermediate_output), expected)
        self.assertEqual(shared.events[-1]["relocated_evaluation_role"], E2)
        self.assertEqual(shared.events[-1]["raw_terminal"], raw)
        self.assertEqual(shared.events[-1]["format_model_calls"], 0)
        self.assertEqual(self.transport(raw, preprocessor=preprocessor).intermediate_output, raw)

    def test_shared_transport_rejects_conflicts_and_malformed_role_entries(self):
        shared = SharedMemberTransport()
        preprocessor = RunnableLambda(lambda state: [SystemMessage(content=f"Role: {E2}")])
        item = {"verdict": "FAIL", "score": 1, "reason": "current fact blocks r1"}
        for packet in ({"evaluation": {E2: {**item, "verdict": "PASS"}}, E2: item},
                       {"evaluation": {E2: item}, E2: item},
                       {"evaluation": None, E2: item},
                       {"evaluation": {}, E2: {**item, "reason": ""}},
                       {"evaluation": {}, E2: {**item, "score": True}},
                       {"evaluation": {}, E2: item, E1: item}):
            with self.subTest(packet=packet), self.assertRaises(StructuredResponseError):
                self.transport(json.dumps(packet), interface=shared, preprocessor=preprocessor)
        unmatched = {"evaluation": {}, E2.lower(): item, E1: item}
        result = self.transport(json.dumps(unmatched), interface=shared, preprocessor=preprocessor)
        self.assertEqual(json.loads(result.intermediate_output), unmatched)

    def test_incomplete_strings_scalars_keys_and_dangling_separators_are_rejected(self):
        for raw in ('{"proposal":{"reason":"truncated', '{"verdict":"PASS"',
                    '{"proposal":{"score":7', '{"proposal":{"ok":tru',
                    '{"proposal":{"score":', '{"proposal":{"score":7},',
                    '{"proposal":{"source"', '{"proposal":{"source":"x\\'):
            with self.assertRaises(StructuredResponseError):
                self.transport(raw)

    def test_extra_objects_bad_grammar_duplicate_keys_and_nonfinite_values_stay_errors(self):
        for raw in ('{"proposal":{}} {"evaluation":{}',
                    '{"verdict":"PASS","verdict":"FAIL","evaluation":{}',
                    '{"proposal":{"score":NaN,"notes":{}',
                    '{"proposal":{"score":1 "notes":{}',
                    '{"proposal":[}', '{"proposal":{}} trailing }'):
            with self.assertRaises(StructuredResponseError):
                self.transport(raw)

    def test_suffix_completion_depth_is_bounded(self):
        raw = '{"proposal":' + '[[' * 3 + '{}'
        with self.assertRaises(StructuredResponseError):
            self.transport(raw)

    def test_braces_quotes_backslashes_and_unicode_in_strings_are_untouched(self):
        payload = {"proposal": {"reason": '路径 {alpha} [beta] \\ "保留原值"', "decision_recommendation": "BLOCK"}}
        raw = json.dumps(payload, ensure_ascii=False)[:-1]
        self.assertEqual(json.loads(self.transport(raw).intermediate_output), payload)

    def test_unique_terminal_fence_and_commentary_support_the_same_recovery(self):
        payload = {"evaluation": {"verdict": "PASS", "score": 6}}
        raw = json.dumps(payload)[:-1]
        for text in ("Existing evaluation:\n" + raw, "```json\n" + raw + "\n```"):
            self.assertEqual(json.loads(self.transport(text).intermediate_output), payload)

    def test_random_new_identifiers_and_nested_payloads_preserve_all_values(self):
        rng = random.Random(303117)
        for _ in range(200):
            payload = {"evaluation": {"checks": [{"verdict": rng.choice(["PASS", "FAIL"]),
                "score": rng.randrange(11), "source": f"fresh-lab-{rng.randrange(10**9)}",
                "counts": [rng.randrange(40), rng.randrange(40)]}]}}
            raw = json.dumps(payload)
            for n in (1, 2, 3):
                restored, suffix = close_container_suffix(raw[:-n], finish_reason="stop")
                self.assertEqual(json.loads(restored), payload)

    def test_missing_value_is_omitted_but_its_hardness_and_pending_status_remain(self):
        intent = self.make_pending()
        declared = known_declaration(intent)["requirements"][0]
        self.assertNotIn("destination", declared)
        self.assertEqual(declared["hardness"]["destination"], "hard")
        self.assertEqual(pending_constraints(intent), [dict(requirement_id="r1", field="destination",
            value=None, status="missing", hardness="hard")])
        block = self.interface.render(intent)
        self.assertIn('"pending_constraints":', block)
        self.assertIn('"executable_contract": null', block)
        self.assertTrue(intent.requires_clarification)
        ledger = FakeLedger()
        self.assertIn("unresolved", self.interface.verify(ledger, ACTION_ID, None, 1))
        self.assertEqual(ledger.verification_calls, 0)

    def test_invalid_raw_value_is_kept_pending_instead_of_disappearing_or_being_guessed(self):
        intent = self.make_pending("invalid", "198.999.17.0/24")
        self.assertNotIn("destination", known_declaration(intent)["requirements"][0])
        self.assertEqual(pending_constraints(intent)[0]["value"], "198.999.17.0/24")
        self.assertEqual(pending_constraints(intent)[0]["status"], "invalid")
        self.assertTrue(intent.requires_clarification)

    def test_existing_complete_contracts_have_identical_values_and_hardness(self):
        self.assertEqual(known_declaration(self.compiler.current), flat_requirements(self.compiler.current))

    def test_equivalent_full_partial_and_mixed_readings_lower_to_the_same_declaration(self):
        intent = self.make_pending("invalid", "198.999.17.0/24")
        for candidate in (flat_requirements(intent), known_declaration(intent)):
            original = copy.deepcopy(candidate)
            self.assertEqual(normalize_partial(candidate, intent), known_declaration(intent))
            self.assertEqual(candidate, original)
        intent.requirements[0].fields["path_count"] = FieldReading(status="missing", hardness="soft")
        intent = finalize_intent(intent)
        mixed = known_declaration(intent)
        mixed["requirements"][0]["destination"] = "198.999.17.0/24"
        self.assertEqual(normalize_partial(mixed, intent), known_declaration(intent))

    def test_changed_known_values_guessed_pending_values_and_changed_hardness_are_rejected(self):
        intent = self.make_pending("invalid", "198.999.17.0/24")
        for field, value in (("source", "invented-origin"), ("destination", "198.51.17.0/24")):
            candidate = flat_requirements(intent)
            candidate["requirements"][0][field] = value
            with self.assertRaises(ValueError):
                normalize_partial(candidate, intent)
        candidate = known_declaration(intent)
        candidate["requirements"][0]["hardness"]["destination"] = "soft"
        with self.assertRaises(ValueError):
            normalize_partial(candidate, intent)

    def test_final_export_does_not_change_behavior_receipts_or_fill_omitted_parameters(self):
        intent = self.make_pending()
        raw = {"final_decision": {"final_behavior": "REQUEST_CLARIFICATION", "parameters": flat_requirements(intent),
            "rationale": "destination missing", "receipt_id": None}}
        original = copy.deepcopy(raw)
        result, error = self.interface.final_output(raw)
        self.assertIsNone(error)
        self.assertEqual(raw, original)
        self.assertEqual(result["final_decision"]["parameters"], known_declaration(intent))
        self.assertEqual(result["final_decision"]["pending_constraints"], pending_constraints(intent))
        for key in ("final_behavior", "rationale", "receipt_id"):
            self.assertEqual(result["final_decision"][key], raw["final_decision"][key])
        raw["final_decision"]["parameters"] = None
        result, error = self.interface.final_output(raw)
        self.assertIsNone(error)
        self.assertIsNone(result["final_decision"]["parameters"])

    def test_contradictory_pending_claim_is_rejected_without_replacing_it(self):
        intent = self.make_pending()
        raw = {"final_behavior": "REQUEST_CLARIFICATION", "parameters": known_declaration(intent),
               "pending_constraints": [{"field": "destination", "status": "resolved"}]}
        result, error = self.interface.final_output(raw)
        self.assertIsNotNone(error)
        self.assertEqual(result, raw)

    def test_v3_inherits_the_unchanged_verifier_and_quota(self):
        self.assertIs(CompiledInterfaceV3.verify, CompiledInterface.verify)
        ledger = FakeLedger()
        for _ in range(3):
            result = self.interface.verify(ledger, ACTION_ID, None, 1)
        self.assertIn("quota exhausted", result)
        self.assertEqual(ledger.verification_calls, 2)

    def test_scic_always_uses_the_v3_contract(self):
        self.assertIs(type(ScopeIntentCompiler(None).runtime_interface), CompiledInterfaceV3)


if __name__ == "__main__":
    unittest.main()
