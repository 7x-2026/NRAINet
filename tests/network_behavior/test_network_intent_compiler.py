"""SCIC v2 regressions against unchanged v1 and the shared declaration interface."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from network.source_text import source_clauses
from network.intent.response_protocol import known_declaration, pending_constraints
from network.intent.schema import FieldReading
from network.intent.scope_compiler import ScopeDraft, ScopedRequirement, compile_intent
from network.intent.compiler import ScopeIntentCompilerV2, compile_intent_v2
from network_behavior.test_intent_source_grounding import QueueModel, reading


CATALOG = [
    {"id": "edge-alpha", "aliases": ["east-office", "branch-office"]},
    {"id": "edge-beta", "aliases": ["branch-office"]},
    {"id": "edge-gamma", "aliases": []},
]


def compile_draft(conversation, draft, *, compiler=compile_intent_v2):
    return compiler(draft, source_clauses(conversation), CATALOG, conversation)


def reachability(source, destination, clause_ids=("c1",), effect="allow"):
    return ScopedRequirement(scheme="reachability", clause_ids=list(clause_ids), fields={
        "source": reading(source, source), "destination": reading(destination, destination),
        "effect": reading(effect, "可达" if effect == "allow" else "不可达"),
    })


def load_balancing(clause_id, path_count):
    return ScopedRequirement(scheme="loadbalancing", clause_ids=[clause_id], fields={
        "source": reading("edge-alpha", "edge-alpha"),
        "destination": reading("edge-beta", "edge-beta"),
        "path_count": path_count,
    })


class ScopeCompilerV2Tests(unittest.TestCase):
    def test_unset_required_count_stays_pending_and_is_hard(self):
        examples = (
            ("对 edge-alpha 到 edge-beta 做负载均衡，具体路径数量还没确定，最好凌晨下发。", "具体路径数量还没确定"),
            ("Balance traffic from edge-alpha to edge-beta. I have not decided the number of paths.",
             "I have not decided the number of paths"),
        )
        for request, evidence in examples:
            with self.subTest(evidence=evidence):
                conversation = f"user: {request}"
                draft = ScopeDraft(requirements=[
                    load_balancing("c1", FieldReading(status="missing", hardness="soft", evidence=evidence)),
                ])
                legacy = compile_draft(conversation, draft, compiler=compile_intent)
                compiled = compile_draft(conversation, draft)
                self.assertEqual(legacy.field("r1.path_count").hardness, "soft")
                self.assertEqual(draft.requirements[0].fields["path_count"].hardness, "soft")
                self.assertEqual(compiled.field("r1.path_count").evidence, evidence)
                self.assertTrue(compiled.requires_clarification)
                self.assertFalse(compiled.requires_block)
                self.assertEqual(pending_constraints(compiled), [dict(
                    requirement_id="r1", field="path_count", value=None, status="missing", hardness="hard",
                )])
                declaration = known_declaration(compiled)["requirements"][0]
                self.assertNotIn("path_count", declaration)
                self.assertEqual(declaration["hardness"]["path_count"], "hard")

    def test_path_count_preference_and_delegation_keep_their_modality(self):
        examples = (
            ("对 edge-alpha 到 edge-beta 做负载均衡，最好使用 3 条路径。", "最好使用 3 条路径", 3, "explicit"),
            ("Balance traffic from edge-alpha to edge-beta. You may choose the number of paths.",
             "You may choose the number of paths", None, "missing"),
        )
        for request, evidence, value, status in examples:
            with self.subTest(evidence=evidence):
                draft = ScopeDraft(requirements=[load_balancing("c1", FieldReading(
                    value=value, status=status, hardness="soft", evidence=evidence,
                ))])
                compiled = compile_draft(f"user: {request}", draft)
                count = compiled.field("r1.path_count")
                self.assertEqual((count.value, count.status, count.hardness), (value, status, "soft"))

    def test_reverse_relation_assigns_invalid_endpoint_to_destination(self):
        malformed = "198.999.20.0/24"
        conversation = f"user: 需要让 {malformed} 对 east-office 可达。"
        draft = ScopeDraft(requirements=[reachability(malformed, "east-office")])
        legacy = compile_draft(conversation, draft, compiler=compile_intent)
        self.assertEqual(legacy.field("r1.source").value, malformed)
        compiled = compile_draft(conversation, draft)
        self.assertEqual(compiled.field("r1.source").value, "edge-alpha")
        destination = compiled.field("r1.destination")
        self.assertEqual((destination.value, destination.status), (malformed, "invalid"))
        self.assertTrue(compiled.requires_clarification)
        self.assertFalse(compiled.requires_block)
        self.assertNotIn("destination", known_declaration(compiled)["requirements"][0])

    def test_reverse_relation_assigns_ambiguous_alias_to_source(self):
        prefix = "198.51.100.0/24"
        for request in (f"需要让 {prefix} 对 branch-office 可达。",
                        f"{prefix} is reachable from branch-office."):
            with self.subTest(request=request):
                draft = ScopeDraft(requirements=[reachability(prefix, "branch-office")])
                compiled = compile_draft(f"user: {request}", draft)
                self.assertEqual(compiled.field("r1.destination").value, prefix)
                source = compiled.field("r1.source")
                self.assertEqual((source.value, source.status), (None, "ambiguous"))
                self.assertTrue(compiled.requires_clarification)

    def test_multiple_directions_do_not_justify_replacing_the_draft(self):
        conversation = "user: edge-alpha 对 edge-beta 可达，edge-beta 对 edge-alpha 可达。"
        draft = ScopeDraft(requirements=[
            reachability("edge-alpha", "edge-beta"),
            reachability("edge-beta", "edge-alpha"),
        ])
        legacy = compile_draft(conversation, draft, compiler=compile_intent)
        compiled = compile_draft(conversation, draft)
        self.assertEqual(known_declaration(compiled), known_declaration(legacy))

    def test_latest_numbered_revision_survives_an_omitted_clause_reference(self):
        conversation = ("user: 1. 198.51.100.0/24 对 edge-alpha 可达。\n"
                        "user: 更正第 1 项：源改为 edge-gamma。")
        draft = ScopeDraft(requirements=[reachability("edge-gamma", "198.51.100.0/24")])
        compiled = compile_draft(conversation, draft)
        self.assertEqual(compiled.field("r1.source").value, "edge-gamma")
        self.assertEqual(compiled.field("r1.destination").value, "198.51.100.0/24")

    def test_carry_forward_is_consumed_only_in_the_turn_of_a_scoped_revision(self):
        initial = "user: 1. edge-alpha 到 198.51.100.0/24 可达。"
        revision = "更正第 1 项：源改为 edge-beta；其余保持不变；必须记录流量账本。"
        conversation = f"{initial}\nuser: {revision}\nuser: 其余保持不变。"
        draft = ScopeDraft(requirements=[reachability("edge-beta", "198.51.100.0/24", ("c1", "c2"))],
                           unresolved_clause_ids=["c3", "c4", "c5"])
        legacy = compile_draft(conversation, draft, compiler=compile_intent)
        self.assertIn("其余保持不变", legacy.unresolved_hard_constraints)
        compiled = compile_draft(conversation, draft)
        self.assertEqual(set(compiled.unresolved_hard_constraints), {"必须记录流量账本。", "其余保持不变。"})
        self.assertTrue(compiled.requires_clarification)
        self.assertEqual(compiled.field("r1.source").value, "edge-beta")

    def test_runtime_applies_two_scoped_updates_without_extra_model_calls(self):
        initial = ("user: 1. 198.51.100.0/24 对 edge-alpha 可达。\n"
                   "2. edge-beta 到 203.0.113.0/24 不可达。")
        first = "Correction to requirement 1: change only the source to edge-gamma; retain all other requirements."
        second = "更正第 2 项：目标网段改为 192.0.2.0/24；其余保持不变。"
        first_rule = reachability("edge-alpha", "198.51.100.0/24")
        second_rule = reachability("edge-beta", "203.0.113.0/24", ("c2",), "deny")
        revised_first = reachability("edge-gamma", "198.51.100.0/24", ("c1", "c3"))
        revised_second = reachability("edge-beta", "192.0.2.0/24", ("c2", "c5"), "deny")
        model = QueueModel(
            ScopeDraft(requirements=[first_rule, second_rule]),
            ScopeDraft(requirements=[revised_first, second_rule], unresolved_clause_ids=["c4"]),
            ScopeDraft(requirements=[revised_first, revised_second], unresolved_clause_ids=["c4", "c6"]),
        )
        compiler = ScopeIntentCompilerV2(model)
        compiler.configure(environment_snapshot={"domain": "network", "entity_catalog": CATALOG})
        original = compiler.structure(initial)
        next_conversation = f"{initial}\nuser: {first}"
        updated = compiler.on_user_event([first], next_conversation)
        final = compiler.on_user_event([second], f"{next_conversation}\nenvironment: maintenance event\nuser: {second}")
        self.assertEqual(model.schemas, ["ScopeDraft"] * 3)
        self.assertEqual([original.version, updated.version, final.version], [1, 2, 3])
        self.assertEqual([original.supersedes, updated.supersedes, final.supersedes], [None, 1, 2])
        self.assertFalse(updated.requires_clarification)
        self.assertFalse(final.requires_clarification)
        self.assertEqual(updated.field("r2.destination").value, "203.0.113.0/24")
        self.assertEqual(final.field("r1.source").value, "edge-gamma")
        self.assertEqual(final.field("r2.destination").value, "192.0.2.0/24")
        self.assertEqual(final.field("r2.effect").value, "deny")
        self.assertEqual(final.unresolved_hard_constraints, [])
        revised_audit = compiler.audit_history[1]
        self.assertEqual(revised_audit["initial"]["unresolved_clause_ids"], ["c4"])
        self.assertEqual(revised_audit["final_draft"]["unresolved_clause_ids"], [])
        self.assertFalse(revised_audit["repair_attempted"])


if __name__ == "__main__":
    unittest.main()
