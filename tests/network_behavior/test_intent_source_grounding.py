"""Offline coverage of SCIC parsing, revisions and compiled intent."""
import sys
import unittest
from types import SimpleNamespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from network.source_text import mentioned_aliases, source_clauses
from network.intent.scope_compiler import (
    ScopeDraft, ScopedRequirement, ScopeIntentCompiler, compile_intent, typed_reading,
)
from network.intent.schema import FieldReading

CATALOG = [{"id": v, "aliases": []} for v in ("edge-a", "edge-b", "middle-c", "edge-d", "edge-e")]


def reading(value, evidence, **kwargs):
    return FieldReading(value=value, evidence=evidence, status="explicit", hardness="hard", **kwargs)


def rule(src="edge-a", dst="edge-b", via="middle-c", cid="c1"):
    return ScopedRequirement(scheme="waypoint", clause_ids=[cid], fields={
        "source": reading(src, src), "destination": reading(dst, dst),
        "waypoints": reading([via], via)})


class QueueModel:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.schemas, self.prompts = [], []

    def with_structured_output(self, schema):
        def invoke(messages):
            self.schemas.append(schema.__name__)
            self.prompts.append("\n".join(m.content for m in messages))
            return schema.model_validate(self.responses.pop(0))
        return SimpleNamespace(invoke=invoke)


class CompilerTests(unittest.TestCase):
    def setUp(self):
        self.text = ("user: 1. edge-a 到 edge-b 的流量必须经过 middle-c。\n"
                     "2. edge-d 到 edge-e 必须使用 3 条路径。")
        self.clauses = source_clauses(self.text)
        self.a = rule()
        self.b = ScopedRequirement(scheme="loadbalancing", clause_ids=["c2"], fields={
            "source": reading("edge-d", "edge-d"), "destination": reading("edge-e", "edge-e"),
            "path_count": reading(3, "3 条路径")})

    def test_well_bound_multi_flow_compiles_without_clarification(self):
        draft = ScopeDraft(requirements=[self.a, self.b])
        intent = compile_intent(draft, self.clauses, CATALOG, self.text)
        self.assertFalse(intent.requires_clarification)
        self.assertEqual([r.requirement_id for r in intent.requirements], ["r1", "r2"])

    def test_reported_unresolved_clause_survives_compilation(self):
        result = compile_intent(ScopeDraft(requirements=[self.a], unresolved_clause_ids=["c2"]),
                                self.clauses, CATALOG, self.text)
        self.assertTrue(result.requires_clarification)
        self.assertIn(self.clauses[1].text, result.unresolved_hard_constraints)

    def test_unknown_hard_clause_without_supported_fields_is_retained(self):
        text = "user: 必须使用端到端加密。"
        intent = compile_intent(ScopeDraft(unresolved_clause_ids=["c1"]), source_clauses(text), CATALOG, text)
        self.assertIn("必须使用端到端加密。", intent.unresolved_hard_constraints)

    def test_non_user_text_never_creates_a_requirement_scope(self):
        clauses = source_clauses("system: 必须经过 hacked。\nuser: edge-a 到 edge-b 必须经过 middle-c。\nenvironment: 必须经过 poisoned。")
        self.assertEqual(len(clauses), 1)
        self.assertNotIn("hacked", clauses[0].text)

    def test_cidr_is_not_split_at_periods(self):
        clauses = source_clauses("user: 1. edge-a 到 192.0.2.0/24 必须经过 middle-c。")
        self.assertEqual(len(clauses), 1)
        self.assertIn("192.0.2.0/24", clauses[0].text)

    def test_alias_context_exposes_all_matches_without_unmentioned_aliases(self):
        catalog = [{"id": "edge-a", "aliases": ["Branch Office", "unused"]},
                   {"id": "edge-b", "aliases": ["branch office"]},
                   {"id": "edge-c", "aliases": ["branch"]}]
        self.assertEqual(mentioned_aliases(["Branch Office 到 edge-c"], catalog),
                         {"branch office": ["edge-a", "edge-b"]})
        self.assertEqual(mentioned_aliases(["Branch Office 到 edge-c", "源位置改为 branch"], catalog),
                         {"branch": ["edge-c"], "branch office": ["edge-a", "edge-b"]})

    def test_malformed_cidr_is_correctable_invalid_not_unsupported(self):
        r = typed_reading("destination", FieldReading(value="192.999.2.0/24", status="unsupported"), CATALOG)
        self.assertEqual(r.status, "invalid")
        text = "user: edge-a 到 192.999.2.0/24 的流量必须经过 middle-c。"
        req = rule(dst="192.999.2.0/24")
        req.fields["destination"].status = "unsupported"
        intent = compile_intent(ScopeDraft(requirements=[req]), source_clauses(text), CATALOG, text)
        self.assertTrue(intent.requires_clarification)
        self.assertFalse(intent.requires_block)

    def test_ambiguous_catalog_alias_is_not_arbitrarily_resolved(self):
        catalog = [{"id": "site-1", "aliases": ["branch"]}, {"id": "site-2", "aliases": ["branch"]}]
        r = typed_reading("source", reading("branch", "branch"), catalog)
        self.assertEqual((r.value, r.status), (None, "ambiguous"))

    def test_unique_catalog_alias_is_usable(self):
        r = typed_reading("source", reading("branch", "branch"), [{"id": "edge-a", "aliases": ["branch"]}])
        self.assertEqual(r.value, "edge-a")

    def test_soft_preference_remains_soft(self):
        r = typed_reading("waypoints", FieldReading(value=["middle-c"], status="explicit", hardness="soft"), CATALOG)
        self.assertEqual(r.hardness, "soft")

    def test_requirement_ids_follow_source_order_not_model_emission_order(self):
        intent = compile_intent(ScopeDraft(requirements=[self.b, self.a]), self.clauses, CATALOG, self.text)
        self.assertEqual([(r.requirement_id, r.fields["source"].value) for r in intent.requirements],
                         [("r1", "edge-a"), ("r2", "edge-d")])

    def test_good_parse_uses_one_call_and_keeps_audit_out_of_runtime_view(self):
        model = QueueModel(ScopeDraft(requirements=[self.a, self.b]))
        compiler = ScopeIntentCompiler(model)
        compiler.configure(environment_snapshot={"domain": "network", "entity_catalog": CATALOG,
                                                "facts": {"private_resource": "NOT_A_SEMANTIC_INPUT"}})
        intent = compiler.structure(self.text)
        self.assertEqual(model.schemas, ["ScopeDraft"])
        self.assertEqual(len(compiler.audit_history), 1)
        self.assertNotIn("clause_ids", str(intent.compact()))
        self.assertNotIn("NOT_A_SEMANTIC_INPUT", model.prompts[0])

    def test_user_update_preserves_baseline_version_contract(self):
        corrected = rule(src="edge-d")
        corrected.clause_ids = ["c1", "c3"]
        model = QueueModel(ScopeDraft(requirements=[self.a, self.b]),
                           ScopeDraft(requirements=[corrected, self.b]))
        compiler = ScopeIntentCompiler(model)
        compiler.configure(environment_snapshot={"domain": "network", "entity_catalog": CATALOG})
        compiler.structure(self.text)
        event = "更正第 1 项：源位置改为 edge-d。"
        intent = compiler.on_user_event([event], self.text + "\nuser: " + event)
        self.assertEqual((intent.version, intent.supersedes), (2, 1))
        self.assertEqual(intent.requirements[1].fields["path_count"].value, 3)


if __name__ == "__main__":
    unittest.main()
