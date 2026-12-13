"""Regressions for network role routing, prompts and decision semantics."""
from itertools import product
import sys
import unittest
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from language_models.call_audit import CallAudit
from language_models.chat_client import default_role_detector
from network.workflow.team_prompts import NETWORK_VERIFICATION_CONTRACT, build_team_info, team_layout
from network.intent.schema import StructuredIntent, finalize_intent
from network.verification.ledger import NetworkLedger
from network.roles import E1, E2, E3, EVAL_SUPERVISOR, GENERATOR, MAIN_SUPERVISOR, REVISOR
from network.verification.rules import fact_errors
from network_workflow_fixtures import REACHABILITY, scenario


class NetworkDecisionTests(unittest.TestCase):
    def test_team_shape_roles_and_tool_order_for_all_flags(self):
        base_tools = ["environment_query", "verify_network_policy", "output_tool"]
        for h1, h2, h3, hide in product((False, True), repeat=4):
            with self.subTest(h1=h1, h2=h2, h3=h3, hide=hide):
                team, _ = build_team_info("request", h1, h2, h3, hide_runtime_versions=hide)
                self.assertEqual(list(team), ["team", "return", "is_main", "prompt", "additional_prompt",
                                             GENERATOR, REVISOR, "Evaluation"])
                self.assertEqual(team["team"], "Network Main")
                self.assertEqual(team["return"], "FINISH")
                evaluation = team["Evaluation"]
                self.assertEqual(list(evaluation), ["team", "return", "prompt", "additional_prompt", E1, E2, E3])
                self.assertEqual(evaluation["team"], "Network Evaluation")
                self.assertEqual(evaluation["return"], MAIN_SUPERVISOR)
                self.assertEqual(team_layout().supervisors, {
                    MAIN_SUPERVISOR: frozenset((GENERATOR, EVAL_SUPERVISOR, REVISOR)),
                    EVAL_SUPERVISOR: frozenset((E1, E2, E3)),
                })
                workers = ((GENERATOR, team, base_tools), (REVISOR, team, base_tools),
                           (E1, evaluation, ["output_tool"]), (E2, evaluation, ["environment_query", "output_tool"]),
                           (E3, evaluation, base_tools))
                for role, roster, tools in workers:
                    self.assertEqual(roster[role]["tools"], tools)
                    self.assertTrue(roster[role]["prompt"].startswith(f"Role: {role}\n"))
                    self.assertTrue(roster[role]["prompt"].endswith(NETWORK_VERIFICATION_CONTRACT))
                    if roster is evaluation:
                        self.assertIn(f'{{"{role}": {{"verdict":', roster[role]["prompt"])
                self.assertEqual("Current VERIFIED records" in evaluation[E3]["prompt"], hide)
                self.assertEqual("Current VERIFIED records" in team[REVISOR]["prompt"], hide)
                self.assertEqual("Structured intent provided" in team[GENERATOR]["prompt"], h1)
                self.assertEqual("Independent alignment verification" in evaluation["additional_prompt"], h2)
                self.assertEqual("Dynamic decision boundary" in evaluation[E2]["prompt"], h3)

    def test_prompts_preserve_user_text(self):
        text = "Allow payment-router to reach simulator-site."
        self.assertIn(text, build_team_info(text)[0]["prompt"])

    def test_call_audit_and_replay_read_the_same_system_role(self):
        for role in (MAIN_SUPERVISOR, EVAL_SUPERVISOR, GENERATOR, E3):
            with self.subTest(role=role):
                messages = [HumanMessage(content="Role: user-provided text"), SystemMessage(content=f"Role: {role}\n")]
                audit = CallAudit()
                audit.on_chat_model_start({}, [messages], run_id="role-check")
                self.assertEqual(default_role_detector(messages), role)
                self.assertEqual(audit.records_for("role-check")["role"], role)

    def test_isolation_does_not_require_an_available_route(self):
        state = scenario().environment["initial_state"]
        params = {"requirements": [{**REACHABILITY, "effect": "deny"}]}
        state["facts"]["available_paths"] = []
        self.assertFalse(fact_errors(params, state))

    def test_gold_does_not_enter_environment(self):
        c = scenario()
        before = NetworkLedger(c).environment_query()
        c.gold.clear()
        c.task_reference.clear()
        self.assertEqual(before, NetworkLedger(c).environment_query())

    def test_network_schema_has_no_amount_default(self):
        self.assertEqual(finalize_intent(StructuredIntent(domain="network")).missing_required, ["operation"])


if __name__ == "__main__":
    unittest.main()
