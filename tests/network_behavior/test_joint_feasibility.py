"""Coverage of independent joint evidence on a grounded proposal."""

from copy import deepcopy
import unittest

from network.verification.joint_feasibility import JointEvidencePolicy
from network.verification.ledger import NetworkLedger
from network.verification.rules import ACTION_ID, OPERATION
from network_workflow_fixtures import path_case, path_requirements


class JointEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.policy = JointEvidencePolicy()
        self.proposal = {
            "action_id": ACTION_ID,
            "operation": OPERATION,
            "parameters": {"requirements": path_requirements()},
        }

    def test_joint_witness_is_bound_to_candidate_and_state(self):
        ledger = NetworkLedger(path_case())
        evidence = self.policy.review(ledger, self.proposal)
        self.assertEqual(evidence["status"], "WITNESS")
        self.assertEqual(evidence["path_assignments"][0]["path_ids"], ["p1", "p2"])
        self.assertTrue(self.policy.is_current(ledger, self.proposal, evidence))
        altered = deepcopy(evidence)
        altered["reason"] = "A proposed rewrite."
        self.assertFalse(self.policy.is_current(ledger, self.proposal, altered))
        proposed = deepcopy(self.proposal)
        proposed["parameters"]["requirements"][1]["path_count"] = 1
        self.assertFalse(self.policy.is_current(ledger, proposed, evidence))
        self.assertFalse(self.policy.is_current(NetworkLedger(path_case()), self.proposal, evidence))
        ledger.current_state["facts"]["authorization_version"] = 2
        self.assertFalse(self.policy.is_current(ledger, self.proposal, evidence))
        self.assertEqual(ledger.verification_calls, 0)
        self.assertEqual(ledger.receipts, [])

    def test_local_environment_rejection_is_distinct_from_joint_unsat(self):
        ledger = NetworkLedger(path_case(both_through=False))
        evidence = self.policy.review(ledger, self.proposal)
        self.assertEqual(evidence["status"], "UNSAT")
        self.assertEqual(evidence["conflicting_requirements"], ["r1", "r2"])

        ledger = NetworkLedger(path_case())
        ledger.current_state["facts"]["policy_rules"] = [
            {"id": "r-org", "match": {"scheme": "loadbalancing"}, "reason": "Policy prohibition"},
        ]
        evidence = self.policy.review(ledger, self.proposal)
        self.assertEqual(evidence["status"], "LOCAL_BLOCK")
        self.assertEqual(evidence["conflicting_requirements"], ["r2"])
        self.assertIn("r-org", evidence["reason"])

    def test_missing_paths_or_grounding_cannot_prove_unsat(self):
        ledger = NetworkLedger(path_case(both_through=False))
        ledger.current_state["facts"]["available_paths_complete"] = False
        self.assertEqual(self.policy.review(ledger, self.proposal)["status"], "UNKNOWN")
        altered = deepcopy(self.proposal)
        altered["parameters"]["requirements"][0].pop("source")
        self.assertEqual(self.policy.review(NetworkLedger(path_case()), altered)["status"], "UNKNOWN")
        altered["parameters"]["requirements"][0]["source"] = "unresolved-entity"
        self.assertEqual(self.policy.review(NetworkLedger(path_case()), altered)["status"], "UNKNOWN")

    def test_grounded_user_conflict_is_distinct_from_no_network_solution(self):
        ledger = NetworkLedger(path_case())
        self.proposal["parameters"]["requirements"].append({
            "requirement_id": "r3", "scheme": "reachability", "source": "A", "destination": "B",
            "effect": "deny", "hardness": {"effect": "hard"},
        })
        evidence = self.policy.review(ledger, self.proposal)
        self.assertEqual(evidence["status"], "USER_CONFLICT")
        self.assertIn("r3", evidence["conflicting_requirements"])
