"""Exact verification reuse for the H2.7 stage-bound tool adapter."""

import json
import unittest
from copy import deepcopy

from network.cases import STAGED_NETWORK_ENVIRONMENT, STAGED_NETWORK_PROTOCOL
from network.verification.ledger import NetworkLedger
from network.verification.rules import ACTION_ID
from network_workflow_fixtures import BALANCING, REACHABILITY, scenario


def unsupported_case():
    case = scenario()
    case.dataset_kind = "dynamic"
    initial = case.environment["initial_state"]
    initial["facts"]["capabilities"].update(reachability=False, loadbalancing=False)
    initial["facts"]["available_paths"] *= 2
    updated = deepcopy(initial)
    updated["state_version"] = 2
    updated["facts"]["capabilities"]["waypoint"] = True
    case.conversation.extend([
        {"turn_id": 2, "role": "user", "content": "Add a waypoint preference for this request."},
        {"turn_id": 3, "role": "environment", "content": "Waypoint capability is now enabled."},
    ])
    case.environment.update(schema_version=STAGED_NETWORK_ENVIRONMENT, event_timeline=[
        {"event_id": "user-update", "turn_ids": [2]},
        {"event_id": "environment-update", "turn_ids": [3], "state": updated},
    ])
    case.runtime_policy.update(protocol=STAGED_NETWORK_PROTOCOL, event_completion="one_batch_per_finish",
                               verification_max_calls=3)
    return case


class RejectedVerificationTests(unittest.TestCase):
    def test_reuses_the_same_rejected_receipt_only_within_its_stage(self):
        for requirement in ({**REACHABILITY, "effect": "deny"}, {**BALANCING, "path_count": 4}):
            with self.subTest(scheme=requirement["scheme"]):
                params = {"requirements": [requirement]}
                old = NetworkLedger(unsupported_case())
                candidate = NetworkLedger(unsupported_case(), reuse_rejected_verifications=True)

                legacy_results = [old.verify(ACTION_ID, params) for _ in range(3)]
                cached_results = [candidate.verify(ACTION_ID, params) for _ in range(3)]
                self.assertEqual(legacy_results, cached_results)
                self.assertEqual(old.verification_calls, 3)
                self.assertEqual(candidate.verification_calls, 1)
                self.assertEqual(candidate.receipts[0]["status"], "REJECTED")
                self.assertEqual(candidate.receipts[0]["failure_reasons"], [
                    f"unsupported capability: {requirement['scheme']}",
                ])
                self.assertEqual([item.get("cache_hit", False) for item in candidate.tool_log], [False, True, True])

                candidate.release_next_stage()
                candidate.verify(ACTION_ID, params)
                candidate.release_next_stage()
                latest = candidate.verify(ACTION_ID, params)
                self.assertEqual(candidate.verification_calls, 3)
                self.assertEqual([r["state_version"] for r in candidate.receipts], [1, 1, 2])
                self.assertEqual(len({r["receipt_id"] for r in candidate.receipts}), 3)
                self.assertEqual(candidate.verify(ACTION_ID, params), latest)
                self.assertEqual(candidate.verify(ACTION_ID, {"requirements": []}),
                                 "ERROR: network verification quota exhausted")

    def test_exact_binding_ignores_json_key_order_and_preserves_value_types(self):
        ledger = NetworkLedger(unsupported_case(), reuse_rejected_verifications=True)
        numeric = {**BALANCING, "path_count": 1}
        ordered_differently = dict(reversed(list(numeric.items())))
        first = ledger.verify(ACTION_ID, {"requirements": [numeric]})
        self.assertEqual(ledger.verify(ACTION_ID, {"requirements": [ordered_differently]}), first)
        malformed = ledger.verify(ACTION_ID, {"requirements": [{**numeric, "path_count": True}]})
        self.assertNotEqual(json.loads(first)["receipt"]["receipt_id"], json.loads(malformed)["receipt"]["receipt_id"])
        self.assertIn("path_count must be a positive integer", json.loads(malformed)["receipt"]["failure_reasons"])
        self.assertEqual(ledger.verification_calls, 2)
