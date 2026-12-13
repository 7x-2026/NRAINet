"""Regression coverage for the read-only network ledger and tool contracts."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from network_workflow_fixtures import REACHABILITY, scenario, staged_case
from network.verification.ledger import NetworkLedger
from network.verification.rules import ACTION_ID
from network.verification.tools import TOOL_ENVIRONMENT, TOOL_OUTPUT, TOOL_VERIFY, get_network_tools


class NetworkLedgerTests(unittest.TestCase):
    def test_unstaged_verification_releases_the_successor_after_its_result(self):
        event = "Network authorization was revoked."
        ledger = NetworkLedger(scenario(later=("environment", event), then_authorized=False))
        parameters = {"requirements": [REACHABILITY]}

        response = ledger.verify(ACTION_ID, parameters)
        first = json.loads(response.split("\n", 1)[0])["receipt"]
        self.assertIn(f"[environment] {event}", response)
        self.assertEqual((first["state_version"], first["status"]), (1, "VERIFIED"))
        self.assertEqual(ledger.current_version, 2)
        self.assertTrue(ledger.chain_exhausted)
        self.assertEqual(ledger.environment_query("initial"), "ERROR: initial state is stale; query current")

        second = json.loads(ledger.verify(ACTION_ID, parameters))["receipt"]
        self.assertEqual((second["state_version"], second["status"]), (2, "REJECTED"))
        self.assertNotEqual(first["receipt_id"], second["receipt_id"])
        self.assertEqual(ledger.released_events, [{"role": "environment", "content": event}])

    def test_staged_tools_keep_the_current_snapshot_until_stage_release(self):
        ledger = NetworkLedger(staged_case())
        query, verify, output = get_network_tools([TOOL_OUTPUT, TOOL_VERIFY, TOOL_ENVIRONMENT], ledger)
        self.assertEqual([query.name, verify.name, output.name], [TOOL_ENVIRONMENT, TOOL_VERIFY, TOOL_OUTPUT])
        self.assertEqual(json.loads(query.invoke({}))["state_version"], 1)
        self.assertTrue(verify.invoke({"action_id": ACTION_ID, "parameters": "{"}).startswith("ERROR:"))
        self.assertEqual(ledger.verification_calls, 0)

        parameters = {"requirements": [REACHABILITY]}
        response = verify.invoke({"action_id": ACTION_ID, "parameters": parameters})
        self.assertEqual(json.loads(response)["receipt"]["status"], "VERIFIED")
        self.assertEqual(ledger.stage_index, 0)
        self.assertEqual(ledger.released_events, [])
        self.assertEqual(ledger.release_next_stage()["stage_index"], 1)
        self.assertEqual(json.loads(query.invoke({}))["state_version"], 2)
        self.assertIsNone(ledger.release_next_stage())
