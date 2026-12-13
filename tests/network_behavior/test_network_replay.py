"""Exercise the scripted baseline through both member response transports."""
import copy
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from experiments import case_worker as run_experiment
from network.cases import load_cases
from network.workflow.component_setup import build_hooks
from network.workflow.scripted_replay import build_network_replay
from network.workflow.team_prompts import EVAL_MEMBERS, GENERATOR, REVISOR
from network.workflow.case_runner import run_case
from scoring.fixed_metrics_v1 import METRIC_PROTOCOL

DATASET = ROOT / "datasets/netpolicyshift/network_1000.jsonl"
STAGED_CASE_IDS = {"net-v02-0005", "net-v02-0003", "net-v02-0002"}


class NetworkReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.examples = [(index, case) for index, case in enumerate(load_cases(str(DATASET)))
                        if case.case_id in STAGED_CASE_IDS]

    def assert_decision(self, prediction, case):
        self.assertIsNone(prediction["failure"], prediction["failure_detail"])
        self.assertEqual(prediction["final_behavior"], case.gold["expected_behavior"])
        self.assertEqual(len(prediction["released_events"]), len(case.event_timeline))
        if prediction["final_behavior"] == "EXECUTE":
            self.assertEqual(prediction["receipt"]["status"], "VERIFIED")
            self.assertEqual(prediction["receipt"]["receipt_id"], prediction["receipt_id"])

    def assert_shared_results(self, events):
        self.assertTrue(events)
        for event in events:
            self.assertEqual(event["status"], "accepted")
            self.assertEqual(event["format_model_calls"], 0)

    def test_staged_worker_replay_in_both_baseline_formats(self):
        self.assertEqual({len(case.event_timeline) for _, case in self.examples}, {0, 1, 2})
        with tempfile.TemporaryDirectory() as directory:
            for member_transport in ("default", "shared-v3"):
                for minimal in (False, True):
                    with self.subTest(member_transport=member_transport, minimal=minimal):
                        output = Path(directory) / f"{member_transport}-{minimal}"
                        argv = ["runner", "--mock", "--input", str(DATASET), "--output", str(output),
                                "--config", str(ROOT / "config/runtime.ini"), "--split", "all",
                                "--member-transport", member_transport, "--evaluation-protocol", METRIC_PROTOCOL,
                                "--case-index", *(str(index) for index, _ in self.examples)]
                        if minimal:
                            argv.append("--minimal-network-format-v2")
                        with patch.object(sys, "argv", argv), redirect_stdout(StringIO()), \
                                patch.object(run_experiment, "load_llm", side_effect=AssertionError("provider called")):
                            self.assertEqual(run_experiment.main(), 0)
                        for _, case in self.examples:
                            case_dir = output / "cases" / case.case_id
                            prediction = json.loads((case_dir / "prediction.json").read_text(encoding="utf-8"))
                            self.assert_decision(prediction, case)
                            if member_transport == "shared-v3":
                                audit = case_dir / "attempts" / "0001" / "member_transport_audit.json"
                                events = json.loads(audit.read_text(encoding="utf-8"))
                                self.assert_shared_results(events)
                                self.assertEqual(len(events), len(case.event_timeline) + 1)

    def test_unstaged_network_replay_in_both_transports(self):
        case = copy.deepcopy(next(case for _, case in self.examples if not case.event_timeline))
        case.environment["schema_version"] = "network-environment-v1"
        del case.environment["event_timeline"]
        case.runtime_policy.update(protocol="network-decision-v1", event_completion="before_finish")
        for member_transport in ("default", "shared-v3"):
            with self.subTest(member_transport=member_transport):
                model = build_network_replay(case, shared_member_transport=member_transport == "shared-v3")
                hooks = build_hooks(llm=model, member_transport=member_transport)
                prediction = run_case(case, model, hooks, recursion_limit=60).prediction_record()
                self.assert_decision(prediction, case)
                if member_transport == "shared-v3":
                    events = hooks.response_adapter.events
                    self.assert_shared_results(events)
                    self.assertEqual({event["role"] for event in events}, {GENERATOR, REVISOR, *EVAL_MEMBERS})
