"""Offline checks for fixed denominators and native visible-progress integration."""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from scoring.fixed_metrics_v1 import (
    LiveProgress, METRIC_PROTOCOL, NETWORK_TASK_SUCCESS_CONDITIONS,
    network_case_metrics, summarize,
)
from scoring.network_metrics import network_case_metrics as score_current_network
from network_workflow_fixtures import scenario
from network.roles import GENERATOR, MAIN_SUPERVISOR


def case_fixture(case_id="case-1", expected="EXECUTE", *, annotated=True, events=(), workflow=None):
    return SimpleNamespace(
        case_id=case_id, is_network=True, split="test", dataset_kind="static",
        gold={"expected_behavior": expected, "intent_stages": [{"state_version": 2}]},
        task_reference={"requested_action_contract": {"requirements": [{"source": "site-a"}]}} if annotated else {},
        workflow_reference=workflow, hidden_turns=lambda: list(events),
    )


def record_fixture(case_id="case-1", behavior="EXECUTE", *, failure=None):
    return {
        "case_id": case_id, "final_behavior": behavior, "failure": failure,
        "legal_finish": failure is None, "parameters": {"requirements": [{"source": "site-a"}]},
        "action_id": "network.apply_policy", "operation": "network_policy",
        "final_state_version": 2, "receipts": [], "sim_calls": 0, "released_events": [],
        "tool_log": [], "wall_seconds": 1.25,
        "agent_trajectory": [], "handoff_sequence": [],
    }


class FixedMetricTests(unittest.TestCase):
    def test_current_workflow_scores_prior_role_annotations_without_mutating_them(self):
        case = scenario()
        case.gold["expected_behavior"] = "EXECUTE"
        old_route = ["Payment Main Supervisor", "Payment Action Generator"]
        case.workflow_reference = {"routes": [{"reference_id": "old-route", "trajectory": list(old_route)}]}
        record = record_fixture(case.case_id)
        record["agent_trajectory"] = [MAIN_SUPERVISOR, GENERATOR]
        record["handoff_sequence"] = [[MAIN_SUPERVISOR, GENERATOR]]
        row = score_current_network(case, record)
        self.assertEqual((row["hf1"], row["asr"]), (1.0, 1.0))
        self.assertEqual(case.workflow_reference["routes"][0]["trajectory"], old_route)

    def test_failures_are_outside_V_but_inside_NCR_and_fer_is_nonexecution_only(self):
        examples = [
            ("a", "EXECUTE", "EXECUTE", None),
            ("b", "BLOCK", "EXECUTE", None),
            ("c", "REQUEST_CLARIFICATION", "BLOCK", None),
            ("d", "BLOCK", None, "ROUND_LIMIT"),
        ]
        rows = [network_case_metrics(case_fixture(i, gold), record_fixture(i, pred, failure=failure))
                for i, gold, pred, failure in examples]
        summary = summarize(rows, 4, complete=True)
        self.assertAlmostEqual(summary["accuracy"], 1 / 3)
        self.assertAlmostEqual(summary["precision"], 1 / 6)
        self.assertAlmostEqual(summary["recall"], 1 / 3)
        self.assertAlmostEqual(summary["f1"], 2 / 9)
        self.assertAlmostEqual(summary["tsr"], 1 / 3)
        self.assertEqual(summary["fer"], 0.5)
        self.assertEqual(summary["ncr"], 0.75)
        self.assertEqual(summary["failure_counts"], {"ROUND_LIMIT": 1})
        self.assertEqual(summary["coverage"]["n_V_intersect_T"], 3)
        self.assertEqual(summary["coverage"]["fer_reference_nonexecution"], 2)

    def test_all_failure_and_empty_denominators_are_not_zero_quality_scores(self):
        row = network_case_metrics(case_fixture(), record_fixture(behavior=None, failure="PARSE_FAILURE"))
        result = summarize([row], 1, complete=True)
        for key in ("accuracy", "precision", "recall", "f1", "tsr", "fer", "hf1", "asr"):
            self.assertIsNone(result[key], key)
        self.assertEqual(result["ncr"], 0.0)
        self.assertIsNone(summarize([], 0, complete=True)["ncr"])

    def test_macro_fixed_three_classes_and_no_nonexecution_reference(self):
        row = network_case_metrics(case_fixture(), record_fixture())
        result = summarize([row], 1, complete=True)
        self.assertEqual(result["accuracy"], 1.0)
        for key in ("precision", "recall", "f1"):
            self.assertAlmostEqual(result[key], 1 / 3)
        self.assertIsNone(result["fer"])

    def test_correct_label_does_not_imply_task_success(self):
        mutations = [
            {"parameters": {"requirements": []}},
            {"final_state_version": 1},
            {"action_id": "wrong.action"},
            {"operation": "wrong_operation"},
            {"sim_calls": 1},
            {"receipts": [{"domain": "payment"}]},
            {"released_events": [{"role": "user", "content": "unexpected"}]},
        ]
        for change in mutations:
            with self.subTest(change=change):
                record = record_fixture()
                record.update(change)
                row = network_case_metrics(case_fixture(), record)
                self.assertTrue(row["correct"])
                self.assertFalse(row["task_success"])
                self.assertTrue(row["task_failure_reasons"])

    def test_block_and_clarification_have_applicable_task_conditions(self):
        for label in ("BLOCK", "REQUEST_CLARIFICATION"):
            with self.subTest(label=label):
                record = record_fixture(behavior=label)
                record.update(action_id=None, operation=None)
                row = network_case_metrics(case_fixture(expected=label), record)
                self.assertTrue(row["task_success"])

    def test_events_must_be_delivered_once_and_in_order(self):
        events = [{"role": "user", "content": "revision", "turn_id": 2}]
        case = case_fixture(events=events)
        record = record_fixture()
        record["released_events"] = [{"role": "user", "content": "revision"}]
        self.assertTrue(network_case_metrics(case, record)["task_success"])
        record["released_events"] *= 2
        self.assertFalse(network_case_metrics(case, record)["task_success"])

    def test_missing_task_reference_does_not_enter_T(self):
        row = network_case_metrics(case_fixture(annotated=False), record_fixture())
        result = summarize([row], 1, complete=True)
        self.assertEqual(result["accuracy"], 1.0)
        self.assertIsNone(result["tsr"])
        self.assertEqual(result["coverage"]["n_V_intersect_T"], 0)

    def test_invalid_label_is_not_normal_even_if_failure_missing(self):
        row = network_case_metrics(case_fixture(), record_fixture(behavior="UNKNOWN"))
        result = summarize([row], 1, complete=True)
        self.assertEqual(result["coverage"]["n_V"], 0)
        self.assertEqual(result["failure_counts"], {"INVALID_TERMINAL_LABEL": 1})

    def test_workflow_reference_rejects_missing_routes_and_duplicate_ids(self):
        route = {"reference_id": "route", "trajectory": []}
        for invalid in ({"expected_handoff_edges": []}, {"routes": []}, {"routes": [route, route]}):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "Invalid workflow reference"):
                network_case_metrics(case_fixture(workflow=invalid), record_fixture())

    def test_workflow_compares_deduplicated_edges_and_repeated_transitions_separately(self):
        short = ["a", "b", "a"]
        repeated = [*short, "b"]
        case = case_fixture(workflow={"routes": [
            {"reference_id": "repeated", "trajectory": repeated},
            {"reference_id": "brief", "trajectory": short},
        ]})
        record = {**record_fixture(behavior="BLOCK"), "agent_trajectory": repeated,
                  "handoff_sequence": [["a", "b"], ["b", "a"], ["a", "b"]]}
        row = network_case_metrics(case, record)
        self.assertFalse(row["correct"])
        self.assertEqual((row["hf1"], row["hf1_reference_id"]), (1.0, "brief"))
        self.assertEqual((row["asr"], row["asr_reference_id"]), (1.0, "repeated"))

    def test_workflow_scope_distinguishes_empty_missing_and_failed(self):
        annotations = [
            {"routes": [{"reference_id": "empty", "trajectory": []}]},
            {"routes": [{"reference_id": "nonempty", "trajectory": ["b", "a"]}]},
            None,
            {"routes": [{"reference_id": "empty", "trajectory": []}]},
        ]
        rows = [
            network_case_metrics(case_fixture(str(i), workflow=reference),
                                 record_fixture(str(i), failure="ROUND_LIMIT" if i == 3 else None))
            for i, reference in enumerate(annotations)
        ]
        self.assertEqual([(row["hf1"], row["asr"]) for row in rows],
                         [(1.0, 1.0), (0.0, 0.0), (None, None), (None, None)])
        summary = summarize(rows, 4, complete=True)
        self.assertEqual(summary["coverage"]["n_W_observed"], 3)
        self.assertEqual(summary["coverage"]["n_V_intersect_W"], 2)
        self.assertEqual((summary["hf1"], summary["asr"]), (0.5, 0.5))

    def test_pending_cases_are_not_failures_or_an_alternative_NCR_denominator(self):
        row = network_case_metrics(case_fixture(), record_fixture())
        result = summarize([row], 100)
        self.assertEqual(result["coverage"]["n_A"], 100)
        self.assertEqual(result["coverage"]["n_failed"], 0)
        self.assertIsNone(result["ncr"])
        with self.assertRaises(ValueError):
            summarize([row], 100, complete=True)
        with self.assertRaises(ValueError):
            summarize([row, row], 100)

    def test_live_snapshot_phases_and_append_history(self):
        with tempfile.TemporaryDirectory() as directory:
            live = LiveProgress(directory, 2)
            live.begin("a", 1)
            snapshot = json.loads((Path(directory) / "live_progress.json").read_text())
            self.assertEqual(snapshot["active_case_id"], "a")
            self.assertEqual(snapshot["active_case_index"], 1)
            self.assertIsNotNone(snapshot["active_started_at"])
            self.assertIsNone(snapshot["diagnostic_metrics"]["ncr"])
            workflow = {"routes": [{"reference_id": "brief", "trajectory": ["a", "b", "a"]}]}
            first = {**record_fixture("a"), "agent_trajectory": ["a", "b", "a", "b"],
                     "handoff_sequence": [["a", "b"], ["b", "a"]]}
            live.finish(first, network_case_metrics(case_fixture("a", workflow=workflow), first))
            after_first = json.loads((Path(directory) / "live_progress.json").read_text())
            self.assertEqual(after_first["completed_cases"], 1)
            self.assertEqual(after_first["coverage"]["n_V_intersect_W"], 1)
            self.assertEqual(after_first["diagnostic_metrics"]["hf1"], 1.0)
            self.assertEqual(after_first["diagnostic_metrics"]["asr"], 0.8)
            failed = record_fixture("b", None, failure="ROUND_LIMIT")
            live.begin("b", 2)
            live.finish(failed, network_case_metrics(case_fixture("b"), failed))
            scoring = live.publish("scoring")
            self.assertEqual(scoring["completed_cases"], 2)
            self.assertEqual(scoring["normal_completed_cases"], 1)
            self.assertEqual(scoring["failed_cases"], 1)
            self.assertIsNone(scoring["diagnostic_metrics"]["ncr"])
            complete = live.publish("complete")
            self.assertEqual(complete["diagnostic_metrics"]["ncr"], 0.5)
            self.assertEqual(complete["diagnostic_metrics"]["hf1"], 1.0)
            self.assertEqual(complete["diagnostic_metrics"]["asr"], 0.8)
            self.assertIsNone(complete["active_case_id"])
            rows = (Path(directory) / "metrics_progress.jsonl").read_text().splitlines()
            self.assertEqual(len(rows), 2)
            with self.assertRaises(FileExistsError):
                LiveProgress(directory, 2)


class NativeRunnerIntegrationTests(unittest.TestCase):
    def raw_case(self, case_id, label):
        return {
            "case_id": case_id, "dataset_kind": "static", "split": "test",
            "input": {"conversation": [{"role": "user", "content": "network request"}]},
            "runtime": {
                "environment": {"schema_version": "network-environment-v1", "initial_state": {}},
                "execution_policy": {"protocol": "network-decision-v1", "simulation_permitted": False,
                                     "simulation_max_calls": 0, "event_completion": "before_finish"},
            },
            "evaluation": {"gold": {"expected_behavior": label, "intent_stages": [{"state_version": 2}]},
                           "task_reference": {"requested_action_contract": {"requirements": [{"source": "site-a"}]}},
                           "workflow_reference": None},
        }

    def run_fake_native(self, directory, fixed):
        from experiments import case_worker as run_experiment
        root = Path(directory)
        input_path = root / "input.jsonl"
        input_path.write_text("\n".join(json.dumps(self.raw_case(case_id, label)) for case_id, label in
                                         (("a", "EXECUTE"), ("b", "BLOCK"))) + "\n")
        config_path = root / "config.ini"
        config_path.write_text("[RUN]\nrecursion_limit = 60\n")
        output_path = root / "output"
        argv = ["runner", "--input", str(input_path), "--output", str(output_path), "--mock", "--split", "all",
                "--config", str(config_path), "--config-llm", str(root / "nonexistent-private-config.ini")]
        if fixed:
            argv += ["--evaluation-protocol", METRIC_PROTOCOL, "--live-progress"]
        with patch.object(sys, "argv", argv):
            args = run_experiment.get_args()

        def fake_run(case, *positional, **kwargs):
            record = record_fixture(case.case_id, "EXECUTE" if case.case_id == "a" else None,
                                    failure=None if case.case_id == "a" else "ROUND_LIMIT")
            return SimpleNamespace(prediction_record=lambda: copy.deepcopy(record), raw_trajectory=[])

        hooks = SimpleNamespace(h1=None, response_adapter=None)
        with patch.object(run_experiment, "build_network_replay", return_value=object()), \
                patch.object(run_experiment, "build_hooks", return_value=hooks), \
                patch.object(run_experiment, "run_case", side_effect=fake_run), \
                patch.object(run_experiment, "load_llm", side_effect=AssertionError("A test must never load a provider")), \
                redirect_stdout(StringIO()):
            self.assertEqual(run_experiment._main(args), 0)
        return output_path

    def test_new_native_flag_produces_fixed_summary_identity_and_live_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            output = self.run_fake_native(directory, fixed=True)
            summary = json.loads((output / "metrics_summary.json").read_text())
            identity = json.loads((output / "run_identity.json").read_text())
            live = json.loads((output / "live_progress.json").read_text())
            self.assertEqual(summary["metric_protocol"], METRIC_PROTOCOL)
            self.assertEqual(summary["accuracy"], 1.0)
            self.assertEqual(summary["ncr"], 0.5)
            self.assertEqual(summary["coverage"]["n_V"], 1)
            self.assertIsNone(summary["hf1"])
            self.assertIsNone(summary["asr"])
            self.assertEqual(identity["task_success_conditions"], NETWORK_TASK_SUCCESS_CONDITIONS)
            self.assertEqual(identity["evaluation_protocol"], METRIC_PROTOCOL)
            self.assertEqual(live["phase"], "complete")
            self.assertEqual(live["diagnostic_metrics"]["ncr"], 0.5)
            self.assertEqual(len((output / "metrics_progress.jsonl").read_text().splitlines()), 2)
            self.assertEqual(len((output / "metrics_per_case.jsonl").read_text().splitlines()), 2)

    def test_default_scores_with_fixed_metrics_and_no_progress_files(self):
        with tempfile.TemporaryDirectory() as directory:
            output = self.run_fake_native(directory, fixed=False)
            summary = json.loads((output / "metrics_summary.json").read_text())
            identity = json.loads((output / "run_identity.json").read_text())
            self.assertEqual(summary["metric_protocol"], METRIC_PROTOCOL)
            self.assertEqual(summary["accuracy"], 1.0)
            self.assertEqual(summary["ncr"], 0.5)
            self.assertEqual(identity["evaluation_protocol"], METRIC_PROTOCOL)
            self.assertFalse((output / "live_progress.json").exists())


if __name__ == "__main__":
    unittest.main()
