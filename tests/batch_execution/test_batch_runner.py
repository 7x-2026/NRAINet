"""No-provider tests for joint groups, freezing and parallel launch order."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import configparser
import importlib.util
import json
import os
import signal
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

WT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WT / "src"))
SPEC = importlib.util.spec_from_file_location("five_launcher_test", WT / "scripts/batch_runner.py")
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)
WORKER_SPEC = importlib.util.spec_from_file_location("five_worker_test", WT / launcher.WORKER_RELATIVE)
worker = importlib.util.module_from_spec(WORKER_SPEC)
WORKER_SPEC.loader.exec_module(worker)
PRESETS = launcher.current_groups(WT)
DEFAULT_GROUPS = {name: spec for name, spec in PRESETS.items() if name != "B000"}


class JointGroupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.wt = self.root / "worktree"
        (self.wt / "src").mkdir(parents=True)
        (self.wt / "src/example.py").write_text("VALUE = 1\n")
        (self.wt / "config").mkdir()
        self.ca_bundle = self.root / "test-ca.pem"
        self.ca_bundle.write_text("test certificate identity, no provider requests\n")
        transport = ("[TRANSPORT]\nenabled=true\ntrust_env=false\n"
            f"ca_bundle={self.ca_bundle}\nca_bundle_sha256={launcher.sha256(self.ca_bundle.read_bytes())}\n"
            "max_connections=100\nmax_keepalive_connections=20\nkeepalive_expiry=5\nrecycle_on_transport_error=true\n")
        (self.wt / launcher.RUNTIME_CONFIG_RELATIVE).write_text("[RUN]\nrecursion_limit=60\nworkers=1\n[SCORING]\namount_rel_tol=1e-6\namount_abs_tol=1e-9\n" + transport)
        (self.root / "config").mkdir()
        self.llm = self.root / "config/llm.ini"
        self.llm.write_text('[LLM]\nprovider=openai_compatible\ndeployment_name=vendor/test-model\nbase_url=https://models.example.invalid/v1\ntemperature=0\nrequest_timeout=60\nrequest_retries=5\nextra_body={"thinking":{"type":"disabled"}}\napi_key=FAKE_SECRET_NOT_TO_ARCHIVE\n')
        source = WT / launcher.DATASET_RELATIVE
        self.input = self.root / "input.jsonl"
        with source.open("rb") as stream:
            self.input.write_bytes(b"".join(stream.readline() for _ in range(100)))
        evaluation = self.wt / launcher.EVALUATION_RELATIVE
        evaluation.parent.mkdir(parents=True)
        evaluation.write_bytes((WT / launcher.EVALUATION_RELATIVE).read_bytes())
        scoring = self.wt / "src/scoring"
        scoring.mkdir()
        (scoring / "fixed_metrics_v1.py").write_bytes((WT / "src/scoring/fixed_metrics_v1.py").read_bytes())
        display = self.wt / launcher.DISPLAY_RELATIVE
        display.write_text(json.dumps({"protocol_id": launcher.PROGRESS_PROTOCOL}))
        groups = self.wt / launcher.GROUPS_RELATIVE
        groups.write_text(json.dumps(PRESETS, ensure_ascii=False))
        scripts = self.wt / "scripts"
        scripts.mkdir()
        (scripts / "terminal_progress.py").write_text(
            "class TerminalProgress:\n"
            "    def __init__(self, batch, protocol): pass\n"
            "    def poll(self, state, force=False): pass\n"
            "    def finish(self, state): pass\n")
        self.args = argparse.Namespace(input=self.input, config=None, config_llm=self.llm,
            output_root=self.root / "outputs", h2_max_semantic_calls=2)
        source_snapshot = patch.object(launcher, "source_identity", side_effect=self.source_identity)
        source_snapshot.start()
        self.addCleanup(source_snapshot.stop)

    def source_identity(self, worktree):
        hashes = {"src/example.py": launcher.sha256((worktree / "src/example.py").read_bytes())}
        return {"worktree": str(worktree), "commit": "testcommit", "branch": "test",
            "source_sha256": launcher.sha256(json.dumps(hashes, sort_keys=True).encode()), "files": hashes}

    def prepare(self):
        return launcher.prepare(self.args, self.wt)

    def set_llm(self, **settings):
        config = configparser.ConfigParser()
        config.read(self.llm)
        for key, value in settings.items():
            if value is None:
                config.remove_option("LLM", key)
            else:
                config.set("LLM", key, str(value))
        with self.llm.open("w") as stream:
            config.write(stream)

    @staticmethod
    def http_event(error=None, status=None):
        event = {"event": "http_end", "recorded_at": launcher.now(),
                 "status": "error" if error else "response_headers"}
        if error:
            event["error"] = {"error_type": error, "message": "private error detail not to publish"}
        if status is not None:
            event["http_status"] = status
        return event

    @staticmethod
    def append_events(batch, group, case_id, events, *, completed=False):
        attempt = batch / group / "cases" / case_id / "attempts/0001"
        audit = attempt / "call_audit/events.jsonl"
        audit.parent.mkdir(parents=True, exist_ok=True)
        with audit.open("a", encoding="utf-8") as stream:
            stream.writelines(json.dumps(event) + "\n" for event in events)
        if completed:
            (attempt / "prediction.json").write_text('{"failure":"PARSE_FAILURE"}\n')
        return audit

    def test_exact_comparison_groups_and_single_case_workers(self):
        batch = self.prepare()
        plan = launcher.validate_prepared(batch)
        self.assertEqual(list(plan["groups"]), [
            "B000_MinimalV2", "B100_MinimalV2_SCICv2", "B010_MinimalV2_H2_27", "B001_MinimalV2_How35",
            "B111_SCICv2_H2_27_How35",
        ])
        self.assertEqual(plan["protocol"], launcher.ERAINET_PROTOCOL)
        self.assertEqual(plan["planned_attempts"], 500)
        self.assertEqual(plan["parallel_groups"], 5)
        self.assertTrue(batch.name.startswith("erainet_comparison_"))
        self.assertNotIn("qwen", plan["protocol"])
        self.assertNotIn("restart_of", plan)
        self.assertEqual(plan["evaluation_protocol"], launcher.EVALUATION_PROTOCOL)
        self.assertEqual(plan["metric_protocol"], launcher.EVALUATION_PROTOCOL)
        self.assertEqual(plan["progress_protocol"], launcher.PROGRESS_PROTOCOL)
        self.assertEqual(plan["cases_per_group"], 100)
        self.assertEqual(json.loads((batch / "task_success_conditions.json").read_text()), plan["task_success_conditions"])
        self.assertEqual(plan["transport_policy"]["trust_env"], "false")
        for group, spec in DEFAULT_GROUPS.items():
            args = plan["native_arguments"][group]
            option = lambda key: args[args.index(key) + 1]
            self.assertEqual(option("--workers"), "1")
            self.assertEqual(option("--h3"), spec["h3"])
            self.assertIn("--minimal-network-format-v2", args)
            self.assertEqual(option("--h1"), spec["h1"])
            self.assertEqual(option("--h2"), spec["h2"])
            self.assertEqual(option("--h2-impl"), spec["h2_impl"])
            self.assertEqual(option("--intent-impl"), spec.get("intent_impl", "sira"))
            self.assertEqual(option("--max-attempts"), "1")
            self.assertEqual(option("--evaluation-protocol"), launcher.EVALUATION_PROTOCOL)
            self.assertIn("--live-progress", args)
        self.assertEqual(plan["native_arguments"]["B010_MinimalV2_H2_27"][plan["native_arguments"]["B010_MinimalV2_H2_27"].index("--h1")+1], "off")

    def test_pure_baseline_omits_format_enhancements(self):
        self.args.group = "B000"
        plan = launcher.validate_prepared(self.prepare())
        self.assertEqual(plan["group_order"], ["B000"])
        args = plan["native_arguments"]["B000"]
        self.assertNotIn("--minimal-network-format-v2", args)
        self.assertEqual(launcher.method_identity(plan["groups"]["B000"], 2)["condition"], "B000")

    def test_preparation_rejects_unknown_group(self):
        self.args.group = "B010_MinimalV2_H2_28"
        with self.assertRaisesRegex(ValueError, "Unknown ERAINet group"):
            self.prepare()
        self.assertFalse(self.args.output_root.exists())

    def test_preparation_rejects_archived_implementations_and_formats(self):
        baseline = PRESETS["B000_MinimalV2"]
        selections = (
            {"h2": "on", "h2_impl": "frontier-2.6"},
            {"h3": "on", "h3_impl": "joint-evidence-3.4"},
            {"h1": "on", "intent_impl": "scope-compiler"},
            {"minimal_network_format_v2": False, "minimal_network_format": True},
        )
        for changes in selections:
            with self.subTest(changes=changes):
                groups = {"Archived": {**baseline, **changes}}
                with patch.object(launcher, "current_groups", return_value=groups):
                    with self.assertRaisesRegex(ValueError, "Invalid .*group"):
                        self.prepare()
                self.assertFalse(self.args.output_root.exists())
                self.assertEqual(launcher.check_groups(groups, archive_protocol=launcher.PROVIDER_PROTOCOL), groups)

    def test_prepare_never_starts_and_never_archives_secret(self):
        with patch.object(launcher.subprocess, "Popen") as process:
            batch = self.prepare()
        process.assert_not_called()
        self.assertFalse((batch / "execution.lock").exists())
        self.assertFalse((batch / "RESULTS_zh.md").exists())
        for path in batch.rglob("*"):
            if path.is_file():
                self.assertNotIn(b"FAKE_SECRET_NOT_TO_ARCHIVE", path.read_bytes())

    def test_models_endpoints_and_optional_body_come_from_private_config(self):
        variants = [
            {"deployment_name": "deepseek/deepseek-v4-flash", "base_url": "https://api.tokenplus.cn/v1",
             "temperature": "0.7", "request_timeout": "90", "request_retries": "2",
             "extra_body": '{"thinking":{"type":"disabled"},"max_tokens":4096}'},
            {"deployment_name": "future-model:2027", "base_url": "https://other.example.invalid:8443/openai/v1/",
             "temperature": "1.5", "request_timeout": "12.5", "request_retries": "0", "extra_body": ""},
            {"deployment_name": "arbitrary-model", "base_url": "https://localhost/v1",
             "temperature": "0", "request_timeout": "300", "request_retries": "7", "extra_body": None},
        ]
        for index, settings in enumerate(variants):
            with self.subTest(model=settings["deployment_name"]):
                self.set_llm(**settings)
                self.args.output_root = self.root / f"outputs-{index}"
                with patch.object(launcher.subprocess, "Popen") as process:
                    batch = self.prepare()
                    plan = launcher.validate_prepared(batch)
                process.assert_not_called()
                public = plan["public_config"]["LLM"]
                for key, expected in settings.items():
                    if expected is None:
                        self.assertNotIn(key, public)
                    else:
                        self.assertEqual(public[key], expected)
                self.assertEqual(plan["planned_attempts"], 500)
                self.assertEqual(plan["transport_policy"]["trust_env"], "false")
                for path in batch.rglob("*"):
                    if path.is_file():
                        self.assertNotIn(b"FAKE_SECRET_NOT_TO_ARCHIVE", path.read_bytes())

    def test_invalid_provider_configuration_is_rejected_before_any_batch_or_process(self):
        initial = self.llm.read_text()
        variants = [
            ("deployment_name", ""), ("deployment_name", "   "),
            ("provider", "unsupported"),
            ("base_url", "http://models.example.invalid/v1"), ("base_url", "https:///v1"),
            ("base_url", "https://bad host/v1"), ("base_url", "https://models.example.invalid:bad/v1"),
            ("base_url", "https://models.example.invalid:65536/v1"),
            ("temperature", "nan"), ("temperature", "inf"), ("temperature", "-0.1"), ("temperature", "2.1"),
            ("request_timeout", "0"), ("request_timeout", "-1"), ("request_timeout", "inf"),
            ("request_retries", "-1"), ("request_retries", "1.5"),
            ("extra_body", "[]"), ("extra_body", "null"), ("extra_body", '{"broken"'),
            ("extra_body", '{"temperature":NaN}'),
        ]
        for key, value in variants:
            with self.subTest(key=key, value=value):
                self.llm.write_text(initial)
                self.set_llm(**{key: value})
                with patch.object(launcher.subprocess, "Popen") as process:
                    with self.assertRaisesRegex(ValueError, "LLM." + key):
                        self.prepare()
                process.assert_not_called()
                self.assertFalse(self.args.output_root.exists())

    def test_credentials_in_urls_or_nested_body_are_never_archived(self):
        initial = self.llm.read_text()
        variants = [
            {"base_url": "https://user:FAKE_SECRET_NOT_TO_ARCHIVE@models.example.invalid/v1"},
            {"base_url": "https://models.example.invalid/v1?api_key=FAKE_SECRET_NOT_TO_ARCHIVE"},
            {"extra_body": '{"metadata":[{"api_key":"FAKE_SECRET_NOT_TO_ARCHIVE"}]}'},
            {"extra_body": '{"options":{"headers":{"Authorization":"FAKE_SECRET_NOT_TO_ARCHIVE"}}}'},
        ]
        for settings in variants:
            with self.subTest(fields=list(settings)):
                self.llm.write_text(initial)
                self.set_llm(**settings)
                with patch.object(launcher.subprocess, "Popen") as process:
                    with self.assertRaises(ValueError) as raised:
                        self.prepare()
                process.assert_not_called()
                self.assertNotIn("FAKE_SECRET_NOT_TO_ARCHIVE", str(raised.exception))
                self.assertFalse(self.args.output_root.exists())

    def test_prepared_batch_refuses_changed_model_endpoint_and_body(self):
        batch = self.prepare()
        initial = self.llm.read_text()
        for settings in ({"deployment_name": "different-model"},
                         {"base_url": "https://different.example.invalid/v1"},
                         {"extra_body": '{"thinking":{"type":"enabled"}}'},
                         {"request_timeout": "90"}, {"request_retries": "0"}):
            with self.subTest(fields=list(settings)):
                self.llm.write_text(initial)
                self.set_llm(**settings)
                with patch.object(launcher.subprocess, "Popen") as process:
                    with self.assertRaisesRegex(ValueError, "differ from frozen batch"):
                        launcher.validate_prepared(batch)
                process.assert_not_called()
        self.llm.write_text(initial.replace("FAKE_SECRET_NOT_TO_ARCHIVE", "ROTATED_PRIVATE_SECRET"))
        # Credential rotation does not change public model identity or copy the new secret.
        launcher.validate_prepared(batch)
        for path in batch.rglob("*"):
            if path.is_file():
                self.assertNotIn(b"ROTATED_PRIVATE_SECRET", path.read_bytes())

    def test_changed_config_source_and_frozen_protocol_are_rejected(self):
        batch = self.prepare()
        previous = self.llm.read_text()
        self.llm.write_text(previous.replace("temperature=0", "temperature=1"))
        with self.assertRaisesRegex(ValueError, "differ from frozen batch"):
            launcher.validate_prepared(batch)
        self.llm.write_text(previous)
        (self.wt / "src/example.py").write_text("VALUE = 2\n")
        with self.assertRaisesRegex(ValueError, "source changed"):
            launcher.validate_prepared(batch)
        (self.wt / "src/example.py").write_text("VALUE = 1\n")
        protocol = batch / "protocol.json"
        protocol.write_text(protocol.read_text().replace('"parallel_groups": 5', '"parallel_groups": 1'))
        with self.assertRaisesRegex(ValueError, "Frozen preparation"):
            launcher.validate_prepared(batch)

    def test_missing_results_do_not_create_final_scores(self):
        batch = self.prepare()
        with self.assertRaisesRegex(ValueError, "Incomplete native"):
            launcher.summarize(batch, launcher.validate_prepared(batch))
        self.assertFalse((batch / "comparison.json").exists())

    def test_ca_bundle_identity_is_frozen_and_rechecked(self):
        batch = self.prepare()
        self.ca_bundle.write_text("changed trust bundle\n")
        with self.assertRaisesRegex(ValueError, "TRANSPORT.ca_bundle_sha256"):
            launcher.validate_prepared(batch)

    def test_transport_monitor_spans_cases_and_ignores_parse_failures(self):
        batch = self.prepare()
        plan = launcher.validate_prepared(batch)
        monitor = launcher.TransportMonitor(batch, plan)
        group, ids = "B000_MinimalV2", plan["case_ids"]
        self.append_events(batch, group, ids[0], [self.http_event("ConnectError")] * 6, completed=True)
        self.append_events(batch, group, ids[1], [self.http_event("PoolTimeout")] * 3)
        monitor.poll_group(group)
        self.assertEqual(monitor.snapshot()[group]["consecutive_errors"], 9)
        monitor.poll_group(group)
        self.assertEqual(monitor.snapshot()[group]["total_errors"], 9)
        self.append_events(batch, group, ids[1], [self.http_event("PoolTimeout")])
        with self.assertRaisesRegex(launcher.TransportFailure, "10 consecutive"):
            monitor.poll_group(group)

        clean = launcher.TransportMonitor(batch, plan)
        group = "B010_MinimalV2_H2_27"
        self.append_events(batch, group, ids[0], [self.http_event("ReadTimeout")] * 9 +
            [self.http_event(status=200), {"event": "structured_failure", "error_type": "PARSE_FAILURE"}], completed=True)
        self.append_events(batch, group, ids[1], [self.http_event("PoolTimeout")])
        clean.poll_group(group)
        self.assertEqual(clean.snapshot()[group]["consecutive_errors"], 1)
        self.assertEqual(clean.snapshot()[group]["total_errors"], 10)

    def test_monitor_waits_for_complete_audit_lines_and_detects_auth_or_stall(self):
        batch = self.prepare()
        plan = launcher.validate_prepared(batch)
        group, case = "B000_MinimalV2", plan["case_ids"][0]
        monitor = launcher.TransportMonitor(batch, plan)
        path = self.append_events(batch, group, case, [])
        serialized = json.dumps(self.http_event(status=401))
        path.write_text(serialized[:20])
        monitor.poll_group(group)
        self.assertEqual(monitor.snapshot()[group]["total_errors"], 0)
        with path.open("a") as stream:
            stream.write(serialized[20:] + "\n")
        with self.assertRaisesRegex(launcher.TransportFailure, "status 401"):
            monitor.poll_group(group)
        self.assertNotIn("private error detail", json.dumps(monitor.snapshot()))
        monitor = launcher.TransportMonitor(batch, plan, started_at="2020-01-01T00:00:00+00:00")
        group = "B010_MinimalV2_H2_27"
        self.append_events(batch, group, case, [self.http_event("PoolTimeout")])
        with self.assertRaisesRegex(launcher.TransportFailure, "300 seconds"):
            monitor.poll_group(group)

    def test_terminal_provider_failure_stops_early_but_parse_failure_or_recovery_does_not(self):
        batch = self.prepare()
        plan = launcher.validate_prepared(batch)
        case = plan["case_ids"][0]
        monitor = launcher.TransportMonitor(batch, plan)
        group = "B000_MinimalV2"
        audit = self.append_events(batch, group, case, [self.http_event("ConnectError")], completed=True)
        (audit.parent.parent / "prediction.json").write_text('{"failure":"PROVIDER_FAILURE"}\n')
        with self.assertRaisesRegex(launcher.TransportFailure, "unrecovered audited transport"):
            monitor.poll_group(group)
        self.assertEqual(monitor.snapshot()[group]["total_errors"], 1)
        # Parse/round-limit outcomes are method failures, even after a transient HTTP fault.
        for group, category in (("B010_MinimalV2_H2_27", "PARSE_FAILURE"), ("B100_MinimalV2_SCICv2", "ROUND_LIMIT")):
            audit = self.append_events(batch, group, case, [self.http_event("ReadTimeout")], completed=True)
            (audit.parent.parent / "prediction.json").write_text(json.dumps({"failure": category}))
            monitor.poll_group(group)
            self.assertEqual(monitor.snapshot()[group]["case_index"], 1)
        group = "B001_MinimalV2_How35"
        audit = self.append_events(batch, group, case,
            [self.http_event("ConnectError"), self.http_event(status=200)], completed=True)
        (audit.parent.parent / "prediction.json").write_text('{"failure":"INCOMPLETE"}\n')
        monitor.poll_group(group)
        self.assertEqual(monitor.snapshot()[group]["case_index"], 1)

    def test_transport_guard_stops_all_children_and_withholds_final_scores(self):
        batch = self.prepare()
        plan = launcher.validate_prepared(batch)
        group, case = "B000_MinimalV2", plan["case_ids"][0]
        evidence = []
        created, waited = [], []
        @contextmanager
        def lease(config):
            try:
                yield
            finally:
                self.assertEqual(set(waited), set(DEFAULT_GROUPS))
        class FakeProcess:
            def __init__(inner, group):
                inner.group, inner.pid, inner.alive, inner.terminated = group, 1100 + len(created), True, False
            def poll(inner):
                return None if inner.alive else -15
            def terminate(inner):
                inner.terminated = True
            def wait(inner, timeout=None):
                self.assertTrue(inner.terminated)
                waited.append(inner.group)
                inner.alive = False
                return -15
        def popen(command, **kwargs):
            created.append(command[-1])
            if len(created) == 5:
                audit = self.append_events(batch, group, case, [self.http_event("ConnectError")] * 10)
                evidence.extend([audit, audit.read_bytes()])
            return FakeProcess(command[-1])
        with patch("language_models.endpoint_lease.provider_lease", lease), \
                patch.object(launcher.subprocess, "Popen", side_effect=popen), \
                patch.object(launcher, "summarize") as summary:
            self.assertEqual(launcher.execute(batch), 3)
        summary.assert_not_called()
        self.assertEqual(len(created), len(DEFAULT_GROUPS))
        state = json.loads((batch / "batch_state.json").read_text())
        self.assertEqual(state["state"], "transport_failed")
        self.assertFalse(state["transport_failure"]["automatic_retry"])
        self.assertEqual(state["transport_failure"]["groups"][group]["total_errors"], 10)
        self.assertNotIn("private error detail", json.dumps(state))
        self.assertEqual(evidence[0].read_bytes(), evidence[1])
        self.assertFalse((batch / "comparison.json").exists())
        self.assertFalse((batch / "RESULTS_zh.md").exists())

    def test_parallel_children_are_all_started_before_poll_and_one_failure_does_not_stop_others(self):
        batch = self.prepare()
        started, polls, held = [], [], [False]
        @contextmanager
        def lease(config):
            self.assertFalse(held[0]); held[0] = True
            try:
                yield
            finally:
                self.assertEqual(len(polls), len(DEFAULT_GROUPS))
                held[0] = False
        class FakeProcess:
            def __init__(self, group):
                self.group = group
                self.pid = 900 + len(started)
            def poll(inner):
                self.assertTrue(held[0])
                self.assertEqual(len(started), len(DEFAULT_GROUPS))
                polls.append(inner.group)
                return 7 if inner.group == "B010_MinimalV2_H2_27" else 0
        def popen(command, **kwargs):
            self.assertTrue(held[0])
            self.assertFalse(polls)
            group = command[-1]
            state = json.loads((batch / "batch_state.json").read_text())
            self.assertEqual(state["groups"][group]["state"], "launching")
            self.assertEqual(kwargs["env"]["TAPAY_H2_BATCH_NONCE"], state["nonce"])
            started.append(group)
            return FakeProcess(group)
        with patch("language_models.endpoint_lease.provider_lease", lease), \
                patch.object(launcher.subprocess, "Popen", side_effect=popen), \
                patch.object(launcher, "native_complete", return_value=True), patch.object(launcher.time, "sleep"), \
                patch.object(launcher, "create_terminal_view") as make_view:
            self.assertEqual(launcher.execute(batch), 1)
        self.assertGreaterEqual(make_view.return_value.poll.call_count, 7)
        make_view.return_value.finish.assert_called_once()
        self.assertEqual(set(started), set(DEFAULT_GROUPS))
        state = json.loads((batch / "batch_state.json").read_text())
        self.assertEqual(state["state"], "incomplete")
        self.assertEqual(state["groups"]["B010_MinimalV2_H2_27"]["returncode"], 7)
        self.assertTrue(all(state["groups"][g]["state"] == "complete" for g in DEFAULT_GROUPS if g != "B010_MinimalV2_H2_27"))
        self.assertFalse((batch / "comparison.json").exists())
        with patch.object(launcher.subprocess, "Popen") as new_process:
            with self.assertRaises(ValueError):
                launcher.execute(batch)
            new_process.assert_not_called()

    def test_worker_requires_current_parent_nonce_and_group(self):
        batch = self.prepare()
        protocol = launcher.validate_prepared(batch)
        group = "B010_MinimalV2_H2_27"
        protocol["commands"][group][2] = str(WT / launcher.WORKER_RELATIVE)
        parent = os.getppid()
        launcher.write_json(batch / "execution.lock", {"pid": parent, "nonce": "secret-nonce"})
        launcher.write_json(batch / "batch_state.json", {"state": "running", "launcher_pid": parent,
            "nonce": "secret-nonce", "groups": {group: {"state": "launching"}}})
        with patch.object(launcher, "validate_prepared", return_value=protocol):
            with patch.dict(os.environ, {"TAPAY_H2_BATCH_NONCE": "wrong"}):
                with self.assertRaisesRegex(ValueError, "authorized parent"):
                    worker.authorize(batch, group, launcher)
            with patch.dict(os.environ, {"TAPAY_H2_BATCH_NONCE": "secret-nonce"}):
                self.assertEqual(worker.authorize(batch, group, launcher), protocol)
                state = json.loads((batch / "batch_state.json").read_text())
                state["groups"][group]["pid"] = os.getpid() + 1
                launcher.write_json(batch / "batch_state.json", state)
                with self.assertRaisesRegex(ValueError, "PID"):
                    worker.authorize(batch, group, launcher)
                with self.assertRaisesRegex(ValueError, "outside frozen"):
                    worker.authorize(batch, "wrong-group", launcher)

    def test_sigterm_waits_for_all_children_before_releasing_lease(self):
        batch = self.prepare()
        created, waited, interrupted = [], [], [False]
        previous = signal.getsignal(signal.SIGTERM)
        @contextmanager
        def lease(config):
            try:
                yield
            finally:
                self.assertEqual(set(waited), set(DEFAULT_GROUPS))
        class FakeProcess:
            def __init__(inner, group):
                inner.group, inner.pid, inner.alive, inner.terminated = group, 1000 + len(created), True, False
            def poll(inner):
                if not interrupted[0]:
                    interrupted[0] = True
                    self.assertEqual(len(created), len(DEFAULT_GROUPS))
                    signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
                return None if inner.alive else -15
            def terminate(inner):
                inner.terminated = True
            def wait(inner, timeout=None):
                self.assertTrue(inner.terminated)
                waited.append(inner.group)
                inner.alive = False
                return -15
        def popen(command, **kwargs):
            group = command[-1]
            created.append(group)
            return FakeProcess(group)
        with patch("language_models.endpoint_lease.provider_lease", lease), \
                patch.object(launcher.subprocess, "Popen", side_effect=popen):
            with self.assertRaises(KeyboardInterrupt):
                launcher.execute(batch)
        self.assertIs(signal.getsignal(signal.SIGTERM), previous)
        self.assertEqual(json.loads((batch / "batch_state.json").read_text())["state"], "interrupted")

    def test_native_completion_requires_frozen_code_and_first_attempts(self):
        batch = self.prepare()
        plan = launcher.validate_prepared(batch)
        directory = batch / "B000_MinimalV2"
        directory.mkdir()
        rows = [{"case_id": case_id, "correct": False, "normal_completion": False} for case_id in plan["case_ids"]]
        (directory / "metrics_per_case.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        launcher.write_json(directory / "metrics_summary.json", {"n_cases": 100, "total_assigned_cases": 100,
            "metric_protocol": launcher.EVALUATION_PROTOCOL, "coverage": {"n_A": 100, "n_completed": 100},
            **{name: None for name in launcher.METRICS}, "ncr": 0.0})
        code = json.loads((batch / "source_identity.json").read_text())["files"]
        identity = {"case_ids": plan["case_ids"], "input_sha256": plan["input_sha256"],
            "condition": "B000", "h2_impl": "original", "workers": 1, "split": "all", "max_attempts": 1,
            "batch_parallel_groups": 5, "member_transport": "shared-v3", "intent_impl": "sira",
            "minimal_network_format_v2": True,
            "evaluation_protocol": launcher.EVALUATION_PROTOCOL, "task_success_conditions": plan["task_success_conditions"],
            "config": plan["public_config"], "code_sha256": code}
        launcher.write_json(directory / "run_identity.json", identity)
        for case_id in plan["case_ids"]:
            case = directory / "cases" / case_id
            attempt = case / "attempts/0001"
            attempt.mkdir(parents=True)
            text = json.dumps({"case_id": case_id, "failure": "PARSE_FAILURE"})
            (attempt / "prediction.json").write_text(text)
            (case / "prediction.json").write_text(text)
        self.assertTrue(launcher.native_complete(batch, "B000_MinimalV2", plan))
        identity["code_sha256"] = {"src/example.py": "wrong"}
        launcher.write_json(directory / "run_identity.json", identity)
        self.assertFalse(launcher.native_complete(batch, "B000_MinimalV2", plan))

    def test_report_preserves_nulls_and_paired_normal_intersection_with_seven_visible_metrics(self):
        batch = self.prepare()
        plan = launcher.validate_prepared(batch)
        for group in DEFAULT_GROUPS:
            directory = batch / group
            directory.mkdir()
            rows = [{"case_id": case_id, "normal_completion": True, "correct": True} for case_id in plan["case_ids"]]
            if group == "B010_MinimalV2_H2_27":
                rows[0].update(normal_completion=False, correct=False)
            (directory / "metrics_per_case.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            normal = sum(row["normal_completion"] for row in rows)
            summary = {**{name: 0.5 for name in launcher.METRICS}, "hf1": None, "asr": None, "fer": None,
                "coverage": {"n_A": 100, "n_completed": 100, "n_V": normal, "n_V_intersect_T": normal,
                    "n_V_intersect_W": 0, "fer_reference_nonexecution": 60, "n_failed": 100 - normal}}
            launcher.write_json(directory / "metrics_summary.json", summary)
            launcher.write_json(directory / "run_identity.json", {"test": group})
        with patch.object(launcher, "native_complete", return_value=True):
            launcher.summarize(batch, plan)
        comparison = json.loads((batch / "comparison.json").read_text())
        pair = next(pair for pair in comparison["paired_comparisons"] if pair["left"] == "B010_MinimalV2_H2_27")
        self.assertEqual(pair["paired_normal_completion_n"], 99)
        self.assertEqual(pair["accuracy_only_wins"], 0)
        self.assertEqual(pair["accuracy_only_losses"], 0)
        self.assertEqual(set(pair["metric_deltas"]), set(launcher.METRICS))
        self.assertIsNone(pair["metric_deltas"]["hf1"])
        report = (batch / "results.md").read_text()
        self.assertFalse((batch / "RESULTS_zh.md").exists())
        sections = ["实验内容", "结论", "评价指标", "附录"]
        self.assertEqual(comparison["report_file"], "results.md")
        self.assertEqual(comparison["report_sections"], sections)
        offsets = [report.index("## " + title) for title in sections]
        self.assertEqual(offsets, sorted(offsets))
        self.assertIn(plan["public_config"]["LLM"]["deployment_name"], report)
        self.assertIn(plan["input_sha256"], report)
        self.assertIn("Precision", report)
        self.assertIn("FER", report)
        self.assertIn("N/A", report)
        self.assertNotIn("HF1", report)
        self.assertNotIn("ASR", report)
        self.assertNotIn("V∩W", report)
        self.assertNotIn("Macro F1 | 有效运行率", report)
        previous_columns = None
        for line in report.splitlines():
            if line.startswith("|"):
                columns = len(line.split("|")) - 2
                if previous_columns is not None:
                    self.assertEqual(columns, previous_columns)
                previous_columns = columns
            else:
                previous_columns = None

    def test_report_conclusions_keep_zeros_and_missing_denominators_distinct(self):
        self.set_llm(deployment_name="vendor/frozen-report-model")
        batch = self.prepare()
        plan = launcher.validate_prepared(batch)
        for group in DEFAULT_GROUPS:
            directory = batch / group
            directory.mkdir()
            empty = group == "B010_MinimalV2_H2_27"
            rows = [{"case_id": case_id, "normal_completion": not empty, "correct": False}
                    for case_id in plan["case_ids"]]
            (directory / "metrics_per_case.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            normal = 0 if empty else 100
            summary = {**{name: None if empty else 0.0 for name in launcher.METRICS},
                "ncr": normal / 100, "tsr": None, "hf1": None, "asr": None,
                "coverage": {"n_A": 100, "n_completed": 100, "n_V": normal,
                    "n_V_intersect_T": 0, "n_V_intersect_W": 0,
                    "fer_reference_nonexecution": 0 if empty else 60, "n_failed": 100 - normal}}
            launcher.write_json(directory / "metrics_summary.json", summary)
            launcher.write_json(directory / "run_identity.json", {"test": group})
        # Reporting uses the batch snapshot even if the local file is edited
        # for a future experiment after these native results were produced.
        self.set_llm(deployment_name="vendor/current-file-model")
        with patch.object(launcher, "native_complete", return_value=True):
            launcher.summarize(batch, plan)
        report = (batch / "results.md").read_text()
        conclusion = report.split("## 结论\n", 1)[1].split("## 评价指标\n", 1)[0]
        self.assertIn("Accuracy无法比较（N/A）", conclusion)
        self.assertIn("TSR无法比较（N/A）", conclusion)
        self.assertIn("Accuracy差+0.00个百分点", conclusion)
        self.assertIn("NCR差-100.00个百分点", conclusion)
        self.assertIn("0.00%", report)
        self.assertIn("vendor/frozen-report-model", report)
        self.assertNotIn("vendor/current-file-model", report)
        self.assertIn("## 附录", report)
        comparison = json.loads((batch / "comparison.json").read_text())
        empty_pair = next(pair for pair in comparison["paired_comparisons"] if pair["left"] == "B010_MinimalV2_H2_27")
        self.assertIsNone(empty_pair["metric_deltas"]["accuracy"])
        self.assertEqual(empty_pair["metric_deltas"]["ncr"], -1.0)

    def test_terminal_display_error_never_changes_experiment_state(self):
        class BrokenDisplay:
            def poll(self, state, force=False):
                raise RuntimeError("display-only failure")
            def finish(self, state):
                raise RuntimeError("display-only failure")
        state = {"state": "running"}
        self.assertIsNone(launcher.update_terminal_view(BrokenDisplay(), state))
        self.assertEqual(state, {"state": "running"})
        self.assertIsNone(launcher.update_terminal_view(BrokenDisplay(), state, finished=True))


if __name__ == "__main__":
    unittest.main()
