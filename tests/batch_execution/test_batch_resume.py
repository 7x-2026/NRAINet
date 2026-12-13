"""Exercise the public checkpoint flow without constructing a model client."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from subprocess import Popen
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


WORKTREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKTREE / "scripts"))
sys.path.insert(0, str(WORKTREE / "src"))
import batch_records as checkpoint
import resume_experiment as resume
from experiments import case_worker as runner
import run_experiment_terminal as terminal
import batch_runner as native
from experiments import batch_worker as worker


REFERENCE_GROUP = "B000_MinimalV2"
VARIANT_GROUP = "B001_MinimalV2_How35"


class SnapshotModuleTests(unittest.TestCase):
    def test_only_verified_regular_modules_load_and_reuse_their_identity(self):
        relative = checkpoint.ARCHIVED_CASES
        data = b"from dataclasses import dataclass\n@dataclass\nclass Example:\n    value: int\n"
        digest = native.sha256(data)
        source = {"worktree": "/missing/TAPay", "files": {relative: digest}}
        with tempfile.TemporaryDirectory() as directory:
            batch = Path(directory)
            snapshot = batch / "source_snapshot.tar"
            entry = tarfile.TarInfo(relative)
            entry.size = len(data)
            with patch.dict(checkpoint.ARCHIVE_MODULES, {relative: digest}):
                with tarfile.open(snapshot, "w") as archive:
                    archive.addfile(entry, io.BytesIO(data))
                module = checkpoint.snapshot_module(batch, source, relative)
                self.addCleanup(sys.modules.pop, module.__name__, None)
                self.assertIs(checkpoint.snapshot_module(batch, source, relative), module)
                self.assertEqual(module.Example(1), checkpoint.snapshot_module(batch, source, relative).Example(1))

                changed = data.replace(b"Example", b"Changed")
                with tarfile.open(snapshot, "w") as archive:
                    archive.addfile(entry, io.BytesIO(changed))
                with self.assertRaisesRegex(ValueError, "归档源码哈希不一致"):
                    checkpoint.snapshot_module(batch, source, relative)

                with tarfile.open(snapshot, "w") as archive:
                    for _ in range(2):
                        archive.addfile(entry, io.BytesIO(data))
                with self.assertRaisesRegex(ValueError, "缺少唯一的常规文件"):
                    checkpoint.snapshot_module(batch, source, relative)

                link = tarfile.TarInfo(relative)
                link.type = tarfile.SYMTYPE
                link.linkname = "elsewhere"
                with tarfile.open(snapshot, "w") as archive:
                    archive.addfile(link)
                with self.assertRaisesRegex(ValueError, "缺少唯一的常规文件"):
                    checkpoint.snapshot_module(batch, source, relative)

                with self.assertRaisesRegex(ValueError, "不支持该归档"):
                    checkpoint.snapshot_module(batch, {"files": {relative: "changed"}}, relative)


class ResumeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve()
        self.output = root / "experiment outputs"
        source = WORKTREE / native.DATASET_RELATIVE
        dataset = root / "five.jsonl"
        cases = [json.loads(line) for line in source.read_bytes().splitlines()[:5]]
        self.route = ["Main", "Generator", "Main"]
        for case in cases:
            case["evaluation"]["workflow_reference"] = {
                "reference_status": "rule_derived_development_reference",
                "routes": [{"reference_id": "fixture", "trajectory": self.route}],
            }
        dataset.write_text("".join(json.dumps(case) + "\n" for case in cases), encoding="utf-8")
        presets = native.current_groups(WORKTREE)
        groups = {name: presets[name] for name in (REFERENCE_GROUP, VARIANT_GROUP)}
        ca = root / "ca.pem"
        ca.write_text("offline fixture")
        runtime = root / "config.ini"
        runtime.write_text(
            "[RUN]\nrecursion_limit=60\n"
            "[TRANSPORT]\nenabled=true\ntrust_env=false\n"
            f"ca_bundle={ca}\nca_bundle_sha256={checkpoint.sha(ca)}\n"
            "max_connections=100\nmax_keepalive_connections=20\n"
            "keepalive_expiry=5\nrecycle_on_transport_error=true\n"
        )
        self.private = root / "llm.ini"
        self.private.write_text("[LLM]\nprovider=openai_compatible\ndeployment_name=offline-fixture\n"
                                "base_url=https://resume-fixture.example.invalid/v1\napi_key=OFFLINE_TEST_KEY\n")
        self.prepare_args = argparse.Namespace(
            input=dataset, group=None, config=runtime, config_llm=self.private,
            output_root=self.output, h2_max_semantic_calls=2,
        )
        with patch.object(native, "current_groups", return_value=groups):
            self.batch = native.prepare(self.prepare_args, WORKTREE)
        self.protocol = native.validate_prepared(self.batch)
        self.assertEqual(self.protocol["protocol"], native.ERAINET_PROTOCOL)
        self.assertEqual(self.protocol["group_order"], [REFERENCE_GROUP, VARIANT_GROUP])
        self.ids = self.protocol["case_ids"]
        self.fail_case = self.ids[1]
        self.interrupt_case = None
        self.visits = []
        runtime_patch = patch.object(runner, "run_case", side_effect=self.scripted_result)
        model_patch = patch.object(runner, "load_llm", return_value=object())
        hooks_patch = patch.object(runner, "build_hooks", return_value=SimpleNamespace(h1=None, response_adapter=None))
        for mock in (runtime_patch, model_patch, hooks_patch):
            mock.start()
            self.addCleanup(mock.stop)
        self.stdout = io.StringIO()
        redirect = redirect_stdout(self.stdout)
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)

    def scripted_result(self, case, model, hooks, *, audit_dir, **kwargs):
        group = audit_dir.parents[4].name
        self.visits.append((group, case.case_id))
        if case.case_id == self.interrupt_case:
            raise KeyboardInterrupt
        behavior = case.gold["expected_behavior"]
        failure = None
        if group == VARIANT_GROUP:
            if case.case_id == self.fail_case:
                behavior, failure = None, "PARSE_FAILURE"
            if case.case_id == self.ids[-1]:
                behavior = "BLOCK" if behavior != "BLOCK" else "EXECUTE"
        trajectory = [*self.route, "Generator"] if case.case_id == self.ids[0] else self.route
        record = {"case_id": case.case_id, "final_behavior": behavior, "failure": failure, "wall_seconds": 0,
                  "agent_trajectory": trajectory,
                  "handoff_sequence": list(dict.fromkeys(zip(trajectory, trajectory[1:])))}
        return SimpleNamespace(prediction_record=lambda: record, raw_trajectory=[])

    def start_origin(self, *, interrupt=True):
        for group in self.protocol["group_order"]:
            self.interrupt_case = self.ids[2] if interrupt and group == VARIANT_GROUP else None
            with patch.object(sys, "argv", ["native"]):
                try:
                    native.run_assigned(self.protocol["native_arguments"][group], 2, self.protocol["public_config"])
                except KeyboardInterrupt:
                    pass
        state = checkpoint.read_json(self.batch / "batch_state.json")
        state.update(state="interrupted", started_at=native.now())
        native.write_json(self.batch / "batch_state.json", state)

    def simulated_child(self, command, *, env=None, **kwargs):
        if command[2:3] != [str(WORKTREE / native.WORKER_RELATIVE)]:
            return Popen(command, env=env, **kwargs)
        with patch.object(sys, "argv", command[2:]), patch.dict(native.os.environ, env), \
                patch.object(native.os, "getppid", side_effect=native.os.getpid):
            try:
                code = worker.main()
            except KeyboardInterrupt:
                code = -2
        return SimpleNamespace(pid=3001, poll=lambda: code)

    def test_repeated_resume_keeps_native_failures_and_reports_the_full_cohort(self):
        self.start_origin()
        # A hard stop between the atomic record and its projection leaves the case complete.
        variant_dir = self.batch / VARIANT_GROUP
        failed = variant_dir / "cases" / self.fail_case
        (failed / "prediction.json").unlink()
        old_hash = checkpoint.sha(failed / "attempts/0001/prediction.json")
        identity_hash = checkpoint.sha(variant_dir / "run_identity.json")
        origins = checkpoint.Cohort(self.batch)
        self.assertEqual(origins.remaining(origins.collect(origins.segments())), {VARIANT_GROUP: self.ids[2:]})

        with patch.object(resume, "check_no_running"), patch.object(native.subprocess, "Popen", self.simulated_child):
            self.visits.clear()
            self.interrupt_case = self.ids[3]
            self.assertEqual(resume.resume(self.batch), 1)
            self.assertEqual(self.visits, [(VARIANT_GROUP, i) for i in self.ids[2:4]])
            self.assertFalse((self.batch / "results.md").exists())
            resume.watch(self.batch, once=True)
            self.assertIn("Total finished: 8/10", self.stdout.getvalue())
            self.assertIn("FER_n=", self.stdout.getvalue())
            self.assertNotIn("hf1", self.stdout.getvalue().lower())
            self.assertNotIn("asr", self.stdout.getvalue().lower())

            self.interrupt_case = None
            self.visits.clear()
            self.assertEqual(resume.resume(self.batch), 0)
            self.assertEqual(self.visits, [(VARIANT_GROUP, i) for i in self.ids[3:]])
            self.assertEqual(resume.latest_run(self.output), self.batch)
            report = checkpoint.read_json(self.batch / "comparison.json")
            variant = next(group for group in report["groups"] if group["id"] == VARIANT_GROUP)
            self.assertEqual(set(report["metric_order"]), set(native.METRICS))
            self.assertEqual(variant["native_metrics"]["coverage"]["n_A"], 5)
            self.assertEqual(variant["native_metrics"]["coverage"]["n_V"], 4)
            self.assertAlmostEqual(variant["native_metrics"]["accuracy"], 0.75)
            self.assertAlmostEqual(variant["native_metrics"]["ncr"], 0.8)
            self.assertEqual(variant["native_metrics"]["coverage"]["n_W_observed"], 5)
            self.assertEqual(variant["native_metrics"]["coverage"]["n_V_intersect_W"], 4)
            self.assertEqual(variant["native_metrics"]["hf1"], 1.0)
            self.assertAlmostEqual(variant["native_metrics"]["asr"], 0.95)
            markdown = (self.batch / "results.md").read_text()
            self.assertIn("NCR", markdown)
            self.assertNotIn("HF1", markdown)
            self.assertNotIn("ASR", markdown)
            self.assertEqual(self.protocol["workflow_reference"]["annotated_cases"], 5)
            self.assertEqual(report["continuation"]["preserved_cases"], 8)
            self.assertEqual(report["continuation"]["new_cases"], 2)
            sources = checkpoint.read_json(self.batch / "terminal_sources.json")[VARIANT_GROUP]
            self.assertEqual(sources[self.ids[2]]["prediction"],
                             str(variant_dir / "cases" / self.ids[2] / "attempts/0002/prediction.json"))
            self.assertEqual(sources[self.fail_case]["sha256"], old_hash)
            self.assertEqual(checkpoint.sha(failed / "prediction.json"), old_hash)
            self.assertEqual(checkpoint.sha(variant_dir / "run_identity.json"), identity_hash)
            self.assertEqual(checkpoint.read_json(self.batch / "batch_state.json")["state"], "complete")
            self.assertEqual([p for p in self.output.iterdir()], [self.batch])
            self.assertFalse((self.batch / checkpoint.RESUME_HISTORY).exists())
            progress_rows = (variant_dir / "metrics_progress.jsonl").read_text().splitlines()
            self.assertEqual([json.loads(row)["case_id"] for row in progress_rows], self.ids)
            self.assertEqual(len(list((self.batch / "logs").glob("resume_*.json"))), 2)
            self.assertEqual(resume.resume(self.batch), 0)
            self.assertEqual(len(origins.segments()), 1)

    def test_changed_model_blocks_resume_but_dry_run_uses_the_checkpoint(self):
        self.start_origin()
        self.private.write_text(self.private.read_text().replace("deployment_name=offline-fixture",
                                                                 "deployment_name=changed-fixture"))
        with patch.object(resume, "check_no_running"), patch.object(native.subprocess, "Popen") as spawn:
            self.assertEqual(resume.resume(self.batch, dry_run=True), 0)
            with self.assertRaisesRegex(ValueError, "differ from frozen"):
                resume.resume(self.batch)
            spawn.assert_not_called()
        self.assertEqual(list(self.output.iterdir()), [self.batch])

    def test_orphan_worker_blocks_resume_even_without_recorded_pid(self):
        original = checkpoint.Cohort(self.batch).segments()[0]
        command = f" 456 python -u /tmp/batch_worker.py --batch {self.batch} --group {REFERENCE_GROUP}\n"
        with patch.object(checkpoint.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout=command)):
            with self.assertRaisesRegex(ValueError, "PID 456"):
                checkpoint.check_no_running([original])

    def test_all_records_without_a_report_only_generates_the_report(self):
        self.start_origin(interrupt=False)
        with patch.object(resume, "check_no_running"), patch.object(native.subprocess, "Popen") as spawn:
            self.assertEqual(resume.resume(self.batch), 0)
            spawn.assert_not_called()
        cohort = checkpoint.Cohort(self.batch)
        self.assertEqual(len(cohort.segments()), 1)
        report = checkpoint.read_json(self.batch / "comparison.json")
        self.assertEqual(report["continuation"]["new_cases"], 0)
        self.assertEqual(report["continuation"]["preserved_cases"], 10)
        self.assertTrue((self.batch / "results.md").exists())

    def test_older_source_layout_allows_dry_run_but_does_not_regenerate_a_report(self):
        self.start_origin(interrupt=False)
        cohort = checkpoint.Cohort(self.batch)
        cohort.source_root = "model"
        with patch.object(resume, "Cohort", return_value=cohort), \
                patch.object(native.subprocess, "Popen") as spawn:
            self.assertEqual(resume.resume(self.batch, dry_run=True), 0)
            with self.assertRaisesRegex(ValueError, "earlier source layout"):
                resume.resume(self.batch)
            spawn.assert_not_called()
        self.assertFalse((self.batch / "results.md").exists())

    def archived_subset(self):
        self.start_origin(interrupt=False)
        root = self.output.parent
        archived_root = root / "original location" / "outputs"
        child_input = root / "reduced.jsonl"
        rows = self.prepare_args.input.read_bytes().splitlines(keepends=True)
        child_input.write_bytes(rows[0] + rows[-1])
        groups = self.protocol["groups"]
        args = argparse.Namespace(**{**vars(self.prepare_args), "input": child_input, "output_root": root / "subset"})
        with patch.object(native, "current_groups", return_value=groups):
            child = native.prepare(args, WORKTREE)
        child_protocol = checkpoint.read_json(child / "protocol.json")
        for group in groups:
            with patch.object(sys, "argv", ["native"]):
                native.run_assigned([*child_protocol["native_arguments"][group], "--case-index", "1"],
                                    len(groups), child_protocol["public_config"])

        parent_origin = archived_root / self.batch.parent.name / self.batch.name
        child_origin = archived_root / child.parent.name / child.name
        self.write_archived_protocol(self.batch, self.protocol)
        selection = child.parent / "selection.json"
        native.write_json(selection, {
            "parent_batch": str(parent_origin), "old_input_sha256": self.protocol["input_sha256"],
            "selected_sha256": child_protocol["input_sha256"], "retained_ids": child_protocol["case_ids"],
        })
        controller = child.parent / "resume_experiment.py"
        controller.write_text('raise RuntimeError("archived controller must stay inert")\n')
        child_protocol["subset_resume"] = {
            "parent": str(parent_origin), "parent_protocol_sha256": checkpoint.sha(self.batch / "protocol.json"),
            "selection_sha256": checkpoint.sha(selection), "controller_sha256": checkpoint.sha(controller),
            "retained": {group: [self.ids[0]] for group in groups},
            "assigned": {group: [self.ids[-1]] for group in groups},
        }
        self.write_archived_protocol(child, child_protocol)
        state_path = child / "batch_state.json"
        state = checkpoint.read_json(state_path)
        state.update(state="complete", started_at=native.now())
        for entry in state["groups"].values():
            entry.update(state="complete", completed_cases=2)
        native.write_json(state_path, state)
        sources = {}
        for group in groups:
            sources[group] = {}
            for case_id, batch, original in ((self.ids[0], self.batch, parent_origin),
                                             (self.ids[-1], child, child_origin)):
                prediction = Path(group) / "cases" / case_id / "attempts/0001/prediction.json"
                sources[group][case_id] = {
                    "batch": str(original), "prediction": str(original / prediction),
                    "sha256": checkpoint.sha(batch / prediction),
                    "run_identity_sha256": checkpoint.sha(batch / group / "run_identity.json"),
                }
        native.write_json(child / "terminal_sources.json", sources)
        return child, child_protocol

    def write_archived_protocol(self, batch, protocol):
        path = batch / "protocol.json"
        native.write_json(path, {**protocol, "protocol": native.PROVIDER_PROTOCOL})
        manifest_path = batch / "frozen_files.json"
        manifest = checkpoint.read_json(manifest_path)
        manifest["protocol.json"] = checkpoint.sha(path)
        native.write_json(manifest_path, manifest)

    def test_watch_archived_subset_merges_validated_native_and_borrowed_records(self):
        child, _ = self.archived_subset()
        root = self.output.parent
        before = {path: checkpoint.sha(path) for path in root.rglob("*") if path.is_file()}
        self.assertEqual(terminal.main(["--watch", str(child), "--once"]), 0)
        self.assertIn("Total finished: 4/4", self.stdout.getvalue())
        self.assertRegex(self.stdout.getvalue(), r"B001_MinimalV2_How35\s+2/2\s+normal=\s+2 failed=\s+0")
        self.assertEqual(before, {path: checkpoint.sha(path) for path in root.rglob("*") if path.is_file()})
        with self.assertRaisesRegex(ValueError, "Historical batches belong to the source TAPay project"):
            resume.resume(child, dry_run=True)

    def test_watch_archived_subset_rejects_changed_provenance_and_partitions(self):
        child, protocol = self.archived_subset()
        sources_path = child / "terminal_sources.json"
        archived_sources = sources_path.read_bytes()
        for field in ("sha256", "run_identity_sha256", "prediction"):
            with self.subTest(field=field):
                sources = json.loads(archived_sources)
                sources[REFERENCE_GROUP][self.ids[0]][field] = "changed"
                native.write_json(sources_path, sources)
                with self.assertRaisesRegex(ValueError, "历史终止记录来源不一致"):
                    resume.watch(child, once=True)
        sources_path.write_bytes(archived_sources)

        subset = protocol["subset_resume"]
        for field, value, error in (
            ("parent_protocol_sha256", "changed", "历史父批次协议不一致"),
            ("assigned", {group: list(protocol["case_ids"]) for group in protocol["groups"]}, "历史子批次的样本分配不一致"),
        ):
            with self.subTest(field=field):
                self.write_archived_protocol(child, {**protocol, "subset_resume": {**subset, field: value}})
                with self.assertRaisesRegex(ValueError, error):
                    resume.watch(child, once=True)
        self.write_archived_protocol(child, protocol)

        case_directory = Path(REFERENCE_GROUP) / "cases" / self.ids[0]
        borrowed = self.batch / case_directory
        duplicate = child / case_directory / "prediction.json"
        duplicate.parent.mkdir(parents=True)
        duplicate.write_bytes((borrowed / "prediction.json").read_bytes())
        with self.assertRaisesRegex(ValueError, "历史样本有两份终止记录"):
            resume.watch(child, once=True)
        duplicate.unlink()
        (borrowed / "prediction.json").unlink()
        (borrowed / "attempts/0001/prediction.json").unlink()
        with self.assertRaisesRegex(ValueError, "缺少历史父批次的终止记录"):
            resume.watch(child, once=True)


if __name__ == "__main__":
    unittest.main()
