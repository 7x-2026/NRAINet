import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from terminal_progress import METRIC_PROTOCOL, PROGRESS_PROTOCOL, TerminalProgress, watch


class TerminalProgressTests(unittest.TestCase):
    def test_legacy_stopped_batch_never_displays_recomputed_scores_or_writes(self):
        with tempfile.TemporaryDirectory() as temporary:
            batch = Path(temporary)
            (batch / "protocol.json").write_text(json.dumps({"groups": {"old": {}}, "cases_per_group": 200}))
            (batch / "batch_state.json").write_text(json.dumps({"state": "transport_failed", "groups": {"old": {"completed_cases": 42}}}))
            before = {str(p): p.read_bytes() for p in batch.iterdir()}
            stream = io.StringIO()
            view = TerminalProgress(batch, {"groups": {"old": {}}, "cases_per_group": 200}, stream=stream)
            view.finish({"state": "transport_failed", "groups": {"old": {"completed_cases": 42}}})
            self.assertIn("42/200", stream.getvalue())
            self.assertIn("Final metrics withheld", stream.getvalue())
            self.assertNotIn("Acc=", stream.getvalue())
            self.assertEqual(before, {str(p): p.read_bytes() for p in batch.iterdir()})

    def test_running_prefix_is_explicit_and_ncr_is_not_a_prefix_rate(self):
        with tempfile.TemporaryDirectory() as temporary:
            batch = Path(temporary)
            (batch / "SCIC_core").mkdir()
            snapshot = {"progress_protocol": PROGRESS_PROTOCOL, "metric_protocol": METRIC_PROTOCOL,
                "total_cases": 100, "completed_cases": 5, "normal_completed_cases": 4,
                "failed_cases": 1, "active_case_id": "net-0006",
                "diagnostic_metrics": {"accuracy": .75, "precision": .7, "recall": .6,
                    "f1": .65, "tsr": .5, "fer": .2, "ncr": .8, "hf1": 1., "asr": .9}}
            (batch / "SCIC_core/live_progress.json").write_text(json.dumps(snapshot))
            stream = io.StringIO()
            view = TerminalProgress(batch, {"groups": {"SCIC_core": {}}, "cases_per_group": 100,
                "metric_protocol": METRIC_PROTOCOL}, stream=stream)
            view.poll({"state": "running", "groups": {"SCIC_core": {"state": "running"}}})
            text = stream.getvalue()
            self.assertIn("NOT final scores", text)
            self.assertIn("Acc=75.0%", text)
            self.assertIn("NCR=pending", text)
            self.assertIn("V/A=4/100", text)
            self.assertNotIn("HF1", text)
            self.assertNotIn("ASR", text)
            self.assertIn("net-0006", text)

    def test_partial_or_corrupt_snapshot_does_not_break_monitor(self):
        with tempfile.TemporaryDirectory() as temporary:
            batch = Path(temporary)
            (batch / "g").mkdir()
            (batch / "g/live_progress.json").write_text('{"incomplete":')
            stream = io.StringIO()
            view = TerminalProgress(batch, {"groups": {"g": {}}, "cases_per_group": 100}, stream=stream)
            view.poll({"state": "running", "groups": {"g": {"completed_cases": 2}}})
            self.assertIn("2/100", stream.getvalue())

    def test_initial_snapshot_with_null_last_case_still_renders(self):
        with tempfile.TemporaryDirectory() as temporary:
            batch = Path(temporary)
            (batch / "g").mkdir()
            snapshot = {"progress_protocol": PROGRESS_PROTOCOL, "metric_protocol": METRIC_PROTOCOL,
                "total_cases": 100, "completed_cases": 0, "normal_completed_cases": 0,
                "failed_cases": 0, "last_case": None, "diagnostic_metrics": {"accuracy": None}}
            (batch / "g/live_progress.json").write_text(json.dumps(snapshot))
            stream = io.StringIO()
            view = TerminalProgress(batch, {"groups": {"g": {}}, "cases_per_group": 100,
                "metric_protocol": METRIC_PROTOCOL}, stream=stream, watcher=True)
            view.poll({"state": "running", "groups": {"g": {"state": "running"}}})
            self.assertIn("0/100", stream.getvalue())
            self.assertIn("Acc=N/A", stream.getvalue())
            self.assertIn("Ctrl+C closes watcher only", stream.getvalue())

    def test_final_scores_require_batch_complete_and_new_native_protocol(self):
        with tempfile.TemporaryDirectory() as temporary:
            batch = Path(temporary)
            (batch / "g").mkdir()
            (batch / "g/metrics_summary.json").write_text(json.dumps({"metric_protocol": METRIC_PROTOCOL,
                "accuracy": .8, "ncr": .9}))
            stream = io.StringIO()
            view = TerminalProgress(batch, {"groups": {"g": {}}, "cases_per_group": 100,
                "metric_protocol": METRIC_PROTOCOL}, stream=stream)
            view.finish({"state": "complete", "groups": {"g": {"state": "complete", "completed_cases": 100}}})
            self.assertIn("FINAL metrics", stream.getvalue())
            self.assertIn("NCR=90.0%", stream.getvalue())


if __name__ == "__main__":
    unittest.main()
