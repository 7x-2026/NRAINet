import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import run_experiment_terminal as entry


class TerminalEntryTests(unittest.TestCase):
    def test_no_arguments_only_show_help(self):
        with patch.object(entry.os, "execv") as execute:
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(entry.main([]), 0)
            self.assertIn("--prepare", output.getvalue())
            execute.assert_not_called()

    def test_watch_does_not_execute_launcher(self):
        with patch.object(entry.os, "execv") as execute, \
                patch.object(entry, "read_json", return_value={}), \
                patch.object(entry, "watch", return_value=0) as watch:
            self.assertEqual(entry.main(["--watch", "/tmp/a batch"]), 0)
            watch.assert_called_once_with(Path("/tmp/a batch"))
            execute.assert_not_called()

    def test_preparation_requires_an_input_and_execution_requires_a_prepared_batch(self):
        for arguments in (["--prepare"], ["--execute"]):
            with self.subTest(arguments=arguments), contextlib.redirect_stderr(io.StringIO()):
                with patch.object(entry.os, "execv") as execute, self.assertRaises(SystemExit) as raised:
                    entry.main(arguments)
                self.assertEqual(raised.exception.code, 2)
                execute.assert_not_called()

    def test_prepare_passes_selected_preset_without_execute(self):
        with patch.object(entry.os, "execv") as execute, patch.object(entry.os, "chdir"):
            entry.main(["--prepare", "--input", "/tmp/input.jsonl", "--group", "B000"])
            binary, arguments = execute.call_args.args
            self.assertEqual(binary, sys.executable)
            self.assertEqual(arguments[arguments.index("--group") + 1], "B000")
            self.assertNotIn("--execute", arguments)

    def test_explicit_execution_replaces_process_for_signal_cleanup(self):
        with patch.object(entry.os, "execv") as execute, patch.object(entry.os, "chdir"), contextlib.redirect_stdout(io.StringIO()):
            entry.main(["--execute", "--batch", "/tmp/a batch"])
            binary, arguments = execute.call_args.args
            self.assertEqual(binary, sys.executable)
            self.assertIn("--execute", arguments)
            self.assertEqual(arguments[arguments.index("--batch") + 1], str(Path("/tmp/a batch").resolve()))


if __name__ == "__main__":
    unittest.main()
