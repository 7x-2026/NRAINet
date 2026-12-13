"""No-provider tests for keeping each authorized worker on one model snapshot."""
from __future__ import annotations

import configparser
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

WT = Path(__file__).resolve().parents[2]
GROUP = "B000"
sys.path.insert(0, str(WT / "src"))
from experiments import case_worker as runner


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


launcher = module_at("worker_model_launcher_test", WT / "scripts/batch_runner.py")
worker = module_at("worker_model_config_test", WT / launcher.WORKER_RELATIVE)


class BeforeAnyProviderClient(RuntimeError):
    pass


class WorkerModelConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.batch = self.root / "batch"
        self.batch.mkdir()
        ca = self.root / "test-ca.pem"
        ca.write_text("offline test CA identity; no requests are made\n")
        self.runtime = self.batch / "config.ini"
        self.runtime.write_text(
            "[RUN]\nrecursion_limit=60\nworkers=1\n"
            "[SCORING]\namount_rel_tol=1e-6\namount_abs_tol=1e-9\n"
            "[TRANSPORT]\nenabled=true\ntrust_env=false\n"
            f"ca_bundle={ca}\nca_bundle_sha256={launcher.sha256(ca.read_bytes())}\n"
            "max_connections=100\nmax_keepalive_connections=20\n"
            "keepalive_expiry=5\nrecycle_on_transport_error=true\n"
        )
        self.llm_path = self.root / "llm.ini"
        self.write_model("vendor/first-model")
        self.config = runner.load_config(str(self.runtime), str(self.llm_path))
        self.public = launcher.public_config(self.config)
        self.protocol = {
            "parallel_groups": 5,
            "private_llm_config_path": str(self.llm_path),
            "semantic_max_calls": 2,
            "public_config": self.public,
            "groups": {GROUP: launcher.current_groups(WT)[GROUP]},
        }
        self.protocol["native_arguments"] = {
            GROUP: launcher.native_arguments(GROUP, self.batch, self.protocol)
        }
        (self.batch / "input.jsonl").write_text("")

    def write_model(self, name):
        self.llm_path.write_text(
            "[LLM]\nprovider=openai_compatible\n"
            f"deployment_name={name}\nbase_url=https://models.example.invalid/v1\n"
            "temperature=0\nrequest_timeout=60\nrequest_retries=5\n"
            "extra_body={}\napi_key=OFFLINE_TEST_CREDENTIAL\n"
        )

    def worker_argv(self):
        return ["batch_worker", "--batch", str(self.batch), "--group", GROUP]

    def test_model_changed_after_authorization_is_rejected_before_client_or_native_run(self):
        def authorized_then_changed(*_):
            self.write_model("vendor/second-model")
            return self.protocol

        with patch.object(sys, "argv", self.worker_argv()), \
                patch.object(worker, "load_launcher", return_value=launcher), \
                patch.object(worker, "authorize", side_effect=authorized_then_changed), \
                patch.object(runner, "_main") as native, \
                patch.object(runner, "load_llm") as provider:
            with self.assertRaisesRegex(ValueError, "differ from frozen batch"):
                worker.main()
            native.assert_not_called()
            provider.assert_not_called()

    def test_worker_passes_one_verified_config_despite_subsequent_file_change(self):
        def native(args, *, config):
            # A future-batch edit must not affect the object handed to this run.
            self.write_model("vendor/future-model")
            self.assertEqual(config["LLM"]["deployment_name"], "vendor/first-model")
            self.assertEqual(args.batch_parallel_groups, 5)
            self.assertEqual(launcher.public_config(config), self.public)
            return 0

        with patch.object(sys, "argv", self.worker_argv()), \
                patch.object(worker, "load_launcher", return_value=launcher), \
                patch.object(worker, "authorize", return_value=self.protocol), \
                patch.object(runner, "load_config", wraps=runner.load_config) as load, \
                patch.object(runner, "_main", side_effect=native) as execute:
            self.assertEqual(worker.main(), 0)
            load.assert_called_once_with(str(self.runtime), str(self.llm_path))
            self.assertIs(execute.call_args.kwargs["config"].__class__, configparser.ConfigParser)

    def test_native_identity_and_client_use_supplied_object_without_rereading(self):
        self._check_native_config(use_supplied=True)

    def test_native_without_supplied_object_keeps_original_config_loading(self):
        self._check_native_config(use_supplied=False)

    def _check_native_config(self, *, use_supplied):
        argv = ["case_worker", "--input", str(self.batch / "input.jsonl"),
                "--output", str(self.root / "native"), "--config", str(self.runtime),
                "--config-llm", str(self.llm_path), "--split", "all",
                "--h1", "off", "--h2", "off", "--h3", "off"]
        with patch.object(sys, "argv", argv):
            args = runner.get_args()
        # Stop at the provider factory boundary: no client is constructed and
        # no model, dataset or scoring experiment is executed.
        load = Mock(return_value=self.config)
        if use_supplied:
            load.side_effect = AssertionError("An authorized worker must not reread llm.ini")
        with patch.object(runner, "load_config", load), \
                patch.object(runner, "load_cases", return_value=[]), \
                patch.object(runner, "select_cases", return_value=[]), \
                patch.object(runner, "_code_hashes", return_value={}), \
                patch.object(runner, "run_identity", return_value={}) as identity, \
                patch.object(runner, "freeze_run", return_value="offline-identity"), \
                patch.object(runner, "AttemptStore"), \
                patch.object(runner, "load_llm", side_effect=BeforeAnyProviderClient) as provider:
            with self.assertRaises(BeforeAnyProviderClient):
                if use_supplied:
                    runner._main(args, config=self.config)
                else:
                    runner._main(args)
            self.assertIs(identity.call_args.args[1], self.config)
            provider.assert_called_once_with(self.config)
            if use_supplied:
                load.assert_not_called()
            else:
                load.assert_called_once_with(str(self.runtime), str(self.llm_path))


if __name__ == "__main__":
    unittest.main()
